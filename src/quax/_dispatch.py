"""Multiple dispatch machinery for Quax."""

__all__ = ("register",)

import inspect
import itertools
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any, cast, TypeAlias

import equinox as eqx
import jax.extend.core as jexc
import plum
from jaxtyping import ArrayLike

from ._values import _dense, _is_value, CT, Value, ValueLike


_rules: dict[jexc.Primitive, plum.Function] = {}

# The rule registered for each (primitive, signature), so that registering a
# second rule with the same signature -- which plum resolves by silently
# replacing the first -- can be reported when it happens. Keyed by the user's
# function, not the method plum holds, because `unwrap=` registers a generated
# wrapper.
_registered: dict[jexc.Primitive, dict[plum.Signature, Any]] = {}

# Cache resolved dispatch methods keyed by (primitive, arg-types).
# Sentinel for "no matching rule; fall through to _default_process".
_DISPATCH_MISS = object()
_dispatch_cache: dict[tuple, Any] = {}


def register(
    primitive: jexc.Primitive,
    /,
    *,
    precedence: int = 0,
    unwrap: "type[Value] | None" = None,
) -> Callable[[CT], CT]:
    """Registers a multiple dispatch implementation for this JAX primitive.

    !!! Example

        Used as decorator, and requires type annotations to perform multiple dispatch:
        ```python
        @quax.register(jax.lax.add_p)
        def add_somevalue_somevalue(x: SomeValue, y: SomeValue):
            return ...  # some implementation
        ```

    All positional arguments will be (subclasses of) [`quax.Value`][] -- these are the
    set of types that Quax will attempt to perform multiple dispatch with.

    All keyword arguments will be the parameters for this primitive, as passed to
    `prim.bind(... **params)`.

    !!! Example

        With `unwrap=`, a rule is written against a `Value`'s inner
        representation -- for a [`quax.experimental.hijax.HiValue`][], its hijax
        leaf -- so a hijax function can be registered directly:
        ```python
        quax.register(lax.mul_p, unwrap=Unitful)(hi.mul)
        ```

    **Arguments:**

    - `primitive`: The `jax.extend.core.Primitive` to provide a multiple
      dispatch implementation for.

    - `precedence`: The precedence of this rule.
        See `plum.Dispatcher.dispatch` for details.

    - `unwrap`: A `Value` class with `unwrap_operands(args)` and
        `wrap_result(args, out)` classmethods, such as
        [`quax.experimental.hijax.HiValue`][]. The rule then receives the
        unwrapped operands, and its result is wrapped back up. One method is
        registered for every combination of `unwrap` and `ArrayLike` operands
        with at least one `unwrap`; the operands are the rule's positional
        parameters without defaults (so `*args` is refused), and their
        annotations are not used for dispatch. A hijax function that takes a
        primitive param positionally (`int_pow(q, y)`) would look like a binary
        rule: adapt it, e.g. `lambda q, *, y: int_pow(q, y)`. The rule gets
        only the primitive params it names (or all, with `**kwargs`); an
        unnamed one is dropped if `None` (`mul_p`'s `out_dtype`), otherwise it
        is an error.

    **Returns:**

    A decorator for registering a multiple dispatch rule with the specified primitive.
    """

    if unwrap is None:

        def _register(rule: CT, /) -> CT:
            _register_raw(primitive, rule, precedence, None, rule)
            return rule

    else:

        def _register(rule: CT, /) -> CT:
            method, combos = _unwrapped(primitive, rule, unwrap)
            for types in combos:
                signature = plum.Signature(*types, precedence=precedence)
                _register_raw(primitive, method, precedence, signature, rule)
            return rule

    return _register


def _register_raw(
    primitive: jexc.Primitive,
    rule: Any,
    precedence: int,
    signature: "plum.Signature | None" = None,
    origin: Any = None,
    /,
) -> None:
    """Add one plum method for `primitive`, with this signature if given.

    `origin` is the function the user registered (`rule` itself, unless
    `unwrap=` generated it), and is what a redefinition is reported against.
    """
    _warn_if_redefined(primitive, rule, precedence, signature, origin)
    try:
        existing_rule = _rules[primitive]
    except KeyError:

        def new_rule():
            raise NotImplementedError("Abstract primitive")  # pragma: no cover

        new_rule.__name__ = f"{primitive}_dispatcher"
        new_rule.__qualname__ = f"{primitive}_dispatcher"
        existing_rule = plum.Dispatcher().abstract(new_rule)

        _rules[primitive] = existing_rule
    if signature is None:
        existing_rule.dispatch(rule, precedence=precedence)
    else:
        existing_rule.register(rule, signature)
    # Invalidate all cached dispatch decisions so newly registered rules
    # are picked up on the next call.  Registration is rare (import-time)
    # so clearing the whole cache is cheaper than scanning for matching
    # keys and keeps the hot-path lookup at a single dict.get.
    _dispatch_cache.clear()


def _warn_if_redefined(
    primitive: jexc.Primitive,
    rule: Any,
    precedence: int,
    signature: "plum.Signature | None",
    origin: Any,
    /,
) -> None:
    """Warn when `rule` would replace a rule already registered for `primitive`.

    Plum keeps one method per signature (precedence included), so a second rule
    with the same signature replaces the first without a word. Registering the
    same definition again (a re-run notebook cell, say) is not reported.
    """
    if signature is None:
        try:
            signature = plum.Signature.from_callable(rule, precedence=precedence)
        except Exception:  # noqa: BLE001
            # An annotation plum cannot resolve yet (a forward reference): plum
            # will resolve it lazily, and we cannot compare it now.
            return
    origin = rule if origin is None else origin
    seen = _registered.setdefault(primitive, {})
    previous = seen.get(signature)
    seen[signature] = origin
    if previous is None or _same_definition(previous, origin):
        return
    msg = (
        f"{_describe(origin)} replaces {_describe(previous)} as the rule for "
        f"`{primitive}` with signature {signature}, so the earlier rule will no "
        "longer be used. A rule is replaced only by one with the same "
        "signature and `precedence`."
    )
    # Point at the first frame outside Quax. Counted rather than fixed because
    # runtime type checkers (the test suite's jaxtyping import hook, for one)
    # wrap these functions in frames of their own.
    frame, level = sys._getframe(), 1
    while frame is not None and frame.f_globals.get("__name__", "").startswith(
        (__name__, "beartype", "jaxtyping")
    ):
        frame, level = frame.f_back, level + 1
    warnings.warn(msg, UserWarning, stacklevel=level)


def _same_definition(a: Any, b: Any, /) -> bool:
    """Whether `a` and `b` are one definition, perhaps executed twice.

    Re-running a notebook cell, or reloading a module, makes a new function
    object from the same definition; that is not a replacement worth reporting.
    """
    if a is b:
        return True
    key = ("__module__", "__qualname__")
    names_a = tuple(getattr(a, k, None) for k in key)
    qualname = names_a[1]
    if not isinstance(qualname, str) or "<lambda>" in qualname:  # all share a name
        return False
    return names_a == tuple(getattr(b, k, None) for k in key)


def _describe(fn: Any, /) -> str:
    name = getattr(fn, "__qualname__", None) or repr(fn)
    module = getattr(fn, "__module__", None)
    return f"`{module}.{name}`" if module else f"`{name}`"


DefaultCallable: TypeAlias = Callable[
    [jexc.Primitive, Sequence[ValueLike], dict[str, Any]],
    "ValueLike | Sequence[ValueLike]",
]


def _default_process(
    primitive: jexc.Primitive, values: Sequence[ValueLike], params: dict[str, Any]
) -> "ValueLike | Sequence[ValueLike]":
    # Fast path: find first non-default, then check if all match
    default: DefaultCallable | None = None
    value_default = Value.default  # Cache attribute lookup
    for x in values:
        if _is_value(x):  # MRO check; avoids ABCMeta.__instancecheck__
            x_default = type(x).default
            if x_default is value_default:
                continue
            if default is None:
                default = x_default
            elif default is not x_default:
                # Multiple different defaults - slow path
                types = {type(v) for v in values if isinstance(v, Value)}
                raise TypeError(
                    f"Multiple array-ish types {types} are specifying default "
                    f"process rules."
                )
        elif not eqx.is_array_like(x):
            # Operand is neither a quax Value nor array-like: a genuine dispatch
            # miss (e.g. a str/None passed to an operator). Raise a proper
            # TypeError so callers can catch it and defer -- e.g. return
            # NotImplemented from an operator. A bare `assert False` here
            # surfaced as AssertionError on older jax (which routes such operands
            # through this path) and, under `python -O`, vanished entirely,
            # letting the bad operand fall through to the default rule.
            raise TypeError(
                f"Primitive {primitive} got an operand of type "
                f"{type(x).__name__!r} that is neither a quax.Value nor "
                f"array-like; quax has no rule for it."
            )

    if default is None:
        default = value_default

    return default(primitive, values, params)


def _wrap_if_array(x: Any, /) -> Value:
    return _dense(cast(ArrayLike, x)) if eqx.is_array_like(x) else cast(Value, x)


# ---------------------------------------------------------------------------
# Primitive params, and `unwrap=` rules
# ---------------------------------------------------------------------------


def _keep(
    primitive: jexc.Primitive, fn: Any, parameters: Any, /
) -> "Callable[[dict[str, Any]], dict[str, Any]] | None":
    """The primitive params `fn` accepts; `None` when it takes `**kwargs`.

    `fn` gets those it names (keyword-only, or positional-or-keyword with a
    default). An unnamed param is dropped if it is `None` (a primitive's "use
    the default", such as `mul_p`'s `out_dtype`), and is otherwise an error.
    """
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return None
    named = frozenset(
        p.name
        for p in parameters
        if p.kind is p.KEYWORD_ONLY
        or (p.kind is p.POSITIONAL_OR_KEYWORD and p.default is not p.empty)
    )

    def keep(params: dict[str, Any], /) -> dict[str, Any]:
        if params.keys() <= named:
            return params
        extra = params.keys() - named
        if unused := sorted(k for k in extra if params[k] is not None):
            msg = (
                f"{fn!r} (the unwrapped rule for {primitive}) does not accept the "
                f"primitive parameter(s) {unused}. Name them as keyword-only "
                "arguments, or take `**kwargs`."
            )
            raise TypeError(msg)
        return {k: params[k] for k in params.keys() & named}

    return keep


def _unwrapped(
    primitive: jexc.Primitive, fn: Callable[..., Any], cls: Any, /
) -> "tuple[Callable[..., Any], list[tuple[Any, ...]]]":
    """A rule unwrapping `cls` operands for `fn`, and its operand types."""
    for name in ("unwrap_operands", "wrap_result"):
        if not hasattr(cls, name):
            msg = f"`unwrap={cls.__name__}` needs a `{name}` classmethod."
            raise TypeError(msg)
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError) as err:  # e.g. a builtin
        msg = (
            f"cannot read the signature of {fn!r} ({primitive}), which "
            f"`unwrap={cls.__name__}` needs to count its operands. Wrap it "
            "in a lambda that names them, e.g. `lambda x, y, **kw: fn(x, y)`."
        )
        raise TypeError(msg) from err
    if any(p.kind is p.VAR_POSITIONAL for p in parameters):
        msg = (
            f"cannot unwrap operands for {fn!r} ({primitive}): it takes `*args`, so "
            "its number of operands is unknown. Name the operands, e.g. "
            "`lambda x, y, **kw: fn(x, y)`, or write a value-level rule."
        )
        raise TypeError(msg)
    # The operands: positional parameters without a default (`axes=None` is not).
    arity = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
        for p in parameters
    )
    if arity == 0:
        msg = (
            f"cannot infer the number of operands of the rule for {primitive}: "
            f"{fn!r} takes no positional parameters without defaults. Name them, "
            "e.g. `lambda x, y, **kw: fn(x, y)`."
        )
        raise ValueError(msg)
    unwrap_operands, wrap_result = cls.unwrap_operands, cls.wrap_result
    multiple = primitive.multiple_results

    keep = _keep(primitive, fn, parameters)

    def rule(*args: Any, **params: Any) -> Any:
        if keep is not None:
            params = keep(params)
        out = fn(*unwrap_operands(args), **params)
        if multiple:
            return [wrap_result(args, o) for o in out]
        return wrap_result(args, out)

    rule.__name__ = rule.__qualname__ = f"{primitive.name}_{cls.__name__.lower()}"
    combos = itertools.product((cls, ArrayLike), repeat=arity)
    return rule, [types for types in combos if cls in types]
