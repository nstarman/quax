"""Multiple dispatch machinery for Quax."""

__all__ = ("register",)

import inspect
import itertools
import sys
from collections.abc import Callable, Sequence
from typing import Any, cast, TypeAlias

import equinox as eqx
import jax.extend.core as jexc
import plum
from jaxtyping import ArrayLike

from ._values import _dense, _is_value, CT, Value, ValueLike


_rules: dict[jexc.Primitive, plum.Function] = {}

# Cache resolved dispatch methods keyed by (primitive, arg-types).
# Sentinel for "no matching rule; fall through to _default_process".
_DISPATCH_MISS = object()
_dispatch_cache: dict[tuple, Any] = {}
# A resolved rule, as called with filtered params, keyed by `id(rule)`.
_filtered_cache: dict[int, tuple[Any, Any]] = {}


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

    Keyword arguments are the parameters for this primitive, as passed to
    `prim.bind(... **params)`. A rule receives only the parameters it names
    (keyword-only, or positional-or-keyword with a default), or all of them if it takes
    `**kwargs`. Primitives pass parameters a rule rarely needs (`mul_p` passes
    `out_dtype`), and JAX adds new ones between releases, so a rule need not
    accept them; an unnamed param is dropped only when it is `None` (a
    primitive's "default" value), and is otherwise an error. The parameters are
    read, at first dispatch, through `functools.wraps` decorators (such as
    `jaxtyped` or `jax.jit`) from the innermost function; a rule whose signature
    cannot be read (a builtin) receives every param.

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
        rule: adapt it, e.g. `lambda q, *, y: int_pow(q, y)`.

    **Returns:**

    A decorator for registering a multiple dispatch rule with the specified primitive.
    """

    def _register(rule: CT, /) -> CT:
        if unwrap is None:
            _register_raw(primitive, rule, precedence)
        else:
            for method, types in _unwrapped(primitive, rule, unwrap):
                _register_raw(primitive, method, precedence, types)
        return rule

    return _register


def _register_raw(
    primitive: jexc.Primitive,
    rule: Any,
    precedence: int,
    types: "tuple[Any, ...] | None" = None,
    /,
) -> None:
    """Add one plum method for `primitive`, with these operand types if given."""
    try:
        existing_rule = _rules[primitive]
    except KeyError:

        def new_rule():
            raise NotImplementedError("Abstract primitive")  # pragma: no cover

        new_rule.__name__ = f"{primitive}_dispatcher"
        new_rule.__qualname__ = f"{primitive}_dispatcher"
        existing_rule = plum.Dispatcher().abstract(new_rule)

        _rules[primitive] = existing_rule
    if types is None:
        existing_rule.dispatch(rule, precedence=precedence)
    else:
        existing_rule.register(rule, plum.Signature(*types, precedence=precedence))
    # Invalidate all cached dispatch decisions so newly registered rules
    # are picked up on the next call.  Registration is rare (import-time)
    # so clearing the whole cache is cheaper than scanning for matching
    # keys and keeps the hot-path lookup at a single dict.get.
    _dispatch_cache.clear()
    _filtered_cache.clear()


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
# Building the plum methods for one registration
# ---------------------------------------------------------------------------


def _named_params(sig: inspect.Signature, /) -> "frozenset[str] | None":
    """Primitive params a rule can receive by name; `None` means any."""
    params = sig.parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    # What a primitive param could reach by keyword before filtering existed:
    # keyword-only parameters, and positional-or-keyword ones with a default
    # (as on main; one without a default is an operand).
    return frozenset(
        p.name
        for p in params
        if p.kind is p.KEYWORD_ONLY
        or (p.kind is p.POSITIONAL_OR_KEYWORD and p.default is not p.empty)
    )


def _filter(
    fn: Callable[..., Any],
    sig: inspect.Signature,
    primitive: jexc.Primitive,
    unwrap: "type[Value] | None" = None,
    /,
) -> "Callable[[dict[str, Any]], dict[str, Any]] | None":
    """How to filter params for `fn`; `None` when it takes them all.

    A param the rule does not name is dropped only when it is `None`, a
    primitive's "use the default" value (`out_dtype`, `out_sharding`,
    `sharding`, `accuracy`, ...). Any other value could change the result, so
    the rule must name it (or take `**kwargs`); otherwise it is an error, as it
    was before params were filtered.
    """
    named = _named_params(sig)
    if named is None:
        return None
    name = getattr(fn, "__name__", repr(fn))
    if unwrap is not None:
        name = f"{name} (unwrap={unwrap.__name__})"

    def keep(params: dict[str, Any], /) -> dict[str, Any]:
        if not params:
            return params
        extra = params.keys() - named
        if not extra:
            return params
        if unused := sorted(k for k in extra if params[k] is not None):
            msg = (
                f"the rule {name} for {primitive} does not accept the primitive "
                f"parameter(s) {unused}. "
                "Name them as keyword-only arguments, or take `**kwargs`."
            )
            raise TypeError(msg)
        return {k: v for k, v in params.items() if k in named}

    return keep


def _signature(fn: Callable[..., Any], /) -> inspect.Signature:
    """`inspect.signature`, leaving unresolvable annotations unevaluated.

    From Python 3.14 (PEP 649) reading a signature evaluates annotations, so a
    forward reference to a class defined later in the module would raise.
    """
    if sys.version_info >= (3, 14):
        import annotationlib  # pyright: ignore[reportMissingImports]

        return inspect.signature(
            fn,
            annotation_format=annotationlib.Format.FORWARDREF,  # pyright: ignore
        )
    return inspect.signature(fn)


def _filtered(primitive: jexc.Primitive, rule: Any, /) -> Any:
    """`rule`, as called by dispatch: receiving only the params it accepts.

    Plum dispatches on the rule as registered; its params are filtered only
    once it has been resolved, so its annotations are never touched.
    """
    try:
        return _filtered_cache[id(rule)][1]
    except KeyError:
        pass
    try:
        keep = _filter(rule, _signature(rule), primitive)
    except (TypeError, ValueError):  # no readable signature, e.g. a builtin
        keep = None
    if keep is None:
        call = rule
    else:

        def call(*args: Any, **params: Any) -> Any:
            return rule(*args, **keep(params))

    _filtered_cache[id(rule)] = (rule, call)  # keep `rule` alive with its id
    return call


def _unwrapped(
    primitive: jexc.Primitive, fn: Callable[..., Any], cls: Any, /
) -> "list[tuple[Callable[..., Any], tuple[Any, ...]]]":
    """One rule, with a signature per combination of `cls` and `ArrayLike`."""
    for name in ("unwrap_operands", "wrap_result"):
        if not hasattr(cls, name):
            msg = f"`unwrap={cls.__name__}` needs a `{name}` classmethod."
            raise TypeError(msg)
    try:
        sig = _signature(fn)
    except (TypeError, ValueError) as err:  # e.g. a builtin
        msg = (
            f"cannot read the signature of {fn!r} ({primitive}), which "
            f"`unwrap={cls.__name__}` needs to count its operands. Wrap it "
            "in a lambda that names them, e.g. `lambda x, y, **kw: fn(x, y)`."
        )
        raise TypeError(msg) from err
    keep = _filter(fn, sig, primitive, cls)
    params = list(sig.parameters.values())
    if any(p.kind is p.VAR_POSITIONAL for p in params):
        msg = (
            f"cannot unwrap operands for {fn!r} ({primitive}): it takes `*args`, so "
            "its number of operands is unknown. Name the operands, e.g. "
            "`lambda x, y, **kw: fn(x, y)`, or write a value-level rule."
        )
        raise TypeError(msg)
    arity = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
        for p in params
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

    def rule(*args: Any, **params: Any) -> Any:
        if keep is not None:
            params = keep(params)
        out = fn(*unwrap_operands(args), **params)
        if multiple:
            return [wrap_result(args, o) for o in out]
        return wrap_result(args, out)

    rule.__name__ = rule.__qualname__ = f"{primitive.name}_{cls.__name__.lower()}"
    return [
        (rule, types)
        for types in itertools.product((cls, ArrayLike), repeat=arity)
        if cls in types
    ]
