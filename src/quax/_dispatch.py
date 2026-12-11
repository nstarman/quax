"""Multiple dispatch machinery for Quax."""

__all__ = ("register",)

import functools
import inspect
import itertools
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any, cast, TypeAlias

import equinox as eqx
import jax.extend.core as jexc
import numpy as np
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
# Caches elsewhere (the quaxified bodies of `jit`, `scan`, ...) that hold
# results of dispatch, and so must be emptied when a rule is registered.
_caches_of_dispatch: list[dict] = []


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
            replaced: list[tuple[Any, plum.Signature]] = []
            for types in combos:
                signature = plum.Signature(*types, precedence=precedence)
                replaced += _register_raw(
                    primitive, method, precedence, signature, rule, False
                )
            if replaced:  # one warning for the one registration
                _warn_replaced(primitive, rule, replaced)
            return rule

    return _register


def _register_raw(
    primitive: jexc.Primitive,
    rule: Any,
    precedence: int,
    signature: "plum.Signature | None" = None,
    origin: Any = None,
    warn: bool = True,
    /,
) -> list[tuple[Any, "plum.Signature"]]:
    """Add one plum method for `primitive`, with this signature if given.

    `origin` is the function the user registered (`rule` itself, unless
    `unwrap=` generated it), and is what a redefinition is reported against.
    Returns the `(earlier rule, signature)` this replaced, if any, having
    warned about it unless `warn` is false.
    """
    origin = rule if origin is None else origin
    keys, replaced = _replaced_rule(primitive, rule, precedence, signature, origin)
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
    for cache in _caches_of_dispatch:
        cache.clear()
    # Recorded, and reported, only once plum has the rule: a warning raised as
    # an error must not leave this record out of step with plum.
    for key in keys:
        _registered.setdefault(primitive, {})[key] = origin
    if replaced and warn:
        _warn_replaced(primitive, origin, replaced)
    return replaced


def _replaced_rule(
    primitive: jexc.Primitive,
    rule: Any,
    precedence: int,
    signature: "plum.Signature | None",
    origin: Any,
    /,
) -> tuple[list["plum.Signature"], list[tuple[Any, "plum.Signature"]]]:
    """`rule`'s signatures, and the `(earlier rule, signature)`s it would replace.

    Plum keeps one method per signature (precedence included), so a second rule
    with the same signature replaces the first without a word. Registering the
    same definition again (a re-run notebook cell, say) is not a replacement.
    The list of signatures is empty when they cannot be worked out yet.
    """
    _resolve_unresolved(primitive)
    if signature is None:
        signatures = _signatures(rule, precedence)
        if signatures is None:
            # An annotation plum cannot resolve yet (a forward reference): plum
            # will resolve it lazily. Compare it once it can be resolved.
            _unresolved.setdefault(primitive, []).append((rule, precedence, origin))
            return [], []
    else:
        signatures = [signature]
    return signatures, _replacing(primitive, signatures, origin)


def _signatures(rule: Any, precedence: int, /) -> "list[plum.Signature] | None":
    """The signatures plum registers `rule` under, or `None` if not resolvable yet.

    A positional parameter with a default gives one signature with it and one
    without, as plum does.
    """
    try:
        signature = plum.Signature.from_callable(rule, precedence=precedence)
    except Exception:  # noqa: BLE001
        return None
    try:
        from plum._signature import append_default_args

        return list(append_default_args(signature, rule))
    except Exception:  # noqa: BLE001  (plum moved it; the full one will do)
        return [signature]


def _replacing(
    primitive: jexc.Primitive, signatures: list["plum.Signature"], origin: Any, /
) -> list[tuple[Any, "plum.Signature"]]:
    seen = _registered.get(primitive, {})
    return [
        (seen[sig], sig)
        for sig in signatures
        if sig in seen and not _same_definition(seen[sig], origin)
    ]


# Rules whose signature could not be worked out when they were registered.
_unresolved: dict[jexc.Primitive, list[tuple[Any, int, Any]]] = {}


def _resolve_unresolved(primitive: jexc.Primitive, /) -> None:
    """Record the rules for `primitive` that can be resolved now.

    Warns about what each replaced, which plum did when it resolved them.
    """
    pending = _unresolved.get(primitive)
    if not pending:
        return
    still = []
    for rule, precedence, origin in pending:
        signatures = _signatures(rule, precedence)
        if signatures is None:
            still.append((rule, precedence, origin))
            continue
        if replaced := _replacing(primitive, signatures, origin):
            _warn_replaced(primitive, origin, replaced)
        for sig in signatures:
            _registered.setdefault(primitive, {})[sig] = origin
    _unresolved[primitive] = still


def _warn_replaced(
    primitive: jexc.Primitive,
    origin: Any,
    replaced: list[tuple[Any, "plum.Signature"]],
    /,
) -> None:
    """Warn, at the user's registration, that `origin` replaced earlier rules."""
    earlier = list(dict.fromkeys(_describe(prev) for prev, _ in replaced))
    signatures = ", ".join(str(sig) for _, sig in replaced)
    plural = "s" if len(replaced) > 1 else ""
    msg = (
        f"{_describe(origin)} replaces {' and '.join(earlier)} as the rule for "
        f"`{primitive}` with signature{plural} {signatures}, so the earlier rule "
        "will no longer be used there. A rule is replaced only by one with the "
        "same signature and `precedence`."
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


def _same_definition(a: Any, b: Any, seen: set | None = None, /) -> bool:
    """Whether `a` and `b` are one definition, perhaps executed twice.

    Re-running a notebook cell, or reloading a module, makes a new function
    object from the same source; that is not a replacement worth reporting.
    Functions are compared by their code (not by name: every lambda is called
    `<lambda>`), defaults and closures, so two closures a factory made over
    different values are different rules. A function in a closure is compared
    the same way; `seen` holds the pairs already being compared, as a rule may
    refer to itself.
    """
    if a is b:
        return True
    seen = set() if seen is None else seen
    if (id(a), id(b)) in seen:
        return True
    seen.add((id(a), id(b)))
    if isinstance(a, functools.partial) and isinstance(b, functools.partial):
        return (
            _same_definition(a.func, b.func, seen)
            and _equal(a.args, b.args)
            and _equal(a.keywords, b.keywords)
        )
    code_a, code_b = getattr(a, "__code__", None), getattr(b, "__code__", None)
    if code_a is None or code_b is None:
        return _equal(a, b)
    return (
        _same_code(a, b)
        and _equal(getattr(a, "__defaults__", None), getattr(b, "__defaults__", None))
        and _equal(
            getattr(a, "__kwdefaults__", None), getattr(b, "__kwdefaults__", None)
        )
        and _same_closure(a, b, seen)
    )


def _same_code(a: Any, b: Any, /) -> bool:
    """Same module, code and bound instance.

    Not the file name or line: a re-run notebook cell has new ones.
    """
    return (
        getattr(a, "__module__", None) == getattr(b, "__module__", None)
        and getattr(a, "__self__", None) is getattr(b, "__self__", None)
        and _code_key(a.__code__) == _code_key(b.__code__)
    )


def _code_key(code: Any, /) -> tuple:
    # A constant with its type, as `1 == 1.0 == True`.
    consts = tuple(
        _code_key(c) if hasattr(c, "co_code") else (type(c), c) for c in code.co_consts
    )
    return (code.co_name, code.co_code, consts, code.co_names, code.co_varnames)


def _same_closure(a: Any, b: Any, seen: set, /) -> bool:
    cells_a, cells_b = a.__closure__ or (), b.__closure__ or ()
    if len(cells_a) != len(cells_b):
        return False
    for cell_a, cell_b in zip(cells_a, cells_b, strict=True):
        x, y = _contents(cell_a), _contents(cell_b)
        if x is y or (x is cell_a and y is cell_b):  # the same, or both empty
            continue
        if callable(x) and callable(y):
            if not _same_definition(x, y, seen):
                return False
        elif not _equal(x, y):
            return False
    return True


def _contents(cell: Any, /) -> Any:
    try:
        return cell.cell_contents
    except ValueError:  # an empty cell
        return cell


def _equal(x: Any, y: Any, /) -> bool:
    """`x == y`, also for arrays, and for containers of them."""
    if x is y:
        return True
    if isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)):
        return (
            type(x) is type(y)
            and len(x) == len(y)
            and all(_equal(a, b) for a, b in zip(x, y, strict=True))
        )
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(_equal(x[k], y[k]) for k in x)
    try:
        return bool(x == y)
    except Exception:  # noqa: BLE001  (an array: `==` is elementwise)
        pass
    try:
        return bool(np.array_equal(x, y))  # pyright: ignore[reportArgumentType]
    except Exception:  # noqa: BLE001
        return False


def _describe(fn: Any, /) -> str:
    name = getattr(fn, "__qualname__", None)
    if name is None:
        return f"`{fn!r}`"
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
