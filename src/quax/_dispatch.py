"""Multiple dispatch machinery for Quax."""

__all__ = ("register",)

import functools
import inspect
import types
import typing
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
    (keyword-only or positional-or-keyword), or all of them if it takes
    `**kwargs`. Primitives pass parameters a rule rarely needs (`mul_p` passes
    `out_dtype`), and JAX adds new ones between releases, so a rule need not
    accept them.

    !!! Example

        A rule can also be written against a `Value`'s inner representation, for
        example the hijax leaf of a [`quax.experimental.hijax.HiValue`][]:
        ```python
        quax.register(lax.mul_p, unwrap=Unitful)(hi.mul)
        ```

    **Arguments:**

    - `primitive`: The `jax.extend.core.Primitive` to provide a multiple
      dispatch implementation for.

    - `precedence`: The precedence of this rule.
        See `plum.Dispatcher.dispatch` for details.

    - `unwrap`: A `Value` class whose operands are *unwrapped*
        before the rule is called and whose result is wrapped back up, so that
        the rule is written against the class's inner representation -- for a
        [`quax.experimental.hijax.HiValue`][] that is its hijax leaf, so a hijax
        function such as `hi.mul` can be registered directly. The class must
        provide `unwrap_operands(args)` and `wrap_result(args, out)` classmethods.
        It is inferred when a positional parameter is annotated with a leaf type
        that a `HiValue` subclass declared (`leaf: UnitfulArray`).

    Union annotations that mix `Value` subclasses with plain types (for example
    `x: Unitful | ArrayLike`) are expanded into one signature per combination,
    and the combination with no `Value` operand at all is not registered, so a
    rule never claims a primitive applied to plain arrays only. (Before this, such
    a rule also matched all-array calls.) An unwrapped rule needs a fixed number
    of operands: its positional parameters without defaults, so a `*args`
    function is refused.

    **Returns:**

    A decorator for registering a multiple dispatch rule with the specified primitive.
    """

    def _register(rule: CT, /) -> CT:
        for generated in _expand_rule(primitive, rule, unwrap):
            _register_raw(primitive, generated, precedence)
        return rule

    return _register


def _register_raw(primitive: jexc.Primitive, rule: Any, precedence: int, /) -> None:
    """Add one plum method for `primitive`; the pre-prototype `register` body."""
    if True:  # keep the original indentation for a readable diff
        try:
            existing_rule = _rules[primitive]
        except KeyError:

            def new_rule():
                raise NotImplementedError("Abstract primitive")  # pragma: no cover

            new_rule.__name__ = f"{primitive}_dispatcher"
            new_rule.__qualname__ = f"{primitive}_dispatcher"
            existing_rule = plum.Dispatcher().abstract(new_rule)

            _rules[primitive] = existing_rule
        existing_rule.dispatch(rule, precedence=precedence)
        # Invalidate all cached dispatch decisions so newly registered rules
        # are picked up on the next call.  Registration is rare (import-time)
        # so clearing the whole cache is cheaper than scanning for matching
        # keys and keeps the hot-path lookup at a single dict.get.
        _dispatch_cache.clear()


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
# One `register` for value-level and unwrapped (leaf-level) rules
# ---------------------------------------------------------------------------

# Leaf types declared by `Value` classes that hold a single inner value (today:
# `HiValue` subclasses declaring `leaf: SomeHiType`). An annotation naming one
# of these makes `register` unwrap that class's operands.
_leaf_owners: dict[type, type] = {}


def _register_leaf_type(leaf_type: type, owner: type, /) -> None:
    """Record that `owner` (a `Value` class) wraps values of `leaf_type`."""
    _leaf_owners[leaf_type] = owner


def _members(annotation: Any, /) -> list[Any]:
    """The members of a union annotation, or `[annotation]`."""
    import typing

    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return list(typing.get_args(annotation))
    return [annotation]


def _grouped(annotation: Any, /) -> list[Any]:
    """Split an annotation into its `Value` classes and one group of the rest.

    `Zero | ArrayLike` flattens into a union of a dozen members; keep the
    plain ones together so expansion makes `(Zero,)` and `(ArrayLike,)`, not one
    signature per scalar type.
    """
    import operator

    members = _members(annotation)
    values = [m for m in members if _is_value_cls(m)]
    rest = [m for m in members if not _is_value_cls(m)]
    if rest:
        values.append(
            functools.reduce(operator.or_, rest) if len(rest) > 1 else rest[0]
        )
    return values


def _is_value_cls(t: Any, /) -> bool:
    return isinstance(t, type) and issubclass(t, Value)


def _hints(fn: Callable[..., Any], /) -> dict[str, Any]:

    try:
        return typing.get_type_hints(fn)
    except Exception:  # unresolvable string annotations, lambdas, builtins
        return getattr(fn, "__annotations__", {}) or {}


def _forwarded_params(fn: Callable[..., Any], /) -> "set[str] | None":
    """Primitive params to pass to a rule; `None` means all of them.

    A primitive passes every parameter it carries (`mul_p` passes `out_dtype`,
    `reduce_sum_p` passes `out_sharding`, and new JAX versions add more), so a
    rule receives only the ones it names -- or all of them if it takes
    `**kwargs`.
    """

    params = inspect.signature(fn).parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return {
        p.name for p in params if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    }


def _filtering(fn: Callable[..., Any], /) -> Callable[..., Any]:
    """`fn`, made to drop primitive params it does not name.

    Returned unchanged when `fn` takes `**kwargs`. Otherwise wrapped, keeping a
    signature with resolved annotations, so that plum dispatches on the wrapper
    exactly as it would on `fn`.
    """

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # e.g. a builtin; leave it alone
        return fn
    forwarded = _forwarded_params(fn)
    if forwarded is None:
        return fn

    def rule(*args: Any, **params: Any) -> Any:
        return fn(*args, **{k: v for k, v in params.items() if k in forwarded})

    hints = _hints(fn)
    rule.__signature__ = sig.replace(  # type: ignore[attr-defined]
        parameters=[
            p.replace(annotation=hints.get(p.name, p.annotation))
            for p in sig.parameters.values()
        ]
    )
    rule.__annotations__ = dict(hints)
    rule.__name__ = getattr(fn, "__name__", "rule")
    rule.__qualname__ = getattr(fn, "__qualname__", rule.__name__)
    rule.__module__ = getattr(fn, "__module__", __name__)
    rule.__doc__ = getattr(fn, "__doc__", None)
    rule.__wrapped__ = fn  # type: ignore[attr-defined]
    return rule


def _expand_rule(
    primitive: jexc.Primitive, fn: Any, unwrap: "type[Value] | None", /
) -> list[Any]:
    """Turn one user rule into the plum methods to register.

    Every rule receives only the primitive params it names (see
    `_forwarded_params`). A value-level rule with no mixed unions is otherwise
    registered as written.
    """
    import itertools

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    variadic = any(p.kind is p.VAR_POSITIONAL for p in params)
    operands = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.default is p.empty
    ]
    hints = _hints(fn)

    # Infer `unwrap` from a leaf-type annotation.
    if unwrap is None:
        owners = {
            _leaf_owners[m]
            for p in operands
            for m in _members(hints.get(p.name, p.annotation))
            if isinstance(m, type) and m in _leaf_owners
        }
        if len(owners) > 1:
            msg = (
                f"rule {fn!r} for {primitive} names the leaf types of several "
                f"Value classes {sorted(o.__name__ for o in owners)}; an unwrapped "
                "rule belongs to one class. Write a value-level rule instead."
            )
            raise TypeError(msg)
        unwrap = next(iter(owners), None)

    if unwrap is None:
        # Value-level rule. Expand only unions that mix Values with plain types.
        if variadic:
            return [_filtering(fn)]
        per_operand: list[list[Any]] = []
        mixed = False
        for p in operands:
            ann = hints.get(p.name, p.annotation)
            members = _grouped(ann) if ann is not p.empty else [Any]
            if any(map(_is_value_cls, members)) and not all(
                map(_is_value_cls, members)
            ):
                mixed = True
            per_operand.append(members)
        if not mixed:
            return [_filtering(fn)]
        filtered = _filtering(fn)
        return [
            _with_signature(_call_through(filtered), primitive, combo, fn)
            for combo in itertools.product(*per_operand)
            if any(map(_is_value_cls, combo))
        ]

    # Unwrapped (leaf-level) rule.
    for name in ("unwrap_operands", "wrap_result"):
        if not hasattr(unwrap, name):
            msg = f"`unwrap={unwrap.__name__}` needs a `{name}` classmethod."
            raise TypeError(msg)
    if variadic:
        msg = (
            f"cannot unwrap operands for {fn!r} ({primitive}): it takes `*args`, so "
            "its number of operands is unknown. Name the operands, e.g. "
            "`lambda x, y, **kw: fn(x, y)`, or write a value-level rule."
        )
        raise TypeError(msg)
    if not operands:
        msg = (
            f"cannot infer the number of operands of the rule for {primitive}: "
            f"{fn!r} takes no positional parameters without defaults. Name them, "
            "e.g. `lambda x, y, **kw: fn(x, y)`."
        )
        raise ValueError(msg)
    import operator

    per_operand = []
    for p in operands:
        ann = hints.get(p.name, p.annotation)
        if ann is p.empty or ann is Any:
            per_operand.append([unwrap, ArrayLike])
            continue
        raw = _members(ann)
        mapped = [
            unwrap if isinstance(m, type) and _leaf_owners.get(m) is unwrap else m
            for m in raw
        ]
        if Any in mapped:
            mapped = [m for m in mapped if m is not Any] + [unwrap, ArrayLike]
        rebuilt = functools.reduce(operator.or_, dict.fromkeys(mapped))
        per_operand.append(_grouped(rebuilt))
    forwarded = _forwarded_params(fn)
    rule = _unwrapping(primitive, fn, unwrap, forwarded)
    return [
        _with_signature(rule, primitive, combo, fn)
        for combo in itertools.product(*per_operand)
        if unwrap in combo
    ]


def _call_through(fn: Callable[..., Any], /) -> Callable[..., Any]:
    def rule(*args: Any, **params: Any) -> Any:
        return fn(*args, **params)

    return rule


def _unwrapping(
    primitive: jexc.Primitive,
    fn: Callable[..., Any],
    cls: Any,
    forwarded: "set[str] | None",
    /,
) -> Callable[..., Any]:
    def rule(*args: Any, **params: Any) -> Any:
        inner = cls.unwrap_operands(args)
        if forwarded is not None:
            params = {k: v for k, v in params.items() if k in forwarded}
        out = fn(*inner, **params)
        if primitive.multiple_results:
            return [cls.wrap_result(args, o) for o in out]
        return cls.wrap_result(args, out)

    return rule


def _with_signature(
    rule: Callable[..., Any],
    primitive: jexc.Primitive,
    types: Sequence[Any],
    original: Callable[..., Any],
    /,
) -> Callable[..., Any]:
    """Give a generated rule a plum-visible signature and a readable name."""

    inner = rule

    def generated(*args: Any, **params: Any) -> Any:  # a fresh object per signature
        return inner(*args, **params)

    parameters = [
        inspect.Parameter(f"x{i}", inspect.Parameter.POSITIONAL_ONLY, annotation=t)
        for i, t in enumerate(types)
    ]
    parameters.append(inspect.Parameter("params", inspect.Parameter.VAR_KEYWORD))
    generated.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    generated.__annotations__ = {f"x{i}": t for i, t in enumerate(types)}
    operands = "_".join(
        t.__name__.lower() if _is_value_cls(t) else "arraylike" for t in types
    )
    base = getattr(original, "__name__", "rule")
    if base in ("<lambda>", "_"):
        base = primitive.name
    generated.__name__ = generated.__qualname__ = f"{base}_{operands}"
    return generated
