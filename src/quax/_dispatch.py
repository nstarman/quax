"""Multiple dispatch machinery for Quax."""

__all__ = ("register",)

import functools
import inspect
import itertools
import operator
import types
import typing
from collections.abc import Callable, Sequence
from typing import Any, cast, TypeAlias

import equinox as eqx
import jax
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
    """Add one plum method for `primitive`."""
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


def _register_leaf_type(leaf_type: Any, owner: type, /) -> None:
    """Record that `owner` (a `Value` class) wraps values of `leaf_type`.

    Only a dedicated leaf class is recorded: `Any`, builtins, arrays and quax
    values are ignored, since claiming one would turn unrelated rules into
    unwrapped ones. A subclass re-declaring its base's leaf type leaves the base
    as the owner (an unwrapped rule for the base also covers the subclass); two
    unrelated classes claiming one leaf type is an error.
    """
    if (
        leaf_type is Any
        or not isinstance(leaf_type, type)
        or leaf_type.__module__ == "builtins"
        or issubclass(leaf_type, (jax.Array, Value))
    ):
        return
    existing = _leaf_owners.get(leaf_type)
    if existing is None or issubclass(existing, owner):
        _leaf_owners[leaf_type] = owner
    elif not issubclass(owner, existing):
        msg = (
            f"{owner.__name__} and {existing.__name__} both declare "
            f"`leaf: {leaf_type.__name__}`, so `quax.register` cannot tell which "
            "one a rule annotated with it belongs to. Give one of them a leaf "
            "type of its own, or pass `unwrap=` explicitly."
        )
        raise TypeError(msg)


def _owns(cls: type, leaf_type: Any, /) -> bool:
    """Whether an operand annotated `leaf_type` is unwrapped from `cls`."""
    owner = _leaf_owners.get(leaf_type) if isinstance(leaf_type, type) else None
    return owner is not None and issubclass(cls, owner)


def _members(annotation: Any, /) -> list[Any]:
    """The members of a union annotation, or `[annotation]`."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return list(typing.get_args(annotation))
    return [annotation]


def _is_value_cls(t: Any, /) -> bool:
    return isinstance(t, type) and issubclass(t, Value)


def _grouped(annotation: Any, /) -> list[Any]:
    """Split an annotation into its `Value` classes and one group of the rest.

    `Zero | ArrayLike` flattens into a union of a dozen members; keep the
    plain ones together so expansion makes `(Zero,)` and `(ArrayLike,)`, not one
    signature per scalar type.
    """
    members = _members(annotation)
    values = [m for m in members if _is_value_cls(m)]
    rest = [m for m in members if not _is_value_cls(m)]
    if rest:
        values.append(functools.reduce(operator.or_, rest))
    return values


def _hints(fn: Callable[..., Any], /) -> "dict[str, Any] | None":
    """`fn`'s resolved annotations, or `None` if they cannot be resolved yet.

    A forward reference to a class defined later in the module is only
    resolvable when plum first dispatches, from `fn`'s own globals.
    """
    try:
        return typing.get_type_hints(fn)
    except Exception:  # unresolvable string annotations, builtins
        return None


def _forwarded_params(sig: inspect.Signature, /) -> "frozenset[str] | None":
    """Primitive params to pass to a rule; `None` means all of them.

    A primitive passes every parameter it carries (`mul_p` passes `out_dtype`,
    `reduce_sum_p` passes `out_sharding`, and new JAX versions add more), so a
    rule receives only the ones it names -- or all of them if it takes
    `**kwargs`.
    """
    params = sig.parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return frozenset(
        p.name for p in params if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    )


def _calling(
    fn: Callable[..., Any], forwarded: "frozenset[str] | None", /
) -> Callable[..., Any]:
    """A fresh function calling `fn` with only the `forwarded` params."""
    if forwarded is None:

        def rule(*args: Any, **params: Any) -> Any:
            return fn(*args, **params)

    elif not forwarded:

        def rule(*args: Any, **params: Any) -> Any:
            return fn(*args)

    else:

        def rule(*args: Any, **params: Any) -> Any:
            return fn(*args, **{k: v for k, v in params.items() if k in forwarded})

    return rule


def _unwrapping(
    primitive: jexc.Primitive,
    fn: Callable[..., Any],
    cls: Any,
    forwarded: "frozenset[str] | None",
    /,
) -> Callable[..., Any]:
    """A fresh function unwrapping `cls` operands for `fn` and rewrapping."""
    unwrap_operands, wrap_result = cls.unwrap_operands, cls.wrap_result
    multiple = primitive.multiple_results

    def rule(*args: Any, **params: Any) -> Any:
        if forwarded is not None:
            params = {k: v for k, v in params.items() if k in forwarded}
        out = fn(*unwrap_operands(args), **params)
        if multiple:
            return [wrap_result(args, o) for o in out]
        return wrap_result(args, out)

    return rule


def _expand_rule(
    primitive: jexc.Primitive, fn: Any, unwrap: "type[Value] | None", /
) -> list[Any]:
    """Turn one user rule into the plum methods to register.

    Every rule receives only the primitive params it names (see
    `_forwarded_params`). A value-level rule with no mixed unions is otherwise
    registered as written.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # e.g. a builtin; leave it alone
        if unwrap is not None:
            raise
        return [fn]
    params = list(sig.parameters.values())
    variadic = any(p.kind is p.VAR_POSITIONAL for p in params)
    operands = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        and p.default is p.empty
    ]
    forwarded = _forwarded_params(sig)
    hints = _hints(fn)

    def annotation(p: inspect.Parameter) -> Any:
        return p.annotation if hints is None else hints.get(p.name, p.annotation)

    # Infer `unwrap` from a leaf-type annotation.
    if unwrap is None and hints is not None:
        owners = {
            _leaf_owners[m]
            for p in operands
            for m in _members(annotation(p))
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
        return _expand_value_rule(primitive, fn, sig, hints, operands, variadic)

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
    if hints is None:
        msg = (
            f"cannot resolve the annotations of {fn!r} ({primitive}), which an "
            "unwrapped rule needs to choose its operand types. Define the "
            "annotated classes before registering, or drop the annotations."
        )
        raise TypeError(msg)

    per_operand = []
    for p in operands:
        ann = annotation(p)
        if ann is p.empty or ann is Any:
            per_operand.append([unwrap, ArrayLike])
            continue
        mapped = [unwrap if _owns(unwrap, m) else m for m in _members(ann)]
        if Any in mapped:
            mapped = [m for m in mapped if m is not Any] + [unwrap, ArrayLike]
        per_operand.append(
            _grouped(functools.reduce(operator.or_, dict.fromkeys(mapped)))
        )
    combos = [c for c in itertools.product(*per_operand) if unwrap in c]
    if not combos:
        msg = (
            f"rule {fn!r} for {primitive} has no operand that `unwrap="
            f"{unwrap.__name__}` applies to: annotate one with "
            f"{unwrap.__name__}'s leaf type, `{unwrap.__name__}`, `Any`, or leave "
            "it unannotated."
        )
        raise TypeError(msg)
    return [
        _annotated(_unwrapping(primitive, fn, unwrap, forwarded), primitive, c, fn)
        for c in combos
    ]


def _expand_value_rule(
    primitive: jexc.Primitive,
    fn: Callable[..., Any],
    sig: inspect.Signature,
    hints: "dict[str, Any] | None",
    operands: list[inspect.Parameter],
    variadic: bool,
    /,
) -> list[Any]:
    """The plum methods for a rule written against `Value`s."""
    forwarded = _forwarded_params(sig)
    if hints is None:
        # Unresolvable yet (a forward reference): register `fn` itself, so plum
        # resolves its annotations later from `fn`'s own module. Parameter
        # filtering needs a wrapper, which could not resolve them.
        return [fn]
    if not variadic:
        per_operand = [_grouped(hints.get(p.name, Any)) for p in operands]
        mixed = any(
            any(map(_is_value_cls, members)) and not all(map(_is_value_cls, members))
            for members in per_operand
        )
        if mixed:
            return [
                _annotated(_calling(fn, forwarded), primitive, combo, fn)
                for combo in itertools.product(*per_operand)
                if any(map(_is_value_cls, combo))
            ]
    if forwarded is None:
        return [fn]
    # Same signature, so plum dispatches on the wrapper exactly as on `fn`.
    rule = _calling(fn, forwarded)
    rule.__signature__ = sig.replace(  # type: ignore[attr-defined]
        parameters=[
            p.replace(annotation=hints.get(p.name, p.annotation))
            for p in sig.parameters.values()
        ]
    )
    rule.__annotations__ = dict(hints)
    for attr in ("__name__", "__qualname__", "__module__", "__doc__"):
        if hasattr(fn, attr):
            setattr(rule, attr, getattr(fn, attr))
    rule.__wrapped__ = fn  # type: ignore[attr-defined]
    return [rule]


def _annotated(
    rule: Callable[..., Any],
    primitive: jexc.Primitive,
    types: Sequence[Any],
    original: Callable[..., Any],
    /,
) -> Callable[..., Any]:
    """Give a fresh generated rule a plum-visible signature and readable name."""
    parameters = [
        inspect.Parameter(f"x{i}", inspect.Parameter.POSITIONAL_ONLY, annotation=t)
        for i, t in enumerate(types)
    ]
    parameters.append(inspect.Parameter("params", inspect.Parameter.VAR_KEYWORD))
    rule.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    rule.__annotations__ = {f"x{i}": t for i, t in enumerate(types)}
    operands = "_".join(
        t.__name__.lower() if _is_value_cls(t) else "arraylike" for t in types
    )
    base = getattr(original, "__name__", "rule")
    if base in ("<lambda>", "_"):
        base = primitive.name
    rule.__name__ = rule.__qualname__ = f"{base}_{operands}"
    return rule
