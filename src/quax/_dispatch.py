"""Multiple dispatch machinery for Quax."""

__all__ = ("lift", "register")

import inspect
import itertools
from collections.abc import Callable, Sequence
from typing import Any, cast, TypeAlias

import equinox as eqx
import jax
import jax.extend.core as jexc
import plum
from jaxtyping import ArrayLike

from ._dispatchable import dispatchable, DispatchableFunction
from ._values import _dense, _is_value, CT, Value, ValueLike


# Keyed by primitive, or by a `quax.dispatchable` function.
_rules: dict[jexc.Primitive | DispatchableFunction, plum.Function] = {}

# Cache resolved dispatch methods keyed by (primitive, arg-types).
# Sentinel for "no matching rule; fall through to _default_process".
_DISPATCH_MISS = object()
_dispatch_cache: dict[tuple, Any] = {}
# Primitives with rules whose all-dense case is a plain bind, so `quaxify`'s
# fast path may still bind them directly when every operand is a plain array.
# Add one with `_bind_dense_directly`, after registering Quax's own rules for
# it; registering another rule takes it out again, since that rule may match
# dense operands.
_bind_when_dense: set[jexc.Primitive] = set()
# Caches elsewhere (the quaxified bodies of `jit`, `scan`, ...) that hold
# results of dispatch, and so must be emptied when a rule is registered.
_caches_of_dispatch: list[dict] = []


def register(
    primitive: jexc.Primitive | DispatchableFunction | jax.custom_jvp,
    /,
    *,
    precedence: int = 0,
    unwrap: "type[Value] | None" = None,
) -> Callable[[CT], CT]:
    """Registers a multiple dispatch implementation for this JAX primitive, or for
    a whole [`quax.dispatchable`][] function or `jax.custom_jvp` function.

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
      dispatch implementation for. Alternatively a [`quax.dispatchable`][]
      function: the rule then replaces the whole function for the types it
      dispatches on, and has the function's signature. See
      [`quax.dispatchable`][] for the contract. Or a `jax.custom_jvp` function:
      see below.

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

    !!! Info "Registering a `jax.custom_jvp`"

        The first registration for a `jax.custom_jvp` replaces its body with a
        [`quax.dispatchable`][] one (`f.fun = quax.dispatchable(f.fun)`), and then
        registers the rule for that, so the rule takes the function's positional
        arguments -- including any `nondiff_argnums` ones -- and returns its
        output. Its own JVP rule is kept, and keeps applying under `jax.grad` on
        either side of [`quax.quaxify`][]: the rule replaces the function's value,
        not its declared derivative.

        This changes the function globally: every later trace of it, with or
        without Quax, contains a `quax_dispatch_call`. Values, derivatives and
        lowering are unchanged. It also calls `jax.clear_caches()`, so that no
        `jax.jit` cache keeps a trace of the old body. For a private JAX function
        (such as `jax._src.lax.lax.hypot`, which `jnp.hypot` is built on from JAX
        0.12.1), look it up with `getattr(module, name, None)`, as these come, go and
        move between JAX versions.
    """
    if isinstance(primitive, jax.custom_jvp):
        if not isinstance(primitive.fun, DispatchableFunction):
            primitive.fun = dispatchable(primitive.fun)
            jax.clear_caches()
        primitive = primitive.fun

    if not isinstance(primitive, (jexc.Primitive, DispatchableFunction)):
        raise TypeError(
            "`quax.register` takes a `jax.extend.core.Primitive`, a "
            "`quax.dispatchable` function or a `jax.custom_jvp` function, not "
            f"{type(primitive).__name__!r}."
        )
    name = getattr(primitive, "__name__", str(primitive))

    if unwrap is None:

        def _register(rule: CT, /) -> CT:
            _register_raw(primitive, rule, precedence, name=name)
            return rule

    else:
        if not isinstance(primitive, jexc.Primitive):
            msg = "`unwrap=` applies to a primitive, not a whole function."
            raise TypeError(msg)
        prim = primitive

        def _register(rule: CT, /) -> CT:
            method, combos = _unwrapped(prim, rule, unwrap)
            for types in combos:
                signature = plum.Signature(*types, precedence=precedence)
                _register_raw(prim, method, precedence, signature)
            return rule

    return _register


def _bind_dense_directly(primitive: jexc.Primitive, *own: Any) -> None:
    """Let the fast path bind `primitive` when its only rules are `own`.

    A rule registered earlier, by someone else, may match dense operands, and
    the fast path would skip it.
    """
    rules = _rules.get(primitive)
    try:
        # Reading `methods` makes plum resolve pending registrations, which
        # fails for a forward reference not defined yet: then leave it off.
        methods = [] if rules is None else rules.methods
    except Exception:  # noqa: BLE001
        return
    if all(m.implementation in own for m in methods):
        _bind_when_dense.add(primitive)


def _register_raw(
    primitive: jexc.Primitive | DispatchableFunction,
    rule: Any,
    precedence: int,
    signature: "plum.Signature | None" = None,
    /,
    *,
    name: str | None = None,
) -> None:
    """Add one plum method for `primitive`, with this signature if given.

    `name` names the dispatcher; it defaults to the primitive's.
    """
    try:
        existing_rule = _rules[primitive]
    except KeyError:

        def new_rule():
            raise NotImplementedError("Abstract primitive")  # pragma: no cover

        new_rule.__name__ = f"{name or primitive}_dispatcher"
        new_rule.__qualname__ = f"{name or primitive}_dispatcher"
        # Plum keeps one rule per signature (precedence included), so a second
        # rule with the same signature replaces the first; have plum say so.
        # plum types `abstract` as returning its argument's type; it returns a
        # `plum.Function`.
        existing_rule = cast(
            plum.Function, plum.Dispatcher(warn_redefinition=True).abstract(new_rule)
        )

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
    _clear_caches_of_dispatch()
    _bind_when_dense.discard(primitive)


def _clear_caches_of_dispatch() -> None:
    """Drop the quaxified bodies that were traced with the rules so far."""
    for cache in _caches_of_dispatch:
        cache.clear()


# ---------------------------------------------------------------------------
# Lifting plain arrays
# ---------------------------------------------------------------------------


def _lift_unregistered(x: Any, like: Value, /) -> Any:
    """The rule for a type with no rule of its own: there is no conversion."""
    del x, like
    return NotImplemented


class _Lift:
    """Convert a plain array to a [`quax.Value`][] type: `quax.lift(x, like)`.

    In `lax.scan(lambda c, v: (c + v, None), 0.0, xs)` with a `Value` for `xs`, the
    carry starts as a plain `0.0` and comes back from the body a `Value`. `lax.scan`,
    `lax.fori_loop` and `lax.while_loop` then call this, before the loop runs, to start
    the carry as a `Value` too. Reverse-mode autodiff of a `scan` inside `quaxify` does
    the same with its plain zero cotangents.

    Register a rule with `quax.lift.register` if a plain array has one meaning as your
    type. It is chosen by its annotations, as for [`quax.register`][].

    !!! Example

        ```python
        @quax.lift.register
        def lift_doubleword(x: ArrayLike, like: DoubleWord):
            return DoubleWord(jnp.asarray(x, like.hi.dtype), jnp.zeros_like(like.lo))
        ```

    Annotate `x` as `ArrayLike`: a carry that starts as `0.0` arrives as a scalar, not
    a `jax.Array`. A rule for a class also applies to its subclasses, so build a
    `type(like)` if the class has any.

    **Arguments:**

    - `x`: the plain array.
    - `like`: a `Value` with the structure, metadata, shapes and dtypes to convert to.
        A loop passes one whose arrays are zeros, so a rule must not use their contents.

    **Returns:**

    A `Value` with the structure, shapes and dtypes of `like`, or `NotImplemented` if
    there is no conversion, as for a type with no rule. A loop then uses the carry's one
    array as the `Value`'s only array, and raises a `TypeError` for a `Value` that does
    not consist of one array of that shape and dtype. It also raises one if a rule
    returns anything else.
    """

    def __init__(self) -> None:
        def lift(x, like, /):
            raise NotImplementedError("Abstract function")  # pragma: no cover

        self._rules = cast(
            plum.Function, plum.Dispatcher(warn_redefinition=True).abstract(lift)
        )
        self._rules.dispatch(_lift_unregistered)

    def __call__(self, x: ArrayLike, like: Value, /) -> Any:
        return self._rules(x, like)

    def register(self, rule: CT, /) -> CT:
        """Register a rule of `quax.lift`, dispatched on its annotations."""
        self._rules.dispatch(rule)
        # A loop body is cached with the carry entries that were lifted for it.
        _clear_caches_of_dispatch()
        return rule

    def _has_rule(self, x: Any, like: Value, /) -> bool:
        method, _ = self._rules.resolve_method((x, like))
        return method is not _lift_unregistered


lift = _Lift()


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
