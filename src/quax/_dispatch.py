"""Multiple dispatch machinery for Quax."""

__all__ = ("register",)

import functools
import inspect
import itertools
import sys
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
    (keyword-only, or positional-or-keyword with a default), or all of them if it takes
    `**kwargs`. Primitives pass parameters a rule rarely needs (`mul_p` passes
    `out_dtype`), and JAX adds new ones between releases, so a rule need not
    accept them; an unnamed param is dropped only when it is `None` (a
    primitive's "default" value), and is otherwise an error. (A
    `functools.partial` or callable object whose annotations cannot be resolved
    when it is registered is registered as is, and must take `**kwargs`.)
    The parameters are read through `functools.wraps` decorators (such as
    `jaxtyped` or `jax.jit`), which forward them, from the innermost function.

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
        for method in _methods(primitive, rule, unwrap):
            _register_raw(primitive, method, precedence)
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


def _methods(
    primitive: jexc.Primitive, fn: Any, unwrap: "type[Value] | None", /
) -> list[Any]:
    """The plum methods to register for one rule."""
    try:
        sig = _signature(fn)
    except (TypeError, ValueError) as err:  # e.g. a builtin
        if unwrap is not None:
            msg = (
                f"cannot read the signature of {fn!r} ({primitive}), which "
                f"`unwrap={unwrap.__name__}` needs to count its operands. Wrap it "
                "in a lambda that names them, e.g. `lambda x, y, **kw: fn(x, y)`."
            )
            raise TypeError(msg) from err
        import warnings

        warnings.warn(
            f"cannot read the signature of {fn!r} ({primitive}), so it is "
            "registered as is and receives every primitive parameter. Give it "
            "`**kwargs`, or register a plain function instead.",
            stacklevel=3,
        )
        return [fn]
    keep = _filter(fn, sig, primitive, unwrap)
    if unwrap is None:
        return [fn if keep is None else _filtering(fn, keep)]
    return _unwrapped(primitive, fn, sig, unwrap, keep)


def _filtering(
    fn: Callable[..., Any], keep: "Callable[[dict[str, Any]], dict[str, Any]]", /
) -> Callable[..., Any]:
    """`fn`, receiving only the params `keep` passes.

    Plum dispatches on the wrapper exactly as on `fn`. For a function or a
    method, `inspect.signature` follows `__wrapped__` to `fn`, and the
    annotations dict is the underlying function's own, so plum resolving a
    forward reference (lazily, from that function's module) updates both. A
    `functools.partial` or callable object has its annotations resolved here,
    into fresh attributes; if they cannot be resolved yet, `fn` is registered
    as is, and then has to accept every param (`**kwargs`).
    """

    def rule(*args: Any, **params: Any) -> Any:
        return fn(*args, **keep(params))

    # Through `functools.wraps`-style wrappers (`jax.jit`, `eqx.filter_jit`).
    unwrapped = inspect.unwrap(fn)
    if inspect.ismethod(unwrapped):
        unwrapped = unwrapped.__func__
    if inspect.isfunction(unwrapped):
        for attr in ("__name__", "__qualname__", "__module__", "__doc__"):
            setattr(rule, attr, getattr(unwrapped, attr))
        try:
            rule.__annotations__ = unwrapped.__annotations__
        except Exception:  # noqa: BLE001
            # Python 3.14 (PEP 649): an annotation that cannot be evaluated yet
            # (a forward reference, a circular import). Evaluate it lazily, at
            # first dispatch, into `unwrapped`'s own dict, so that plum
            # resolving a quoted hint in it is seen through `__wrapped__` too.
            def annotate(format: int, /) -> dict[str, Any]:
                import annotationlib  # pyright: ignore[reportMissingImports]

                if format == annotationlib.Format.VALUE:
                    return unwrapped.__annotations__
                if format == annotationlib.Format.VALUE_WITH_FAKE_GLOBALS:
                    raise NotImplementedError
                return annotationlib.get_annotations(
                    unwrapped, format=annotationlib.Format(format)
                )

            rule.__annotate__ = annotate  # type: ignore[attr-defined]
        rule.__wrapped__ = fn  # type: ignore[attr-defined]
        return rule
    # The function whose annotations to resolve: through partials, jit
    # wrappers, bound methods and callable objects, in any nesting.
    base: Any = unwrapped
    for _ in range(16):
        if isinstance(base, functools.partial):
            base = base.func
        elif inspect.ismethod(base):
            base = base.__func__
        elif inspect.isfunction(base) or not callable(base):
            break
        elif hasattr(base, "__wrapped__"):
            base = inspect.unwrap(base)
        else:
            base = type(base).__call__
    try:
        if not inspect.isfunction(base):
            raise TypeError  # noqa: TRY301
        hints = typing.get_type_hints(base, include_extras=True)
    except Exception:  # not introspectable, or a forward reference not yet defined
        import warnings

        warnings.warn(
            f"cannot resolve the annotations of {fn!r} now, so it is registered "
            "as is and receives every primitive parameter. Give it `**kwargs`, or "
            "register a plain function instead.",
            stacklevel=4,
        )
        return fn
    sig = inspect.signature(fn)
    sig = sig.replace(
        parameters=[
            p.replace(annotation=hints.get(p.name, p.annotation))
            for p in sig.parameters.values()
        ],
        return_annotation=hints.get("return", sig.return_annotation),
    )
    rule.__signature__ = sig  # type: ignore[attr-defined]
    rule.__annotations__ = {
        p.name: p.annotation
        for p in sig.parameters.values()
        if p.annotation is not p.empty
    }
    rule.__name__ = rule.__qualname__ = (
        base.__name__
        if isinstance(unwrapped, functools.partial)
        else type(unwrapped).__name__
    )
    rule.__module__ = base.__module__
    return rule


def _unwrapped(
    primitive: jexc.Primitive,
    fn: Callable[..., Any],
    sig: inspect.Signature,
    cls: Any,
    keep: "Callable[[dict[str, Any]], dict[str, Any]] | None",
    /,
) -> list[Any]:
    """One method per combination of `cls` and `ArrayLike` operands."""
    for name in ("unwrap_operands", "wrap_result"):
        if not hasattr(cls, name):
            msg = f"`unwrap={cls.__name__}` needs a `{name}` classmethod."
            raise TypeError(msg)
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
    base = primitive.name

    methods = []
    for types in itertools.product((cls, ArrayLike), repeat=arity):
        if cls not in types:
            continue

        def rule(*args: Any, **params: Any) -> Any:
            if keep is not None:
                params = keep(params)
            out = fn(*unwrap_operands(args), **params)
            if multiple:
                return [wrap_result(args, o) for o in out]
            return wrap_result(args, out)

        parameters = [
            inspect.Parameter(f"x{i}", inspect.Parameter.POSITIONAL_ONLY, annotation=t)
            for i, t in enumerate(types)
        ]
        parameters.append(inspect.Parameter("params", inspect.Parameter.VAR_KEYWORD))
        rule.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
        rule.__annotations__ = {f"x{i}": t for i, t in enumerate(types)}
        operands = "_".join(
            cls.__name__.lower() if t is cls else "arraylike" for t in types
        )
        rule.__name__ = rule.__qualname__ = f"{base}_{operands}"
        methods.append(rule)
    return methods
