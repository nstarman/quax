"""Build a `quax.Value` on top of a `jax.experimental.hijax` type.

Quax and hijax answer opposite questions -- Quax runs *existing* code on your
type, hijax gives a *new* type its own operations -- and the way to get both is
to put a hijax value in the single leaf of a `quax.ArrayValue`. Quax stays on
the outside dispatching unmodified `jnp` code; hijax owns the inside, where the
type lives and where a cotangent can carry different metadata than its primal.
[Quax and hijax](../hijax.md) explains when that is worth doing.

This module removes the boilerplate of that arrangement.
[`HiValue`][quax.experimental.hijax.HiValue] is the wrapper, and
`quax.register(primitive, unwrap=YourValue)` wires a `lax` primitive to a hijax
function. It also re-exports the hijax names it resolves,
so that a rename upstream is absorbed here rather than in your code.

!!! warning

    Experimental, and doubly so: `jax.experimental.hijax` is itself experimental
    and has renamed things in most recent releases. This module tracks it.
"""

__all__ = (
    "HIJAX_FLOOR",
    "HiPrim",
    "HiPspec",
    "HiType",
    "HiValue",
    "MappingSpec",
    "ShapedArray",
    "instantiate_zeros",
    "register_hitype",
)

from collections.abc import Sequence
from typing import Any, Final

import equinox as eqx
import jax
import jax._src.core as jax_core
import jax.extend.core as jexc
from jax._src.ad_util import add_jaxvals_p
from jaxtyping import ArrayLike

from .._compat import hi_aval, is_hi_type, JAX_VERSION
from .._dispatch import _bind_dense_directly, _default_process, lift, register
from .._quaxify import quaxify
from .._values import ArrayValue, Value, ValueLike


# ---------------------------------------------------------------------------
# Resolving the hijax API
# ---------------------------------------------------------------------------
#
# Hijax's surface has moved every few releases: `HiType` and `register_hitype`
# appeared in JAX 0.8.2, `HiPspec` in 0.9.2, `MappingSpec` became public in
# 0.11.0, and the primitive base class `VJPHiPrimitive` is renamed `HiPrim`
# after 0.11.1. Resolve the names by probing rather than pinning a version, so
# that a rename is a no-op here and downstream code never spells either name.

HIJAX_FLOOR: Final = "0.10.2"
"""The oldest JAX this module is tested against.

Informational: it is not compared with the installed JAX. Importing works on any
JAX whose hijax exports the names resolved below, and raises `ImportError`
otherwise. Hijax exists earlier, but with a different enough surface (`MappingSpec`
is only reachable through `jax._src` before 0.11.0, for one) that claiming
support below this would be a guess.
"""

_TOO_OLD = (
    f"quax.experimental.hijax needs jax>={HIJAX_FLOOR} for "
    "`jax.experimental.hijax` (found jax=={version}). Quax itself supports a "
    "much older JAX; only this module, which interoperates with an "
    "experimental JAX API, needs a recent one."
)

try:
    from jax.experimental import hijax as _hijax
except ImportError as err:  # pragma: no cover -- needs an old JAX to reach
    raise ImportError(_TOO_OLD.format(version=JAX_VERSION)) from err


def _resolve(*names: str) -> Any:
    """The first of `names` this JAX exports from hijax, else `None`.

    Several names are tried per object so that a rename does not break us: the
    first is the current one, later ones are historical aliases. Each is looked
    for in `jax.experimental.hijax` and then in `jax._src.hijax`, because the
    public re-exports have lagged the implementation.
    """
    from jax._src import hijax as _hijax_src

    for module in (_hijax, _hijax_src):
        for name in names:
            obj = getattr(module, name, None)
            if obj is not None:
                return obj
    return None


HiPrim: Any = _resolve("HiPrim", "VJPHiPrimitive")
HiPspec: Any = _resolve("HiPspec")
HiType: Any = _resolve("HiType")
MappingSpec: Any = _resolve("MappingSpec")
ShapedArray: Any = _resolve("ShapedArray")
instantiate_zeros: Any = _resolve("instantiate_zeros")
register_hitype: Any = _resolve("register_hitype")

_MISSING = [
    name
    for name in (
        "HiPrim",
        "HiPspec",
        "HiType",
        "MappingSpec",
        "ShapedArray",
        "instantiate_zeros",
        "register_hitype",
    )
    if globals()[name] is None
]
if _MISSING:  # pragma: no cover -- needs an old JAX to reach
    raise ImportError(
        f"{_TOO_OLD.format(version=JAX_VERSION)} Missing: {', '.join(_MISSING)}."
    )


# ---------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------


class HiValue(ArrayValue):
    """A `quax.ArrayValue` whose single pytree leaf is a hijax value.

    Subclass this, then wire up primitives with
    `quax.register(primitive, unwrap=Subclass)`. The subclass
    normally adds a friendlier `__init__` and some read-only properties, and
    nothing else:

    ```python
    class Unitful(HiValue):
        def __init__(self, array, units=()):
            self.leaf = array if isinstance(array, UnitfulArray) else wrap(array, units)

        @property
        def units(self):
            return jax.typeof(self.leaf).units
    ```

    Two constraints this class exists to enforce, both of which are easy to get
    wrong by hand:

    - `aval()` reports a plain `ShapedArray` built *from* the leaf's hijax type,
      never the hijax type itself. `jax.Array`'s `isinstance` check reads a
      tracer's aval and every `jnp` function gates on it, so a `HiType` aval
      would make `jnp` reject your tracers -- defeating the point of using Quax.
    - The leaf must not be re-wrapped. A hijax tracer forwards `.shape` and
      `.dtype` from its type, so it passes `equinox.is_array_like`; an
      `__init__` that tests for array-likeness will wrap a traced value twice.
      Test for your hi value class instead.
    """

    leaf: Any
    """The hijax value, or -- under a trace -- a tracer of its hi type."""

    @classmethod
    def unwrap_operands(cls, args: tuple[Any, ...], /) -> list[Any]:
        """The operands an unwrapped rule receives: each `cls`'s leaf.

        Plain arrays pass through unchanged. Override to lift them into the
        hijax type instead (dwax promotes a float array to a double-word leaf
        and broadcasts every operand to one shape).
        [`quax.lift`][] then uses it too, for a loop carry that starts plain.
        """
        return [a.leaf if isinstance(a, cls) else a for a in args]

    @classmethod
    def wrap_result(cls, args: tuple[Any, ...], out: Any, /) -> Any:
        """Wrap an unwrapped rule's result back up, if it is a hi value.

        A comparison legitimately returns plain booleans, so anything that is
        not a hi value is returned as-is. Otherwise the first `cls` operand is
        reused as a template, keeping its other fields.
        """
        if hi_aval(out) is None:
            return out
        return _rewrap(cls, args, out)

    def __init__(self, leaf: Any, /) -> None:
        """**Arguments:**

        - `leaf`: the hijax value to wrap.
        """
        self.leaf = leaf

    def aval(self) -> jax_core.ShapedArray:
        """The shape and dtype of the leaf's hijax type, as a `ShapedArray`."""
        ty = jax.typeof(self.leaf)
        return jax_core.ShapedArray(ty.shape, ty.dtype)

    def materialise(self) -> Any:
        """Refuse: materialising would discard whatever the hi type carries.

        A primitive with no registered rule is therefore an error rather than a
        silent downgrade to a plain array. Override if your type would rather
        fall back than fail.
        """
        raise ValueError(_refusal_message(self))

    @staticmethod
    def default(
        primitive: jexc.Primitive,
        values: Sequence[ValueLike],
        params: dict[str, Any],
    ) -> "ValueLike | Sequence[ValueLike]":
        """The fallback for a primitive with no rule: refuse, naming it.

        Behaves as `quax.Value.default` -- materialise every operand and bind --
        except that a `HiValue` whose `materialise` is not overridden is refused
        here, so the error can say which primitive had no rule. A type that
        overrides `materialise` falls back as usual.
        """
        for v in values:
            if isinstance(v, HiValue) and type(v).materialise is HiValue.materialise:
                raise ValueError(_refusal_message(v, primitive))
        return Value.default(primitive, values, params)


@lift.register
def lift_hivalue(x: Any, like: HiValue, /) -> Any:  # `x` may be a bare hijax value
    """Lift a plain array as an operand would be: see `quax.lift`.

    Lifts `x` next to `like` with `unwrap_operands`. If that leaves `x` plain, as it
    does unless overridden, there is no conversion.
    """
    cls = type(like)
    leaf = cls.unwrap_operands((x, like))[0]
    if hi_aval(leaf) is None:
        return NotImplemented
    return cls.wrap_result((like,), leaf)


def _refusal_message(v: "HiValue", primitive: jexc.Primitive | None = None, /) -> str:
    where, rule = ("", "the primitive")
    if primitive is not None:
        where, rule = f" in `{primitive.name}`", f"`{primitive.name}`"
    return (
        f"Refusing to materialise {type(v).__name__}{where}, which would discard "
        f"what its hijax type carries. Register a rule for {rule}, or override "
        "`materialise`."
    )


# ---------------------------------------------------------------------------
# Rewrapping results
# ---------------------------------------------------------------------------


def _rewrap(cls: type[HiValue], args: tuple[Any, ...], leaf: Any, /) -> HiValue:
    """Wrap `leaf` in `cls`, keeping the other fields of the operand it came from.

    Calling `cls(leaf)` would run the subclass's own `__init__`, which is free to
    take other arguments, and would reset any other field to its default.
    Replacing the leaf in the first `cls` operand avoids both.
    """
    template = next(a for a in args if isinstance(a, cls))
    return eqx.tree_at(lambda v: v.leaf, template, leaf)


# ---------------------------------------------------------------------------
# Rules every hi value gets
# ---------------------------------------------------------------------------


@register(add_jaxvals_p)
def add_any_hivalue_hivalue(x: HiValue, y: HiValue, /) -> Any:
    """Accumulate two cotangents, with the hi type's own `vspace_add`.

    `jax.grad` *inside* `quaxify` sums the cotangents of a value used more than
    once with `add_any`, which reaches Quax because the cotangents are
    `HiValue`s. The hi type already says how to add two of its values, since
    hijax's own autodiff needs the same thing.
    """
    ty = jax.typeof(x.leaf)
    if (
        type(x) is not type(y)
        or type(ty) is not type(jax.typeof(y.leaf))
        or type(ty).vspace_add is HiType.vspace_add
    ):
        # Only a type whose tangents are themselves hi must define it, and only
        # for two of its own values; otherwise do what Quax does for a
        # primitive with no rule.
        return _default_process(add_jaxvals_p, (x, y), {})
    return _rewrap(type(x), (x, y), ty.vspace_add(x.leaf, y.leaf))


@register(add_jaxvals_p)
def add_any_hivalue_array(x: HiValue, y: ArrayLike, /) -> Any:
    """Accumulate a `HiValue` cotangent and a plain one.

    A value used both with another `HiValue` and with a plain array gets one
    cotangent of each kind. There is no hi type to add them in, so this is an
    ordinary addition, through whatever rule the type has for `lax.add`.
    """
    return quaxify(jax.lax.add)(x, y)  # pyright: ignore[reportArgumentType]


@register(add_jaxvals_p)
def add_any_array_hivalue(x: ArrayLike, y: HiValue, /) -> Any:
    """`add_any_hivalue_array` with the operands the other way round."""
    return quaxify(jax.lax.add)(x, y)  # pyright: ignore[reportArgumentType]


# Two plain cotangents are summed as JAX would; only a `HiValue` needs a rule.
_bind_dense_directly(
    add_jaxvals_p, add_any_hivalue_hivalue, add_any_hivalue_array, add_any_array_hivalue
)


# ---------------------------------------------------------------------------
# Value-preserving primitives on a hijax value
# ---------------------------------------------------------------------------


class _NoResiduals(HiPrim):  # pyright: ignore[reportGeneralTypeIssues, reportUntypedBaseClass]
    """A hi primitive whose derivative does not depend on its operands' values.

    So reverse mode and `linearize` keep no residuals.
    """

    def vjp_fwd(self, nzs_in: Any, *primals: Any) -> Any:
        return self(*primals), None

    def lin(self, nzs_in: Any, *primals: Any) -> Any:
        return self(*primals), ()

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        self.vjp_bwd(None, out_ct, *maybe_accums)


class _LoweredBind(_NoResiduals):
    """Bind a value-preserving primitive through a hijax type's own lowering.

    `stop_gradient`, `optimization_barrier`, `name` (`checkpoint_name`) and
    `copy` each return their operands unchanged. JAX binds them on a hijax value
    eagerly, but has no rule to lower one under `jit` for some of them
    (`stop_gradient` and `name` up to at least JAX 0.12.1, and the other two
    before 0.12.1). As a hi primitive, this one is lowered by `expand`, which
    takes each operand apart with `HiType.lower_val`, binds the primitive on
    the plain arrays and builds the operands back with `HiType.raise_val`.

    Its derivative is the identity, except for `stop_gradient`'s, which is zero.
    """

    def __init__(
        self, primitive: jexc.Primitive, avals: Sequence[Any], params: Any
    ) -> None:
        self.in_avals = tuple(avals)
        self.out_aval = tuple(avals)
        self.params = {
            "primitive": primitive,
            "primitive_params": tuple(sorted(dict(params).items())),
        }
        super().__init__()

    def _again(self, args: Sequence[Any]) -> Any:
        """This primitive on `args`, whose types may differ (tangents, batches)."""
        return _LoweredBind(
            self.primitive,  # pyright: ignore[reportAttributeAccessIssue]
            [jax.typeof(a) for a in args],
            self.primitive_params,  # pyright: ignore[reportAttributeAccessIssue]
        )(*args)

    @property
    def _stops_gradient(self) -> bool:
        return self.primitive is jax.lax.stop_gradient_p  # pyright: ignore[reportAttributeAccessIssue]

    def expand(self, *args: Any) -> tuple[Any, ...]:
        prim = self.primitive  # pyright: ignore[reportAttributeAccessIssue]
        params = dict(self.primitive_params)  # pyright: ignore[reportAttributeAccessIssue]
        lo = [ty.lower_val(x) for ty, x in zip(self.in_avals, args, strict=True)]
        flat = [x for xs in lo for x in xs]
        if prim.multiple_results:
            out = iter(prim.bind(*flat, **params))
        else:
            out = iter([prim.bind(x, **params) for x in flat])
        return tuple(
            ty.raise_val(*[next(out) for _ in xs])
            for ty, xs in zip(self.in_avals, lo, strict=True)
        )

    def _zero_tangents(self) -> tuple[Any, ...]:
        return tuple(_zero_of(ty.to_tangent_aval()) for ty in self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        if self._stops_gradient:
            return self(*primals), self._zero_tangents()
        return self(*primals), self._again([instantiate_zeros(t) for t in tangents])

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        if self._stops_gradient:
            return (None,) * len(self.in_avals)  # no cotangent reaches the input
        return tuple(instantiate_zeros(x) for x in g)

    def linearized(self, residuals: Any, *tangents: Any) -> Any:
        if self._stops_gradient:
            return self._zero_tangents()
        return self._again([instantiate_zeros(t) for t in tangents])

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        return self._again(args), dims


class _Lower(_NoResiduals):
    """A hijax value's plain arrays, from `HiType.lower_val`, as a hi primitive.

    A callback (`jax.debug.print`, `pure_callback`, ...) hands its operands to
    the host, which JAX cannot do for a hijax value; Quax passes the plain
    arrays and builds the value again on the host with `HiType.raise_val`.
    `lower_val` can only run where JAX lowers hi primitives, hence this one.
    The arrays only feed a callback, so no derivative flows through them.
    """

    def __init__(self, aval: Any) -> None:
        self.in_avals = (aval,)
        self.out_aval = tuple(aval.lo_ty())
        self.params = {}
        super().__init__()

    def expand(self, x: Any) -> tuple[Any, ...]:
        return tuple(self.in_avals[0].lower_val(x))

    def _zeros(self) -> tuple[Any, ...]:
        return tuple(_zero_of(lo.to_tangent_aval()) for lo in self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        del tangents
        return self(*primals), self._zeros()

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        return (None,)

    def linearized(self, residuals: Any, *tangents: Any) -> Any:
        return self._zeros()

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        # Assumes, as for every type in `quax.examples.hijax`, that each plain
        # array is batched along the axis the hijax value is; a type's own
        # `MappingSpec` is taken to mean its leading axis.
        (x,), (dim,) = args, dims
        dim = dim if isinstance(dim, int) else 0
        out = _Lower(jax.typeof(x))(x)
        return out, (dim,) * len(out)


class _OnHost:
    """A hijax value as its plain arrays, rebuilt by `raise_val` when unflattened.

    As a pytree node it flattens to the arrays `_Lower` gives, so a callback's
    operands can be passed to JAX; unflattening it on the host returns the
    hijax value itself, not an `_OnHost`.
    """

    def __init__(self, aval: Any, lo: Sequence[Any]) -> None:
        self.aval = aval
        self.lo = tuple(lo)


jax.tree_util.register_pytree_node(
    _OnHost, lambda n: (n.lo, n.aval), lambda aval, lo: aval.raise_val(*lo)
)


def _for_host(x: Any, /) -> Any:
    """`x`, a hijax array, as an `_OnHost` of its plain arrays."""
    aval = jax.typeof(x)
    return _OnHost(aval, _Lower(aval)(x))


def _zero_of(aval: Any, /) -> Any:
    """A zero of `aval`: the hijax type's own, or a plain array's."""
    if is_hi_type(aval):
        return aval.vspace_zero()
    return jax.numpy.zeros(aval.shape, aval.dtype)


def _bind_lowered(
    primitive: jexc.Primitive, args: Sequence[Any], params: dict[str, Any], /
) -> list[Any]:
    """Bind a value-preserving `primitive` on `args`, some of which are hijax."""
    prim = _LoweredBind(primitive, [jax.typeof(a) for a in args], params)
    return list(prim(*args))


# ---------------------------------------------------------------------------
# `custom_vmap` on a hijax value
# ---------------------------------------------------------------------------


class _CustomVmapCall(HiPrim):  # pyright: ignore[reportGeneralTypeIssues, reportUntypedBaseClass]
    """A `custom_vmap` function on arrays some of which are hijax.

    JAX's own batching rule for `custom_vmap` moves each operand's batch axis,
    an integer, to the front, which a hijax value (batched along a
    `MappingSpec`) does not have. As a hi primitive this one is batched by its
    own rule: plain arrays are moved as JAX moves them, a hijax value is passed
    as it is (taken, as for every type in `quax.examples.hijax`, to be batched
    along its leading axis), and `rule` runs on them. A batched hijax output is
    given the `MappingSpec` of a hijax operand of the same type.

    `body` runs the trace of the flat function `quax`'s `custom_vmap` handler
    builds, and `rule` is that handler's flat rule:
    `rule(axis_size, in_batched, *args)` returns the outputs and a flag for each
    saying whether it is batched.

    Derivatives are `body`'s own, so `jax.vmap` of a derivative batches `body`,
    not `rule`. `jax.vmap` of `jax.vmap` needs the inner batch to be along the
    leading axis.
    """

    def __init__(
        self, body: Any, rule: Any, in_avals: Sequence[Any], out_avals: Sequence[Any]
    ) -> None:
        self.in_avals = tuple(in_avals)
        self.out_aval = tuple(out_avals)
        self.params = {"body": body, "rule": rule}
        super().__init__()

    def _body(self, *args: Any) -> tuple[Any, ...]:
        return tuple(self.body(*args))  # pyright: ignore[reportAttributeAccessIssue]

    def expand(self, *args: Any) -> tuple[Any, ...]:
        return self._body(*args)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        tangents = tuple(instantiate_zeros(t) for t in tangents)
        return jax.jvp(self._body, tuple(primals), tangents)

    def lin(self, nzs_in: Any, *primals: Any) -> Any:
        return self(*primals), primals

    def linearized(self, residuals: Any, *tangents: Any) -> Any:
        tangents = tuple(instantiate_zeros(t) for t in tangents)
        return jax.jvp(self._body, tuple(residuals), tangents)[1]

    def vjp_fwd(self, nzs_in: Any, *primals: Any) -> Any:
        return jax.vjp(self._body, *primals)

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        return res(tuple(instantiate_zeros(x) for x in g))

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        specs: dict[type, Any] = {}
        moved = []
        for x, d in zip(args, dims, strict=True):
            if d is None or isinstance(d, int):
                moved.append(x if d in (None, 0) else jax.numpy.moveaxis(x, d, 0))
            else:
                specs.setdefault(type(jax.typeof(x)), d)
                moved.append(x)
        in_batched = [d is not None for d in dims]
        out, out_batched = self.rule(axis_data.size, in_batched, *moved)  # pyright: ignore[reportAttributeAccessIssue]
        out_dims = []
        for y, b in zip(out, out_batched, strict=True):
            if not b:
                out_dims.append(None)
            elif is_hi_type(jax.typeof(y)):
                spec = specs.get(type(jax.typeof(y)))
                if spec is None:
                    msg = (
                        f"`jax.vmap` of a `custom_vmap` function returned a batched "
                        f"{jax.typeof(y)}, but no operand of that hijax type was "
                        "batched, so Quax does not know its `MappingSpec`."
                    )
                    raise NotImplementedError(msg)
                out_dims.append(spec)
            else:
                out_dims.append(0)
        return tuple(out), tuple(out_dims)


def _custom_vmap_call(body: Any, rule: Any, args: Sequence[Any], /) -> list[Any]:
    """Call the `custom_vmap` function `body` (batched by `rule`) on `args`.

    `body` is traced once, for its output types, and the primitive runs that
    trace rather than `body` again.
    """
    traced = jax.make_jaxpr(body)(*args)
    fn = jax_core.jaxpr_as_fun(traced)
    prim = _CustomVmapCall(fn, rule, [jax.typeof(a) for a in args], traced.out_avals)
    return list(prim(*args))
