"""The hijax layer: a `UnitfulArray` value, its type, and its primitives.

Nothing here mentions Quax. This is an ordinary [hijax](https://docs.jax.dev/en/latest/301/hijax-types.html)
type: a value class that is *not* a pytree, a `HiType` describing it, and one
primitive per operation. [`_core.py`][] then wraps it in a `quax.ArrayValue` so
that unmodified `jnp` code can drive these primitives.

The reason to build units this way rather than as a plain `quax.ArrayValue`
(which [`quax.examples.unitful`][] already does) is `UnitfulArrayTy.to_ct_aval`: a
hijax type chooses its own cotangent type, so differentiating with respect to a
length can yield a per-length gradient. Quax alone cannot express that, because
a cotangent must reuse the primal's pytree structure -- static metadata
included.
"""

__all__ = (
    "UnitfulArray",
    "UnitfulArrayPspec",
    "UnitfulArraySpec",
    "UnitfulArrayTy",
    "Units",
    "add",
    "broadcast_in_dim",
    "int_pow",
    "mul",
    "sum",
    "unwrap",
    "wrap",
)

import builtins
import functools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import jax
import jax._src.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import ad
from jax.sharding import PartitionSpec
from jaxtyping import ArrayLike

from quax.experimental.hijax import (
    HiPrim,
    HiPspec,
    HiType,
    instantiate_zeros,
    MappingSpec,
    register_hitype,
    ShapedArray,
)

from ..._compat import JAX_GE_0_12_0
from ..._trace import _QuaxTracer
from ..unitful import Dimension


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

Units: TypeAlias = tuple[tuple[Dimension, int], ...]
"""Physical units, as `(dimension, exponent)` pairs sorted by dimension name.

A `HiType` must be hashable, so units are a sorted tuple rather than the `dict`
that [`quax.examples.unitful.Unitful`][] uses. `to_units` accepts either form.
"""

UnitsLike: TypeAlias = "Dimension | dict[Dimension, int] | Units"


def to_units(units: UnitsLike, /) -> Units:
    """Canonicalise a units specification into a `Units` tuple.

    Accepts a bare `Dimension` (exponent 1), a `{Dimension: exponent}` dict, or
    an already-canonical tuple. Zero exponents are dropped, so `m / m` is
    dimensionless rather than `m^0`.
    """
    if isinstance(units, Dimension):
        items: Any = ((units, 1),)
    elif isinstance(units, dict):
        items = units.items()
    else:
        items = units
    return tuple(sorted(((d, n) for d, n in items if n != 0), key=lambda p: p[0].name))


def mul_units(a: Units, b: Units, /) -> Units:
    """Multiply two units: add their exponents."""
    merged: dict[Dimension, int] = dict(a)
    for dim, exponent in b:
        merged[dim] = merged.get(dim, 0) + exponent
    return to_units(merged)


def pow_units(a: Units, n: int, /) -> Units:
    """Raise units to an integer power: multiply their exponents."""
    return to_units({d: e * n for d, e in a})


def inv_units(a: Units, /) -> Units:
    """Invert units: negate their exponents."""
    return pow_units(a, -1)


def str_units(a: Units, /) -> str:
    """Format units for a type's short string, e.g. `m s^-2`. Empty is `1`."""
    return " ".join(f"{d}^{e}" if e != 1 else f"{d}" for d, e in a) or "1"


# ---------------------------------------------------------------------------
# The value and its type
# ---------------------------------------------------------------------------


class _UnitfulArrayMeta(type):
    """Make `isinstance(x, UnitfulArray)` true for a tracer of a `UnitfulArray` too.

    Under a trace a unitful array is a `Tracer` of type `u[...]{...}`, not a
    `UnitfulArray` instance, so a plain `isinstance` check would answer "no" in
    exactly the code that has to work under tracing. Hijax's own `Box` and `Log`
    types use this same metaclass trick.
    """

    def __instancecheck__(cls, instance: Any) -> bool:
        return super().__instancecheck__(instance) or (
            isinstance(instance, jax_core.Tracer)
            and isinstance(jax.typeof(instance), UnitfulArrayTy)
        )


@dataclass(frozen=True)
class UnitfulArray(metaclass=_UnitfulArrayMeta):
    """An array with units, as hijax sees it.

    Deliberately *not* a pytree: JAX flattens a pytree into its leaves before it
    consults the hijax type registry, so a value that is a pytree can never
    carry a hijax type. It follows that this class is opaque to `jax.tree`
    utilities, to `equinox.filter_*`, and to anything else that walks pytrees --
    which is exactly why [`Unitful`][quax.examples.hijax.Unitful] exists to hold
    one.

    Construct these with [`wrap`][quax.examples.hijax.wrap] rather than by
    calling this class: under a trace, applying the primitive is what keeps the
    value in the jaxpr, whereas calling the constructor smuggles a tracer into a
    container JAX believes is a constant.
    """

    array: ArrayLike
    """The underlying array.

    `ArrayLike` rather than `Array`: while lowering, JAX hands `expand` the
    constants it folded out of the jaxpr, which are NumPy rather than JAX
    arrays.
    """

    units: Units

    def __post_init__(self) -> None:
        # The type is never weak (see `_promote`), however this was built.
        object.__setattr__(self, "array", _strong(self.array))

    def __repr__(self) -> str:
        return f"UnitfulArray({self.array}, {str_units(self.units)})"

    # Make `np_array * q` call `q.__rmul__` rather than NumPy looping over
    # `np_array` and multiplying each element by `q`.
    __array_ufunc__ = None

    # Arithmetic, so that `jax.tree.map(lambda z: 0.1 * z, tree)` works on a
    # tree holding one of these. Each applies a primitive below; under a trace
    # the same operators are forwarded through the type (`UnitfulArrayTy._mul`
    # and so on), since a tracer is not an instance of this class.
    # An operand that is not a JAX type gets `NotImplemented`, so that Python
    # tries its own reflected method.
    def __add__(self, other: Any) -> Any:
        return add(self, other) if _is_jax(other) else NotImplemented

    def __radd__(self, other: Any) -> Any:
        return add(other, self) if _is_jax(other) else NotImplemented

    def __sub__(self, other: Any) -> Any:
        return sub(self, other) if _is_jax(other) else NotImplemented

    def __rsub__(self, other: Any) -> Any:
        return sub(other, self) if _is_jax(other) else NotImplemented

    def __mul__(self, other: Any) -> Any:
        return mul(self, other) if _is_jax(other) else NotImplemented

    def __rmul__(self, other: Any) -> Any:
        return mul(other, self) if _is_jax(other) else NotImplemented

    def __neg__(self) -> "UnitfulArray":
        return _negate(self)


@dataclass(frozen=True)
class UnitfulArraySpec(MappingSpec):
    """How a [`UnitfulArray`][quax.examples.hijax.UnitfulArray] is mapped by `vmap`.

    A batch of unitful arrays is one bigger unitful array with the same units,
    so the leading axis is the only mapping there is and this spec carries no
    data.
    Pass it as a `vmap` `in_axes`/`out_axes` entry, or use
    [`MAPPED`][quax.examples.hijax.MAPPED] for the `Unitful` that holds one.
    """


@dataclass(frozen=True)
class UnitfulArrayPspec(HiPspec):
    """How a [`UnitfulArray`][quax.examples.hijax.UnitfulArray] is partitioned.

    The `shard_map` `in_specs`/`out_specs` entry for one: the `PartitionSpec`
    of the wrapped array, since units are the same on every shard.
    """

    spec: Any
    """The `jax.sharding.PartitionSpec` of the wrapped array."""

    def to_lo(self) -> tuple[Any, ...]:
        return (self.spec,)

    def from_lo(self, lo_specs: Sequence[Any]) -> "UnitfulArrayPspec":
        (spec,) = lo_specs
        return UnitfulArrayPspec(spec)

    # As for the wrapped array: a cotangent swaps reduced and unreduced axes.
    def to_tangent_spec(self) -> "UnitfulArrayPspec":
        return UnitfulArrayPspec(self.spec.to_tangent_spec())

    def to_ct_spec(self) -> "UnitfulArrayPspec":
        return UnitfulArrayPspec(self.spec.to_ct_spec())


@dataclass(frozen=True)
class UnitfulArrayTy(HiType):
    """The hijax type of a [`UnitfulArray`][quax.examples.hijax.UnitfulArray].

    Prints in jaxprs as e.g. `u[3]{m s^-1}`. Equality includes the units, so
    JAX's own type checking rejects a rule that returns the wrong units.
    """

    shape: tuple[int, ...]
    dtype: Any
    units: Units
    lo: Any = field(default=None, compare=False, repr=False)
    """The `ShapedArray` of the wrapped array, when it carries more than its
    shape and dtype: a sharding, or inside `shard_map` the mesh axes it varies
    over. `None` means a plain `ShapedArray(shape, dtype)`, made when the type
    is."""

    # Part of the type's identity, as a plain array's sharding and varying
    # axes are of its own: JAX caches traces by type, and a trace made for a
    # replicated value must not be reused for one that varies. `lo=None` and
    # the plain `ShapedArray` it stands for are the same type.
    # The array types match as JAX matches two plain array types (`cond`
    # branches, a `scan` carry): a mesh with no explicit axes, or none at all,
    # does not count. The hash leaves the sharding out, so it agrees.
    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, UnitfulArrayTy)
            and (self.shape, self.dtype, self.units)
            == (other.shape, other.dtype, other.units)
            and jax_core.typematch(self._lo, other._lo)
        )

    def __hash__(self) -> int:
        return hash((self.shape, self.dtype, self.units, _lo_varying(self._lo)))

    # -- attributes JAX reads off an aval
    # `lax.scan` reads `.mat` (0.10.2, 0.11.0) or `.vma` (0.9.x) off a carry's
    # type when it checks the carry under `jit` or `grad`; 0.11.1 stopped
    # needing them. The wrapped array's type is the right answer for both:
    # units do not interact with either.
    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def mat(self) -> Any:
        return self._lo.mat

    @property
    def vma(self) -> Any:
        return self._lo.vma

    # -- lowering: the arrays this type is made of, and how values convert
    def lo_ty(self) -> list[Any]:  # list[ShapedArray]
        return [self._lo]

    def __post_init__(self) -> None:
        # `jnp.float32 == np.dtype("float32")`, but their hashes differ.
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        # Built once: a `ShapedArray` takes the mesh current when it is made,
        # and the type's hash must not change with the mesh later.
        if self.lo is None:
            object.__setattr__(self, "lo", ShapedArray(self.shape, self.dtype))

    @property
    def _lo(self) -> Any:
        return self.lo

    def lower_val(self, value: UnitfulArray) -> list[ArrayLike]:
        return [value.array]

    def raise_val(self, array: ArrayLike) -> UnitfulArray:
        return UnitfulArray(array, self.units)  # pyright: ignore[reportArgumentType]

    # -- autodiff.
    # A perturbation of a length is a length, so the tangent type is this type.
    # A cotangent is not: d(dimensionless)/d(x) is measured per unit of `x`, so
    # the cotangent type carries the *inverse* units. This asymmetry is the
    # whole reason for building units on hijax; see the module docstring.
    def to_tangent_aval(self) -> "UnitfulArrayTy":
        return self

    def to_ct_aval(self) -> "UnitfulArrayTy":
        # The array type's own cotangent type: JAX swaps a reduced and an
        # unreduced axis there. The dtype stays this type's (see `_lower`).
        lo = self._lo.to_ct_aval().update(dtype=self.dtype)
        return UnitfulArrayTy(self.shape, self.dtype, inv_units(self.units), lo)

    # Required because the tangent type is itself a hi type: autodiff needs to
    # instantiate and accumulate values of it.
    def vspace_zero(self) -> UnitfulArray:
        # Of this very type: the array's sharding, and inside `shard_map` the
        # axes it varies over. Through `wrap`, so that under a trace the zero
        # is a value in the jaxpr rather than a constant holding a tracer.
        # Outside `jax.set_mesh` an abstract sharding cannot be placed on
        # devices (an eager `scan` makes a zero here), so it is left out.
        in_mesh = not jax.sharding.get_abstract_mesh().empty
        sharding = _explicit_sharding(self) if in_mesh else None
        zeros = jnp.zeros(self.shape, self.dtype, out_sharding=sharding)
        return pcast_varying(wrap(zeros, self.units), _lo_varying(self._lo))

    def vspace_add(self, x: UnitfulArray, y: UnitfulArray) -> UnitfulArray:
        return add(x, y)

    # -- vmap, and through it scan
    # Through the array type's own rules, which keep its sharding and the
    # `shard_map` axes it varies over.
    def dec_rank(self, size: int | None, spec: Any) -> "UnitfulArrayTy":
        return self._with_lo(self._lo.dec_rank(size, 0))

    def inc_rank(self, size: int | None, spec: Any) -> "UnitfulArrayTy":
        return self._with_lo(self._lo.inc_rank(size, 0))

    def leading_axis_spec(self) -> UnitfulArraySpec:
        return UnitfulArraySpec()

    # -- sharding: `shard_map`, and `jax.sharding.reshard`.
    # Units do not interact with sharding, so each of these does to the wrapped
    # array's type what JAX would do to a plain array's.
    @property
    def sharding(self) -> Any:
        return self._lo.sharding

    def _with_lo(self, lo: Any) -> "UnitfulArrayTy":
        return UnitfulArrayTy(lo.shape, lo.dtype, self.units, lo)

    def shard(
        self,
        mesh: Any,
        manual_axes: Any,
        check_vma: bool,
        spec: "UnitfulArrayPspec | PartitionSpec",
    ) -> "UnitfulArrayTy":
        spec = _check_pspec(spec, self, mesh)
        return self._with_lo(self._lo.shard(mesh, manual_axes, check_vma, spec.spec))

    def unshard(
        self, mesh: Any, check_vma: bool, spec: "UnitfulArrayPspec | PartitionSpec"
    ) -> "UnitfulArrayTy":
        spec = _check_pspec(spec, self, mesh)
        if check_vma:
            # JAX checks the replication `out_specs` promise for a plain
            # `PartitionSpec` only, so a hijax output's has to be checked here.
            # Axes an enclosing `shard_map` made manual may vary freely, as
            # JAX's own check allows.
            # Unreduced and reduced axes count as JAX's check counts them.
            pspec = spec.spec
            named = {n for e in pspec if e is not None for n in _names(e)}
            named |= set(getattr(pspec, "unreduced", ())) | set(
                getattr(pspec, "reduced", ())
            )
            named |= set(getattr(mesh, "manual_axes", ()))
            if extra := set(self._lo.mat.vur) - named:
                axes = ", ".join(sorted(map(str, extra)))
                msg = (
                    f"shard_map out_specs {spec} require replication over "
                    f"{axes}, but this {self.str_short()} output varies (or is "
                    "unreduced) over it."
                )
                raise ValueError(msg)
        return self._with_lo(self._lo.unshard(mesh, check_vma, spec.spec))

    def nospec(
        self, mesh: Any, check_vma: bool, all_names: tuple[Any, ...]
    ) -> "UnitfulArrayPspec":
        return UnitfulArrayPspec(self._lo.nospec(mesh, check_vma, all_names))

    def reshard(self, sharding: Any) -> "UnitfulArrayTy":
        return self._with_lo(self._lo.reshard(sharding))

    # -- arithmetic on a tracer of this type; see `UnitfulArray.__add__`.
    # JAX forwards a tracer's operators to these, passing the tracer first.
    def _add(self, x: Any, y: Any) -> Any:
        return add(x, y) if _is_jax(y) else NotImplemented

    def _radd(self, x: Any, y: Any) -> Any:
        return add(y, x) if _is_jax(y) else NotImplemented

    def _sub(self, x: Any, y: Any) -> Any:
        return sub(x, y) if _is_jax(y) else NotImplemented

    def _rsub(self, x: Any, y: Any) -> Any:
        return sub(y, x) if _is_jax(y) else NotImplemented

    def _mul(self, x: Any, y: Any) -> Any:
        return mul(x, y) if _is_jax(y) else NotImplemented

    def _rmul(self, x: Any, y: Any) -> Any:
        return mul(y, x) if _is_jax(y) else NotImplemented

    def _neg(self, x: Any) -> Any:
        return _negate(x)

    # -- printing
    def str_short(self, short_dtypes: bool = False, **kwargs: Any) -> str:
        dims = ",".join(map(str, self.shape))
        out = f"u[{dims}]{{{str_units(self.units)}}}"
        # Part of the type too, so show it when it is not the default: two
        # types that print the same must not differ in an error message.
        if _explicit_sharding(self) is not None or _lo_varying(self._lo):
            out += f"<{self._lo.str_short(short_dtypes)}>"
        return out

    __repr__ = str_short


def _typeof_unitful_array(q: UnitfulArray, /) -> UnitfulArrayTy:
    lo = jax.typeof(q.array).update(weak_type=False)
    # An array made outside any mesh has an empty mesh in its type. Inside
    # `jax.set_mesh` give it the current one, as a new array there would get:
    # the type's equality includes the array type, and the types JAX builds
    # there (a cotangent, an operand's) carry the current mesh.
    mesh = jax.sharding.get_abstract_mesh()
    if lo.sharding.mesh.empty and not mesh.empty:
        lo = lo.update(sharding=lo.sharding.update(mesh=mesh))
    return UnitfulArrayTy(lo.shape, lo.dtype, q.units, lo)


register_hitype(UnitfulArray, _typeof_unitful_array)


def units_of(aval: Any, /) -> Units:
    """The units of a hijax aval; a plain array type is dimensionless."""
    return aval.units if isinstance(aval, UnitfulArrayTy) else ()


def _lower(aval: Any, value: Any, /) -> Any:
    """The array inside `value`, which is a `UnitfulArray` only if `aval` says so.

    Primitives here accept a mix of `UnitfulArrayTy` and plain array operands, so
    `expand` and the rules need to know which is which. The aval is fixed at
    primitive-construction time, which makes it the reliable place to ask.
    """
    return _strong(value.array) if isinstance(aval, UnitfulArrayTy) else value


def _as_declared(array: Any, aval: "UnitfulArrayTy", /) -> UnitfulArray:
    """`array` as a value of type `aval`, in the dtype that type declares.

    The type is never weak, but `jnp` arithmetic with a Python scalar returns
    a weakly typed array, of another dtype than declared when an integer meets
    a float.
    """
    if jax.typeof(array).dtype != aval.dtype or getattr(
        jax.typeof(array), "weak_type", False
    ):
        array = jax.lax.convert_element_type(array, aval.dtype)
    return UnitfulArray(array, aval.units)  # pyright: ignore[reportArgumentType]


def _strong(array: Any, /) -> Any:
    """`array`, no longer weakly typed, as a unitful array's type promises.

    The type is never weak (see `_promote`), so a weak array inside one, from
    `wrap(jnp.asarray(2.0), m)` say, would otherwise promote to another dtype
    than the type declares.
    """
    aval = jax.typeof(array)
    if getattr(aval, "weak_type", False):
        return jax.lax.convert_element_type(array, aval.dtype)
    return array


def _matching_ct(aval: Any, ct: UnitfulArray, /) -> Any:
    """Reshape and retype a cotangent to what the input type `aval` demands.

    Two corrections, both of which JAX type-checks. An operand that broadcast
    against a larger one gets a cotangent of the larger shape, which must be
    summed back down. And a plain array input has a plain array cotangent, so
    the units come off.
    """
    ct_shape = jax.typeof(ct).shape
    if aval.shape != ct_shape:
        if aval.shape != ():
            msg = (
                f"no transpose rule for an operand of shape {aval.shape} "
                f"broadcast to {ct_shape}. Only a scalar operand is supported."
            )
            raise NotImplementedError(msg)
        ct = sum(ct)
    if isinstance(aval, UnitfulArrayTy):
        return ct
    # A weak scalar took its partner's dtype in the output; its cotangent is
    # in its own dtype again.
    plain = unwrap(ct)
    if jax.typeof(plain).dtype != aval.dtype:
        plain = jax.lax.convert_element_type(plain, aval.dtype)
    return plain


def _result_type(x_aval: Any, y_aval: Any, units: Units, /) -> UnitfulArrayTy:
    """The output type of a binary elementwise primitive.

    A scalar operand broadcasts against an array one, which is what `jnp` emits
    for `0.5 * x`. Anything more general is rejected here rather than failing
    later in a transpose rule that cannot undo it.
    """
    shape = jnp.broadcast_shapes(x_aval.shape, y_aval.shape)
    if () not in (x_aval.shape, y_aval.shape) and x_aval.shape != y_aval.shape:
        msg = (
            f"cannot broadcast {x_aval.shape} against {y_aval.shape}: only a "
            "scalar operand broadcasts. Use `broadcast_in_dim` explicitly."
        )
        raise TypeError(msg)
    dtype = _promote(x_aval, y_aval)
    template = x_aval if x_aval.shape == shape else y_aval
    other = y_aval if template is x_aval else x_aval
    if other.shape == shape and _mesh_of(template).empty:
        # The result's sharding is built on the template's mesh: take the
        # operand that has one, which may partition an axis.
        template, other = other, template
    spec = None
    if other.shape == shape:  # both full size: an axis is partitioned if either is
        spec = tuple(
            a if a is not None else b
            for a, b in zip(_spec_of(template), _spec_of(other), strict=True)
        )
    out = _unitful_ty(template, shape, dtype, units, spec=spec)  # pyright: ignore[reportArgumentType]
    return UnitfulArrayTy(out.shape, out.dtype, units, _join_varying(out._lo, other))


def _join_varying(lo: Any, other: Any, /) -> Any:
    """`lo`, also varying over the mesh axes that `other` varies over.

    Inside `shard_map` the result of a binary operation varies over every
    manual axis either operand varies over -- JAX's own rule for `lax` binary
    operations. Copying one operand's type would make the result look
    replicated when only the other operand is sharded, and JAX would then skip
    its replication check.
    """
    other_lo = other._lo if isinstance(other, UnitfulArrayTy) else other
    mat, other_mat = getattr(lo, "mat", None), getattr(other_lo, "mat", None)
    if mat is None or other_mat is None or other_mat.varying <= mat.varying:
        return lo
    mat = mat.update(varying=mat.varying | other_mat.varying)
    return lo.update(manual_axis_type=mat)


def _promote(x_aval: Any, y_aval: Any, /) -> Any:
    """The dtype `x op y` computes, weak types included.

    `0.1 * q` traces `0.1` as a weakly typed float, and `jnp` lets a weak
    operand adopt its partner's dtype, or the partner's precision in a higher
    kind (float32 times `1j` is complex64 even under x64). `expand` computes
    with `jnp`, so the declared type asks `jnp` too. A unitful operand is never
    weak.
    """
    return _promote_dtypes(
        np.dtype(x_aval.dtype),
        bool(getattr(x_aval, "weak_type", False)),
        np.dtype(y_aval.dtype),
        bool(getattr(y_aval, "weak_type", False)),
        bool(jax.config.jax_enable_x64),  # the answer depends on it
    )


@functools.cache
def _promote_dtypes(
    x_dtype: Any, x_weak: bool, y_dtype: Any, y_weak: bool, x64: bool
) -> Any:
    def operand(dtype: Any, weak: bool) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((), dtype, weak_type=weak)

    out = jax.eval_shape(
        jnp.multiply, operand(x_dtype, x_weak), operand(y_dtype, y_weak)
    )
    return out.dtype


def _unitful_ty(
    template: Any,
    shape: tuple[int, ...],
    dtype: Any,
    units: Units,
    /,
    spec: tuple[Any, ...] | None = None,
) -> UnitfulArrayTy:
    """A primitive's output type, keeping what `template`'s array type carries.

    Inside `shard_map` an array's type records the mesh axes it varies over, and
    JAX reads that back off the lowered type -- to choose how a residual that
    crosses the `shard_map` boundary is partitioned, for one. So an output type
    starts from its operand's array type rather than from a bare shape and
    dtype. A primitive that changes the rank passes the output's partition
    `spec`, one entry per output axis, worked out from the operand's.
    """
    lo = template._lo if isinstance(template, UnitfulArrayTy) else template
    kwargs = {}
    if spec is not None:
        # Keep any unreduced or reduced axes: only the partitions change.
        partitions = lo.sharding.spec.update(partitions=tuple(spec))
        kwargs["sharding"] = lo.sharding.update(spec=partitions)
    lo = lo.update(shape=tuple(shape), dtype=dtype, weak_type=False, **kwargs)
    return UnitfulArrayTy(tuple(shape), dtype, units, lo)


def _explicit_sharding(aval: Any, /) -> Any:
    """`aval`'s array sharding if it partitions any axis, else `None`."""
    lo = aval._lo if isinstance(aval, UnitfulArrayTy) else aval
    return lo.sharding if any(p is not None for p in lo.sharding.spec) else None


def _mesh_of(aval: Any, /) -> Any:
    """The mesh of `aval`'s array sharding (empty for an array made outside one)."""
    lo = aval._lo if isinstance(aval, UnitfulArrayTy) else aval
    return lo.sharding.mesh


def _spec_of(aval: Any, /) -> tuple[Any, ...]:
    """The partition of each axis of `aval`'s array, `None` if unpartitioned."""
    lo = aval._lo if isinstance(aval, UnitfulArrayTy) else aval
    spec = tuple(lo.sharding.spec)
    return spec + (None,) * (len(lo.shape) - len(spec))


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
#
# Every operation on a UnitfulArray is its own primitive: a hijax type gets no
# implementations for free, and `jnp.sin(unitful_array)` is an error rather
# than a silent unit loss. Each declares its input and output types, gives the
# implementation in `expand`, and carries the rules for the transforms it
# supports (`jvp` for forward mode, `vjp_fwd`/`vjp_bwd_retval` for reverse,
# `batch` for `vmap` and hence `scan`).


def _batched(size: int, args: Sequence[Any], dims: Sequence[Any]) -> tuple[Any, Any]:
    """Align a batch rule's arguments to a common leading batch axis.

    Returns the aligned arguments and the output mapping spec. A batch rule is
    invoked even when nothing is batched, in which case there is no batch axis
    to report and the result is `(args, None)`.

    An unbatched operand alongside batched ones is given a leading size-`size`
    axis. For a `UnitfulArray` that needs a primitive -- `q[None]` would read an
    attribute off a value that may be a tracer.
    """
    if all(d is None for d in dims):
        return tuple(args), None
    aligned = []
    for arg, dim in zip(args, dims, strict=True):
        if dim is None:
            aval = jax.typeof(arg)
            shape = (size, *aval.shape)
            bdims = tuple(range(1, len(aval.shape) + 1))
            arg = (
                broadcast_in_dim(arg, shape, bdims)
                if isinstance(aval, UnitfulArrayTy)
                else jnp.broadcast_to(arg, shape)
            )
        elif isinstance(dim, int):
            arg = jnp.moveaxis(arg, dim, 0)
        aligned.append(arg)
    return _align_ranks(size, aligned), UnitfulArraySpec()


def _align_ranks(size: int, args: Sequence[Any]) -> tuple[Any, ...]:
    """Broadcast per-example scalars up to the per-example shape of their peers.

    A scalar operand broadcasts against an array one (see `_result_type`), but
    once batched a per-example scalar is `(size,)` and its peer is `(size, *s)`,
    which no longer counts as a scalar broadcast. Give the scalar the full
    batched shape so the batched primitive sees two operands of one shape.
    """
    avals = [jax.typeof(a) for a in args]
    target = max((a.shape for a in avals), key=len)

    def to_target(arg: Any, aval: Any) -> Any:
        # Only a per-example scalar `(size,)` can be lower-rank (anything else
        # is rejected by `_result_type`), so the batch axis is axis 0.
        bcast = (
            broadcast_in_dim
            if isinstance(aval, UnitfulArrayTy)
            else jax.lax.broadcast_in_dim
        )
        return bcast(arg, target, (0,))

    return tuple(
        to_target(arg, aval) if len(aval.shape) < len(target) else arg
        for arg, aval in zip(args, avals, strict=True)
    )


class _Differentiable(HiPrim):
    """Forward-mode `linearize` and, for linear primitives, `transpose`.

    Every primitive here defines `jvp` and `vjp_bwd_retval`; these two rules reuse
    them, so `jax.linearize` and `jax.checkpoint` (which linearizes and then
    transposes) need nothing per primitive.
    """

    def lin(self, nzs_in: Any, *primals: Any) -> Any:
        # The linear map is the tangent half of `jvp`, evaluated at the primals,
        # which are kept as the residuals.
        return self(*primals), primals

    def linearized(self, residuals: Any, *tangents: Any) -> Any:
        return self.jvp(residuals, tangents)[1]

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        # For a primitive linear in every input, whose backward pass needs no
        # residuals: feed the cotangent to each input's accumulator.
        self.vjp_bwd(None, out_ct, *maybe_accums)


class Wrap(_Differentiable):
    """`array -> UnitfulArray`, attaching static units."""

    def __init__(self, x_aval: Any, units: Units) -> None:
        self.in_avals = (x_aval,)
        self.out_aval = _unitful_ty(x_aval, x_aval.shape, x_aval.dtype, units)
        self.params = {"units": units}
        super().__init__()

    def expand(self, x: ArrayLike) -> UnitfulArray:
        return UnitfulArray(_strong(x), self.units)  # pyright: ignore[reportArgumentType]

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (x,), (t,) = primals, tangents
        return self(x), wrap(instantiate_zeros(t), self.units)

    def vjp_fwd(self, nzs_in: Any, x: Any) -> Any:
        return self(x), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        # `g` has the inverse units; the input is a plain array, so drop them.
        return (unwrap(instantiate_zeros(g)),)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (x,), (d,) = args, dims
        if d is None:
            return self(x), None
        return wrap(jnp.moveaxis(x, d, 0), self.units), UnitfulArraySpec()


class Unwrap(_Differentiable):
    """`UnitfulArray -> array`, discarding the units."""

    def __init__(self, q_aval: UnitfulArrayTy) -> None:
        self.in_avals = (q_aval,)
        self.out_aval = q_aval._lo.update(weak_type=False)
        self.params = {}
        super().__init__()

    def expand(self, q: UnitfulArray) -> ArrayLike:
        return q.array

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (q,), (t,) = primals, tangents
        return self(q), unwrap(instantiate_zeros(t))

    def vjp_fwd(self, nzs_in: Any, q: Any) -> Any:
        return self(q), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        (q_aval,) = self.in_avals
        return (wrap(instantiate_zeros(g), inv_units(q_aval.units)),)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (q,), (d,) = args, dims
        return self(q), (None if d is None else 0)


class Add(_Differentiable):
    """Add two unitful arrays. Their units must match."""

    _verb = "add {x} to {y}"

    def __init__(self, x_aval: Any, y_aval: Any) -> None:
        x_units, y_units = units_of(x_aval), units_of(y_aval)
        if x_units != y_units:
            verb = self._verb.format(
                x=repr(str_units(x_units)), y=repr(str_units(y_units))
            )
            msg = f"cannot {verb}: units differ."
            raise TypeError(msg)
        self.in_avals = (x_aval, y_aval)
        self.out_aval = _result_type(x_aval, y_aval, x_units)
        self.params = {}
        super().__init__()

    def expand(self, x: Any, y: Any) -> UnitfulArray:
        x_aval, y_aval = self.in_avals
        array = _lower(x_aval, x) + _lower(y_aval, y)
        return _as_declared(array, self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (x, y), (tx, ty) = primals, tangents
        tangent = add(instantiate_zeros(tx), instantiate_zeros(ty))
        return self(x, y), tangent

    def vjp_fwd(self, nzs_in: Any, x: Any, y: Any) -> Any:
        return self(x, y), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        g = instantiate_zeros(g)
        return tuple(_matching_ct(aval, g) for aval in self.in_avals)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (x, y), spec = _batched(axis_data.size, args, dims)
        return add(x, y), spec


class Sub(Add):
    """Subtract two unitful arrays. Their units must match.

    A primitive of its own rather than `x + (-y)`: negating first would wrap
    around for an unsigned `y`, or for the most negative value of a signed one,
    before the operands are promoted to the result's dtype.
    """

    _verb = "subtract {y} from {x}"

    def expand(self, x: Any, y: Any) -> UnitfulArray:
        x_aval, y_aval = self.in_avals
        array = _lower(x_aval, x) - _lower(y_aval, y)
        return _as_declared(array, self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (x, y), (tx, ty) = primals, tangents
        tangent = sub(instantiate_zeros(tx), instantiate_zeros(ty))
        return self(x, y), tangent

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        g = instantiate_zeros(g)
        x_aval, y_aval = self.in_avals
        return (_matching_ct(x_aval, g), _matching_ct(y_aval, _negate(g)))

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (x, y), spec = _batched(axis_data.size, args, dims)
        return sub(x, y), spec


class Mul(_Differentiable):
    """Multiply two unitful arrays, or one and a plain array."""

    def __init__(self, x_aval: Any, y_aval: Any) -> None:
        self.in_avals = (x_aval, y_aval)
        units = mul_units(units_of(x_aval), units_of(y_aval))
        self.out_aval = _result_type(x_aval, y_aval, units)
        self.params = {}
        super().__init__()

    def expand(self, x: Any, y: Any) -> UnitfulArray:
        x_aval, y_aval = self.in_avals
        array = _lower(x_aval, x) * _lower(y_aval, y)
        return _as_declared(array, self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (x, y), (tx, ty) = primals, tangents
        x_aval, y_aval = self.in_avals
        tangent = add(
            mul(instantiate_zeros(tx), y),
            mul(x, instantiate_zeros(ty)),
        )
        return self(x, y), tangent

    def vjp_fwd(self, nzs_in: Any, x: Any, y: Any) -> Any:
        return self(x, y), (x, y)

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        x, y = res
        x_aval, y_aval = self.in_avals
        g = instantiate_zeros(g)
        # `g` carries 1/(xy), so `g * y` carries 1/x and `g * x` carries 1/y:
        # exactly the cotangent units each input's type asks for.
        return (_matching_ct(x_aval, mul(g, y)), _matching_ct(y_aval, mul(x, g)))

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        # Linear in exactly one operand; the other arrives as a plain value.
        x, y = maybe_accums
        g = instantiate_zeros(out_ct)
        x_aval, y_aval = self.in_avals
        if isinstance(x, ad.GradAccum) and not isinstance(y, ad.GradAccum):
            x.accum(_matching_ct(x_aval, mul(g, y)))
        elif isinstance(y, ad.GradAccum) and not isinstance(x, ad.GradAccum):
            y.accum(_matching_ct(y_aval, mul(x, g)))
        else:
            msg = "`mul` is only linear in one operand."
            raise NotImplementedError(msg)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (x, y), spec = _batched(axis_data.size, args, dims)
        return mul(x, y), spec


class IntPow(_Differentiable):
    """Raise a unitful array to a static integer power, units included."""

    def __init__(self, q_aval: UnitfulArrayTy, y: int) -> None:
        self.in_avals = (q_aval,)
        self.out_aval = _unitful_ty(
            q_aval, q_aval.shape, q_aval.dtype, pow_units(q_aval.units, y)
        )
        self.params = {"y": y}
        super().__init__()

    def expand(self, q: UnitfulArray) -> UnitfulArray:
        return _as_declared(_strong(q.array) ** self.y, self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (q,), (t,) = primals, tangents
        return self(q), self._derivative(q, instantiate_zeros(t))

    def vjp_fwd(self, nzs_in: Any, q: Any) -> Any:
        return self(q), q

    def vjp_bwd_retval(self, q: Any, g: Any) -> Any:
        return (self._derivative(q, instantiate_zeros(g)),)

    def _derivative(self, q: Any, other: Any) -> Any:
        """`y * q**(y - 1) * other`, which serves both the jvp and the vjp.

        As a tangent this carries `u^y`; as a cotangent, `u^(y-1) * u^-y` is
        `u^-1`. One expression, both units correct, because the chain rule and
        the units algebra are the same multiplication.
        """
        other_aval = jax.typeof(other)
        if self.y == 0:
            # `0 * q**-1` is NaN where `q` is zero, but the derivative of a
            # constant is zero everywhere. Build the zero with the right type.
            # Like `other`, so that it keeps `other`'s sharding and varying axes,
            # but not from its values: `inf * 0` would be NaN.
            units = mul_units(inv_units(units_of(jax.typeof(q))), units_of(other_aval))
            base = unwrap(other) if isinstance(other_aval, UnitfulArrayTy) else other
            zeros = pcast_varying(jnp.zeros_like(base), _varying(base))
            return wrap(zeros, units)
        # A plain scale: a 0-d hijax value would trip JAX's `shard_map`, which
        # cannot hold one as a residual (see docs/reference/hijax-limits.md).
        scale = jnp.asarray(self.y, other_aval.dtype)
        return mul(scale, mul(int_pow(q, self.y - 1), other))

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (q,), spec = _batched(axis_data.size, args, dims)
        return int_pow(q, self.y), spec


class Sum(_Differentiable):
    """Sum a unitful array over `axes`. Units are unchanged."""

    def __init__(self, q_aval: UnitfulArrayTy, axes: tuple[int, ...]) -> None:
        self.in_avals = (q_aval,)
        shape = tuple(d for i, d in enumerate(q_aval.shape) if i not in axes)
        spec = tuple(p for i, p in enumerate(_spec_of(q_aval)) if i not in axes)
        # Summing a bool counts it, as `jnp.sum` does, in the default int type.
        dtype = (
            jax.dtypes.canonicalize_dtype(jnp.int_)
            if q_aval.dtype == bool
            else q_aval.dtype
        )
        self.out_aval = _unitful_ty(q_aval, shape, dtype, q_aval.units, spec=spec)
        self.params = {"axes": axes}
        super().__init__()

    def expand(self, q: UnitfulArray) -> UnitfulArray:
        # `jnp.sum` would widen a small integer type to int32.
        array = _strong(q.array)
        if array.dtype == bool:  # `reduce_sum` refuses bool
            array = jnp.sum(array, axis=self.axes)
        else:
            array = jax.lax.reduce_sum(array, self.axes)
        return _as_declared(array, self.out_aval)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (q,), (t,) = primals, tangents
        return self(q), sum(instantiate_zeros(t), self.axes)

    def vjp_fwd(self, nzs_in: Any, q: Any) -> Any:
        return self(q), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        # Transpose of a sum: broadcast back over the axes that were reduced.
        (q_aval,) = self.in_avals
        kept = tuple(i for i in range(len(q_aval.shape)) if i not in self.axes)
        # Give the cotangent the operand's partitioning, as `lax.reduce_sum`'s
        # own transpose does: summing gathered it, and broadcasting back must
        # scatter it again.
        g = instantiate_zeros(g)
        return (
            broadcast_in_dim(
                g, q_aval.shape, kept, _explicit_sharding(q_aval.to_ct_aval())
            ),
        )

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (q,), spec = _batched(axis_data.size, args, dims)
        if spec is None:
            return self(q), None
        # Axis 0 is now the batch; every axis this reduced has shifted up one.
        return sum(q, tuple(a + 1 for a in self.axes)), spec


class BroadcastInDim(_Differentiable):
    """Broadcast a unitful array to `shape`, as `lax.broadcast_in_dim` does."""

    def __init__(
        self,
        q_aval: UnitfulArrayTy,
        shape: tuple[int, ...],
        broadcast_dimensions: tuple[int, ...],
        sharding: Any = None,
    ) -> None:
        self.in_avals = (q_aval,)
        in_spec = dict(zip(broadcast_dimensions, _spec_of(q_aval), strict=True))
        spec = tuple(in_spec.get(i) for i in range(len(shape)))
        out_aval = _unitful_ty(q_aval, shape, q_aval.dtype, q_aval.units, spec=spec)
        if sharding is not None:  # the result has exactly this sharding
            out_aval = out_aval._with_lo(out_aval._lo.update(sharding=sharding))
        self.out_aval = out_aval
        self.params = {
            "shape": shape,
            "broadcast_dimensions": broadcast_dimensions,
            "sharding": sharding,
        }
        super().__init__()

    def expand(self, q: UnitfulArray) -> UnitfulArray:
        array = jax.lax.broadcast_in_dim(
            q.array, self.shape, self.broadcast_dimensions, out_sharding=self.sharding
        )
        return UnitfulArray(array, q.units)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (q,), (t,) = primals, tangents
        tangent = broadcast_in_dim(
            instantiate_zeros(t), self.shape, self.broadcast_dimensions, self.sharding
        )
        return self(q), tangent

    def vjp_fwd(self, nzs_in: Any, q: Any) -> Any:
        return self(q), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        # Transpose of a broadcast: sum over the axes it introduced, then undo
        # any size-1 axis it stretched.
        (q_aval,) = self.in_avals
        bdims = self.broadcast_dimensions
        summed = tuple(i for i in range(len(self.shape)) if i not in bdims)
        stretched = tuple(
            i for i, d in zip(bdims, q_aval.shape, strict=True) if d != self.shape[i]
        )
        if stretched:
            msg = (
                "no transpose rule for a broadcast that stretches a size-1 axis "
                f"(axes {stretched} of {q_aval.shape} -> {self.shape})."
            )
            raise NotImplementedError(msg)
        return (sum(instantiate_zeros(g), summed),)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (q,), spec = _batched(axis_data.size, args, dims)
        if spec is None:
            return self(q), None
        shape = (axis_data.size, *self.shape)
        bdims = (0, *(d + 1 for d in self.broadcast_dimensions))
        sharding = self.sharding
        if sharding is not None:  # the new batch axis is not partitioned
            pspec = sharding.spec.update(partitions=(None, *sharding.spec))
            sharding = sharding.update(spec=pspec)
        return broadcast_in_dim(q, shape, bdims, sharding), spec


# ---------------------------------------------------------------------------
# Applying the primitives
# ---------------------------------------------------------------------------
#
# Each primitive's types are fixed when it is constructed, so the idiom is to
# build one from the argument types and immediately apply it.


def wrap(x: ArrayLike, units: UnitsLike = (), /) -> UnitfulArray:
    """Attach `units` to an array, giving a
    [`UnitfulArray`][quax.examples.hijax.UnitfulArray].

    ```python
    from quax.examples.hijax import wrap
    from quax.examples.unitful import meters
    import jax.numpy as jnp

    wrap(jnp.asarray(2.0), meters)  # UnitfulArray(2.0, m)
    ```
    """
    # A Python scalar reaches here as a typed literal, which has no `.shape`.
    x = jnp.asarray(x)
    if (
        not JAX_GE_0_12_0
        and x.ndim == 0
        and jax.sharding.get_abstract_mesh().manual_axes
    ):
        # Before JAX 0.12, `shard_map` lowering cannot read a scalar constant
        # (a jaxpr literal) fed to a hi primitive (a JAX bug); make it a value.
        x = jax.lax.optimization_barrier(x)
    return Wrap(jax.typeof(x), to_units(units))(x)


def unwrap(q: UnitfulArray, /) -> ArrayLike:
    """Drop the units from a [`UnitfulArray`][quax.examples.hijax.UnitfulArray]."""
    return Unwrap(jax.typeof(q))(q)


def add(x: Any, y: Any, /) -> UnitfulArray:
    """Add two unitful arrays of the same units and shape."""
    x, y = _match_varying(x, y)
    return Add(jax.typeof(x), jax.typeof(y))(x, y)


def sub(x: Any, y: Any, /) -> UnitfulArray:
    """Subtract two unitful arrays of the same units and shape."""
    x, y = _match_varying(x, y)
    return Sub(jax.typeof(x), jax.typeof(y))(x, y)


def mul(x: Any, y: Any, /) -> UnitfulArray:
    """Multiply two unitful arrays, or one and a plain array."""
    x, y = _match_varying(x, y)
    return Mul(jax.typeof(x), jax.typeof(y))(x, y)


def _negate(x: Any, /) -> Any:
    """`-x`, through `mul` only if `x` is unitful.

    Negating a plain operand directly keeps a Python scalar weakly typed, so
    `q - 0.5` stays in `q`'s dtype; `mul(-1, 0.5)` would make it a strong
    float32 first.
    """
    aval = jax.typeof(x)
    if not isinstance(aval, UnitfulArrayTy):
        return -x
    if jnp.issubdtype(aval.dtype, jnp.unsignedinteger):
        # -1 does not fit; its wrapped-around value negates the same way.
        return mul(np.array(-1).astype(aval.dtype), x)
    return mul(-1, x)


def _lo_varying(aval: Any, /) -> frozenset:
    mat = getattr(aval, "mat", None)
    return frozenset() if mat is None else mat.varying


def _varying(x: Any, /) -> frozenset:
    """The `shard_map` mesh axes `x` varies over; empty outside one."""
    mat = getattr(jax.typeof(x), "mat", None)
    return frozenset() if mat is None else mat.varying


def _match_varying(x: Any, y: Any, /) -> tuple[Any, Any]:
    """Mark each operand as varying over the mesh axes the other varies over.

    Inside `shard_map`, JAX's own binary operations do this to a replicated
    operand (`pcast(..., to="varying")`), and it is what makes autodiff right:
    the transpose of that cast sums the operand's cotangent over the axes, so
    the gradient of a replicated operand collects every shard's contribution
    instead of only its own.
    """
    vx, vy = _varying(x), _varying(y)
    if vx == vy:
        return x, y
    return pcast_varying(x, vy - vx), pcast_varying(y, vx - vy)


def _is_jax(x: Any, /) -> bool:
    """Whether `x` is something JAX can type: an array, a scalar, a tracer.

    Not a `quaxify` tracer: its type is the plain array type of the `quax.Value`
    it holds, which would lose that value's own rules. Its own reflected method
    dispatches on both.
    """
    if isinstance(x, _QuaxTracer):
        return False
    try:
        jax.typeof(x)
    except (TypeError, ValueError):  # `ValueError` for a `__jax_array__` object
        return False
    return True


def _check_pspec(spec: Any, aval: Any, mesh: Any, /) -> "UnitfulArrayPspec":
    """`spec` as a `UnitfulArrayPspec`, checked against `aval` and `mesh`.

    JAX checks a spec's rank and axis names for a plain `PartitionSpec` only.
    """
    # A plain `PartitionSpec` is what JAX passes when `in_specs` is left out:
    # it infers the spec from the argument's (plain) sharding.
    if isinstance(spec, PartitionSpec):
        spec = UnitfulArrayPspec(spec)
    if not isinstance(spec, UnitfulArrayPspec):
        msg = (
            f"a unitful array's shard_map spec must be a PartitionSpec or a "
            f"UnitfulArrayPspec, got {spec!r}."
        )
        raise TypeError(msg)
    if len(spec.spec) > len(aval.shape):
        msg = (
            f"shard_map spec {spec} is too long for a unitful array of rank "
            f"{len(aval.shape)}, {aval.str_short()}."
        )
        raise ValueError(msg)
    known = set(getattr(mesh, "axis_names", ()))
    named = {n for e in spec.spec if e is not None for n in _names(e)}
    if known and (unknown := named - known):
        axes = ", ".join(sorted(map(str, unknown)))
        msg = f"shard_map spec {spec} names {axes}, which the mesh does not have."
        raise ValueError(msg)
    return spec


def _names(entry: Any, /) -> tuple:
    """The mesh axis names in one entry of a `PartitionSpec`."""
    return tuple(entry) if isinstance(entry, tuple) else (entry,)


def pcast_varying(x: Any, axes: frozenset, /) -> Any:
    """Make `x` vary over `axes` too, inside `shard_map` (JAX's `pvary`)."""
    axes = frozenset(axes) - _varying(x)  # `pcast` refuses an axis already varying
    if not axes:
        return x
    names = tuple(sorted(axes, key=str))
    aval = jax.typeof(x)
    if isinstance(aval, UnitfulArrayTy):
        array = jax.lax.pcast(unwrap(x), names, to="varying")
        return wrap(array, aval.units)
    return jax.lax.pcast(x, names, to="varying")


def int_pow(q: UnitfulArray, y: int, /) -> UnitfulArray:
    """Raise a unitful array to a static integer power."""
    return IntPow(jax.typeof(q), y)(q)


def sum(q: UnitfulArray, axes: tuple[int, ...] | None = None, /) -> UnitfulArray:  # noqa: A001
    """Sum a unitful array over `axes`, or over every axis if `axes` is `None`."""
    ndim = len(jax.typeof(q).shape)
    if axes is None:
        axes = tuple(builtins.range(ndim))
    for a in axes:
        if not -ndim <= a < ndim:
            msg = f"axis {a} is out of range for a unitful array of rank {ndim}"
            raise ValueError(msg)
    return Sum(jax.typeof(q), tuple(a + ndim if a < 0 else a for a in axes))(q)


def broadcast_in_dim(
    q: UnitfulArray,
    shape: tuple[int, ...],
    broadcast_dimensions: tuple[int, ...],
    sharding: Any = None,
    /,
) -> UnitfulArray:
    """Broadcast a unitful array, as `jax.lax.broadcast_in_dim` does for arrays."""
    return BroadcastInDim(
        jax.typeof(q), tuple(shape), tuple(broadcast_dimensions), sharding
    )(q)
