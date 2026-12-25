"""Compatibility utilities."""

__all__ = (
    "JAX_VERSION",
    # Flags
    "JAX_GE_0_8_0",
    "JAX_GE_0_8_2",
    "JAX_GE_0_9_2",
    "JAX_GE_0_10_0",
    "JAX_GE_0_10_1",
    "JAX_GE_0_10_2",
    "JAX_GE_0_11_0",
    "JAX_GE_0_12_0",
    "JAX_GE_0_12_1",
    # Features
    "ClosedJaxpr",
    "CustomJVPTraced",
    "call_hi_primitive_p",
    "custom_jvp3_enabled",
    "example_of",
    "flat_tree",
    "hi_aval",
    "is_hi_type",
    "jit_p",
    "is_early_inline",
    "manual_axes",
    "scan_bind_params",
    "to_ct_aval",
    "typeof",
    "unpack_scan_args",
    "varying_axes",
    "with_varying",
)

from collections.abc import Callable, Sequence
from importlib.metadata import version
from typing import Any, Final

import jax
import jax._src.core as jax_core
import jax.extend.core as jexc
import jax.numpy as jnp
import plum
from jaxtyping import Array
from packaging.version import Version


JAX_VERSION: Final = Version(version("jax"))
JAX_GE_0_8_0: Final = JAX_VERSION >= Version("0.8.0")
JAX_GE_0_8_2: Final = JAX_VERSION >= Version("0.8.2")
JAX_GE_0_9_2: Final = JAX_VERSION >= Version("0.9.2")
JAX_GE_0_10_0: Final = JAX_VERSION >= Version("0.10.0")
JAX_GE_0_10_1: Final = JAX_VERSION >= Version("0.10.1")
JAX_GE_0_10_2: Final = JAX_VERSION >= Version("0.10.2")
JAX_GE_0_11_0: Final = JAX_VERSION >= Version("0.11.0")
JAX_GE_0_12_0: Final = JAX_VERSION >= Version("0.12.0")
JAX_GE_0_12_1: Final = JAX_VERSION >= Version("0.12.1")

# JAX 0.12 merged `ClosedJaxpr` into `Jaxpr` and removed it from
# `jax._src.core`; `jax.extend.core` keeps a public alias across versions.
ClosedJaxpr = jexc.ClosedJaxpr  # pyright: ignore[reportPrivateImportUsage]

# JAX 0.12 added the opt-in `jax_custom_jvp3` flag. With it on,
# `jax.custom_jvp.__call__` stops binding `custom_jvp_call_p` and instead binds
# the hijax `call_hi_primitive_p` with a `CustomJVPTraced` as its `_prim`
# parameter: the body pre-traced to a jaxpr, plus the user's JVP rule.
# `None` below 0.12, where neither exists and the flag can't be set.
CustomJVPTraced: type | None
call_hi_primitive_p: jexc.Primitive | None
if JAX_GE_0_12_0:
    from jax._src.hijax import (  # pyright: ignore[reportMissingImports]
        call_hi_primitive_p,
        CustomJVPTraced,
    )

    def custom_jvp3_enabled() -> bool:
        """Whether `jax.custom_jvp` is routed through `custom_jvp3`."""
        return jax.config.jax_custom_jvp3  # pyright: ignore[reportAttributeAccessIssue]

else:
    CustomJVPTraced = None
    call_hi_primitive_p = None

    def custom_jvp3_enabled() -> bool:
        """Whether `jax.custom_jvp` is routed through `custom_jvp3`."""
        return False


# `jit_p` was renamed from `pjit_p` in JAX 0.7.0, before the supported floor.
jit_p: jexc.Primitive = jax._src.pjit.jit_p  # pyright: ignore[reportAttributeAccessIssue]

# JAX 0.11.0 changed `jit_p`'s `inline` parameter from a `bool` to the
# `jax.Inline` enum: the old `True` became `Inline.JAX_EARLY` and the old
# `False` became `Inline.AUTO` (see `jax._src.pjit._canonicalize_inline`).
# Enum members are always truthy, so `bool(inline)` is no longer a valid test
# for "JAX asked us to inline the body at trace time"; only `JAX_EARLY` means
# that. The other members keep the call in the jaxpr and defer inlining to
# lowering or to XLA, which is the same structural situation as the old
# `False`.
is_early_inline: Callable[[Any], bool]
if JAX_GE_0_11_0:

    def is_early_inline(inline: Any, /) -> bool:
        """Whether `jit_p`'s `inline` parameter asks for inlining at trace time."""
        return inline is True or inline is jax.Inline.JAX_EARLY  # pyright: ignore[reportAttributeAccessIssue]

else:

    def is_early_inline(inline: Any, /) -> bool:
        """Whether `jit_p`'s `inline` parameter asks for inlining at trace time."""
        return bool(inline)


# JAX 0.11.0 reworked `scan_p`'s parameters: the positional `num_consts` /
# `num_carry` split (plus `linear` and `_split_transpose`) was replaced by a
# pair of `FlatTree` descriptors, `ft_in` and `ft_out`, which describe the
# const/carry/xs grouping of the inputs and the carry/ys grouping of the
# outputs.
#
# `unpack_scan_args` recovers the (consts, carry, xs) grouping, and
# `scan_bind_params` builds the parameters for re-binding `scan_p` with a
# quaxified body -- which generally has a *different* number of flat operands,
# since a single `ArrayValue` can flatten to several arrays.
if JAX_GE_0_11_0:
    from jax._src import (
        flattree as jax_flattree,  # pyright: ignore[reportAttributeAccessIssue]
    )

    def unpack_scan_args(
        args: Sequence[Any], params: dict[str, Any], /
    ) -> tuple[list, list, list]:
        """Split `scan_p`'s flat operands into (consts, carry, xs)."""
        groups = params["ft_in"].update(args).unpack()
        return tuple(list(g.vals) for g in groups)  # type: ignore[return-value]

    def scan_bind_params(
        params: dict[str, Any],
        /,
        *,
        num_consts: int,
        num_carry: int,
        num_xs: int,
        num_ys: int,
    ) -> dict[str, Any]:
        """Parameters for re-binding `scan_p` with the given group sizes.

        The rebuilt `ft_in`/`ft_out` use plain `nones`: the quaxified body is
        retraced from scratch, so none of the caller's forwarding or filtering
        optimizations (e.g. the `RightsOnly` markers JAX uses to prune extensive
        outputs) carry over to it.
        """
        rest = {k: v for k, v in params.items() if k not in ("ft_in", "ft_out")}
        nones = jax_flattree.nones
        return {
            **rest,
            "ft_in": jax_flattree.pack(
                (nones(num_consts), nones(num_carry), nones(num_xs))
            ),
            "ft_out": jax_flattree.pack((nones(num_carry), nones(num_ys))),
        }

else:

    def unpack_scan_args(
        args: Sequence[Any], params: dict[str, Any], /
    ) -> tuple[list, list, list]:
        """Split `scan_p`'s flat operands into (consts, carry, xs)."""
        nc = params["num_consts"]
        body_end = nc + params["num_carry"]
        return list(args[:nc]), list(args[nc:body_end]), list(args[body_end:])

    def scan_bind_params(
        params: dict[str, Any],
        /,
        *,
        num_consts: int,
        num_carry: int,
        num_xs: int,
        num_ys: int,
    ) -> dict[str, Any]:
        """Parameters for re-binding `scan_p` with the given group sizes.

        `linear` is a per-operand flag tuple (consts + carry + xs), dropped from
        `scan_p` in JAX 0.10.2. Quaxifying the body can change the flat operand
        count -- a single `ArrayValue` may flatten to several arrays -- in which
        case the incoming `linear` no longer lines up with the new operands and
        JAX's scan rules raise.

        Only rebuild `linear` when it is present *and* the operand count actually
        changed. When it matches (the common single-leaf case), keep JAX's
        original linearity analysis so `lax.scan`'s AD does not lose it to an
        all-`False` rebuild; when JAX no longer takes the parameter, never
        reintroduce it.
        """
        del num_ys
        new_params = {**params, "num_consts": num_consts, "num_carry": num_carry}
        n_operands = num_consts + num_carry + num_xs
        linear = params.get("linear")
        if linear is not None and len(linear) != n_operands:
            # Operand count changed: the old per-operand flags no longer align.
            # The body is retraced from scratch, so no linearity carries over.
            new_params["linear"] = (False,) * n_operands
        return new_params


typeof: Callable[[Any], Any]
if JAX_GE_0_8_2:
    typeof = jax.typeof
else:
    typeof = jax.core.get_aval  # pyright: ignore[reportAttributeAccessIssue]


# `AbstractValue.to_ct_aval` was added in JAX 0.9.2. Below it only
# `to_tangent_aval` exists; the two coincide on those versions.
def to_ct_aval(aval: Any, /) -> Any:
    """Return `aval`'s cotangent aval, on any supported JAX version."""
    return aval.to_ct_aval() if JAX_GE_0_9_2 else aval.to_tangent_aval()


# `AbstractValue.is_high` marks a hijax "hi type": a type JAX carries as a
# single typed value in a jaxpr and lowers into arrays only at compile time
# (`jax.experimental.hijax`). A *value* of such a type is an opaque leaf -- not
# a pytree -- so `jax.tree_util` walks straight past it, which is why Quax has
# to recognise one explicitly at its boundary.


def is_hi_type(aval: Any, /) -> bool:
    """Whether `aval` is a hijax type (`False` on a JAX without them)."""
    return getattr(aval, "is_high", False)


def hi_aval(x: Any, /) -> Any:
    """Return `x`'s hijax type, or `None` if `x` is not an immutable hi value.

    Mirrors `jax.typeof`'s own registry lookup (exact type, then MRO) rather
    than calling it, because `typeof` raises `TypeError` for the ordinary
    non-JAX objects that reach this function, and swallowing that would also
    swallow genuine errors raised from inside a user's own type function.

    Both attributes are read with `getattr`, which is what makes this work on
    every supported JAX: one without hi types has neither, and `False` is the
    right answer for both. `has_qdd` excludes mutable hi types (`hijax.Box`),
    which lower through a separate state object rather than the
    `lower_val`/`raise_val` pair used here.
    """
    # `str` and scalar-type classes such as `jnp.float32` have registered
    # abstractifiers that *raise* rather than decline. Neither can be a hi
    # value, and both are legitimate leaves of a function's output, so rule
    # them out before the lookup instead of swallowing errors from it.
    if isinstance(x, (str, type)):
        return None
    mappings = jax_core.pytype_aval_mappings
    for typ in type(x).__mro__:
        aval_fn = mappings.get(typ)
        if aval_fn is not None:
            aval = aval_fn(x)
            hi = is_hi_type(aval) and not getattr(aval, "has_qdd", False)
            return aval if hi else None
    return None


# Mark `jax.Array` as "faithful" for `plum` multiple dispatch.
#
# `plum` caches method resolution keyed on the *types* of the arguments, but
# only when every type registered on a function is "faithful" -- i.e. when
# ``isinstance(x, T)`` agrees with ``issubclass(type(x), T)``, so that the type
# alone determines dispatch. Newer JAX gives `jax.Array` a custom metaclass
# ``__instancecheck__``, so `plum` conservatively treats it as non-faithful.
#
# A single non-faithful type on a `plum` function disables its resolution cache
# entirely. Because `quax` registers ``convert`` methods targeting `jax.Array`
# (below), and `plum` runs ``convert`` on the return value of every dispatched
# function with a concrete return annotation, that uncached resolution is re-run
# on every such call -- a large, easily-avoided cost for any library built on
# `quax.ArrayValue`.
#
# Setting ``__faithful__`` re-enables the cache. It only gates *caching* of
# `plum`'s deterministic, type-based resolution; it never changes which method
# is selected, so results are unchanged. This must run before the ``convert``
# methods below are registered, so their signatures are built faithful.
jax.Array.__faithful__ = True  # type: ignore[attr-defined]


# Register plum conversions for JAX's typed literal scalars (TypedInt,
# TypedFloat, TypedComplex). These types were introduced in JAX 0.8.0 (the
# `jax._src.literals` module exists in 0.7.2, but without the `Typed*` classes)
# to preserve dtype information during canonicalization. They allow any library
# using quax.ArrayValue to seamlessly handle Python scalars that JAX internally
# represents as typed literals.
if JAX_GE_0_8_0:
    from jax._src import literals as jax_literals

    @plum.conversion_method(type_from=jax_literals.TypedInt, type_to=Array)  # type: ignore[arg-type]
    @plum.conversion_method(type_from=jax_literals.TypedFloat, type_to=Array)  # type: ignore[arg-type]
    @plum.conversion_method(type_from=jax_literals.TypedComplex, type_to=Array)  # type: ignore[arg-type]
    def _typed_int_to_array(obj: Any, /) -> Array:
        """Convert JAX typed literals to JAX arrays.

        JAX's typed literals carry dtype information through Python scalars.
        When canonicalizing inputs (e.g., int -> TypedInt), JAX preserves dtype
        info. This converter extracts that dtype and creates a proper JAX array.
        """
        return jnp.asarray(obj, dtype=obj.dtype)


# `shard_map` passes its body and results as `FlatTree`s from JAX 0.9.2 on (in
# `jax._src.tree_util` up to 0.10, then in `jax._src.flattree`). Below 0.9.2 it
# used a different protocol, which Quax does not implement.
flat_tree: Any = None
if JAX_GE_0_9_2:
    try:
        from jax._src.flattree import (  # pyright: ignore[reportMissingImports]
            flatten as flat_tree,
        )
    except ImportError:  # JAX 0.9.2 to 0.10.x
        import jax._src.tree_util as _tree_util

        flat_tree = _tree_util.FlatTree.flatten  # pyright: ignore[reportAttributeAccessIssue]


# The manual mesh axes an array varies over inside `shard_map`: `aval.vma` up to
# JAX 0.9, `aval.mat.varying` from 0.10.0 on. A hijax type keeps them in its lo
# types.


def varying_axes(aval: Any, /) -> frozenset[Any]:
    """The manual mesh axes a value of type `aval` varies over."""
    if is_hi_type(aval):
        out: frozenset[Any] = frozenset()
        for lo in aval.lo_ty():
            out |= varying_axes(lo)
        return out
    if JAX_GE_0_10_0:
        return frozenset(aval.mat.varying)
    return frozenset(aval.vma)


def with_varying(aval: Any, axes: frozenset[Any], /) -> Any:
    """`aval`, marked as varying over the manual mesh axes `axes`.

    An aval built without a mesh (as a `quax.Value`'s usually is) is put on the
    current one, since JAX only allows varying axes of a mesh the aval is on.
    """
    kw: dict[str, Any] = {}
    sharding = getattr(aval, "sharding", None)
    if sharding is not None and sharding.mesh.empty:
        kw["sharding"] = jax_core.get_cur_mesh_sharding()
    if JAX_GE_0_10_0:
        mat = aval.mat.update(varying=frozenset(axes))
        return aval.update(manual_axis_type=mat, **kw)
    return aval.update(vma=frozenset(axes), **kw)


def example_of(aval: Any, /) -> Any:
    """A `jax.ShapeDtypeStruct` to trace with in place of a value of type `aval`.

    It keeps the manual axes `aval` varies over, so that a function traced on it
    inside `shard_map` types its operations as JAX did.
    """
    kw: dict[str, Any] = {"weak_type": aval.weak_type, "sharding": aval.sharding}
    if JAX_GE_0_10_0:
        kw["manual_axis_type"] = aval.mat
    else:
        kw["vma"] = aval.vma
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, **kw)


def manual_axes() -> tuple[Any, ...]:
    """The mesh axes that are manual here: non-empty only inside `shard_map`."""
    return tuple(jax.sharding.get_abstract_mesh().manual_axes)
