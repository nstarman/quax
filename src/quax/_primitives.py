"""Quax's primitive handlers, and their caches for quaxified jaxprs."""

__all__ = ()

import dataclasses
import itertools
import weakref
from collections.abc import Callable, Sequence
from typing import Any, Final, no_type_check

import equinox as eqx
import jax
import jax._src.core as core
import jax.extend.core as jexc
import jax.numpy as jnp
import jax.tree_util as jtu
import plum
from jax._src.ad_checkpoint import name_p, remat_p
from jax._src.callback import io_callback_p, pure_callback_p
from jax._src.custom_batching import custom_vmap_p
from jax._src.debugging import debug_callback_p, debug_print_p
from jax._src.interpreters import partial_eval as pe
from jaxtyping import ArrayLike

from ._compat import (
    ClosedJaxpr,
    example_of,
    hi_aval,
    is_early_inline,
    is_hi_type,
    JAX_GE_0_12_1,
    jit_p,
    scan_bind_params,
    typeof,
    unpack_scan_args,
    varying_axes,
)
from ._dispatch import (
    _bind_dense_directly,
    _caches_of_dispatch,
    _rules,
    lift,
    register,
)
from ._dispatchable import (
    dispatch_call_p,
    DispatchableFunction,
    flat_body,
    JVPFunction,
    out_info,
    rebuild,
    TransposeFunction,
    vmapped,
)
from ._quaxify import _Quaxify, quaxify
from ._values import _is_value, _make_cache_finalizer, ArrayValue, Value


# Cache for jit_quax: maps (id(jaxpr), treedef) -> (jaxpr_wref, jitted_fn).
# Populated on any call that is not inlined at trace time — both from eager mode
# and from the JIT-inside-JIT path.  In both cases the jaxpr is stable (pjit
# caches it keyed by function + abstract args), so id(jaxpr) is a reliable key.
#
# entry[0] is a weakref to the jaxpr; the finalizer evicts the entry when the
# jaxpr is GC'd, preventing unbounded growth in programs that generate many
# distinct jaxprs.  In practice the jaxpr is kept alive by JAX's own pjit cache
# for the lifetime of the decorated function, so eviction is rare.
_jit_quax_cache: dict[tuple, tuple[Any, Any]] = {}


@register(jit_p)
def jit_quax(
    *args: ArrayLike | ArrayValue, jaxpr: Any, inline: Any, **kwargs: Any
) -> Any:
    del kwargs

    # `inline` is a bool before JAX 0.11.0 and a `jax.Inline` enum from 0.11.0
    # on, so it is typed as `Any` here and interpreted by `is_early_inline`.
    #
    # Early inline: JAX has already decided to inline the body — just re-quaxify
    # and interpret it directly without the jax.jit wrapper overhead.
    if is_early_inline(inline):
        # Construct `_Quaxify` directly rather than via `quaxify()`: this runs on
        # every inlined pjit in a quaxified trace, and `quaxify()`'s
        # `module_update_wrapper` (which only exists to copy __wrapped__/__doc__
        # for user introspection) is pure overhead for this transient wrapper.
        return _Quaxify(jexc.jaxpr_as_fun(jaxpr), True)(*args)

    leaves, treedef = jtu.tree_flatten(args)  # remove all Values

    # Non-inlined path: cache the jax.jit-wrapped quaxify callable so the
    # compiled XLA kernel is reused on subsequent calls with the same jaxpr.
    # This applies both for eager calls to a @jax.jit function and for nested
    # JIT tracing. id(jaxpr) is a reliable key here because the jaxpr is stable
    # for a given cached JAX lowering, and inlining is never requested at this
    # point.
    key = (id(jaxpr), treedef)
    entry = _jit_quax_cache.get(key)
    if entry is None:
        # The cached `jitted` must NOT strongly reference `jaxpr`: doing so would
        # pin the very object `entry[0]`'s weakref watches, so the finalizer could
        # never fire and the cache would grow without bound. Instead `qfun`
        # reaches `jaxpr` through the weakref, resolved only while tracing --
        # `jax.jit` runs compiled XLA on warm calls and never re-enters this
        # Python body. During any call `jaxpr` is alive (the caller passes it in),
        # so the weakref is always live when tracing actually happens.
        jaxpr_ref = weakref.ref(jaxpr, _make_cache_finalizer(_jit_quax_cache, key))

        def qfun(x: Any, _ref: Any = jaxpr_ref) -> Any:
            # Constructing `_Quaxify` directly (and calling `__call__` unbound)
            # bypasses `quaxify()`'s wrapper and eqx.Module.__call__'s dir() +
            # BoundMethod overhead.
            fn = _Quaxify(jexc.jaxpr_as_fun(_ref()), True)
            return _Quaxify.__call__(fn, *jtu.tree_unflatten(treedef, x))

        jitted = jax.jit(qfun)
        entry = (jaxpr_ref, jitted)
        _jit_quax_cache[key] = entry

    return entry[1](leaves)  # call without Quax; jax.jit reuses compiled kernel


# Cache for while_quax: (id(cond_jaxpr), id(body_jaxpr), cond_treedef,
#   body_treedef, val_treedef, leaf types)
#   -> (cond_wref, body_wref, quax_cond_jaxpr, quax_body_jaxpr, out_treedef,
#       materialised slots)
# entry[0]/entry[1] are weakrefs; their finalizers evict the entry when either
# original jaxpr is collected, preventing unbounded growth.
_while_quax_cache: dict[tuple, tuple] = {}


def _leaf_types(leaves: Any) -> tuple[Any, ...]:
    """The JAX types of flat leaves, for a cache key.

    A pytree structure does not fix its leaves' shapes and dtypes: one `Value`
    class can hold int16 leaves in one call and int32 leaves in the next (with
    the same `aval()`, so the same outer jaxpr). A quaxified body traced for
    one set of leaf types is wrong for another, so the types are part of the key.

    A hijax type may leave its lo types out of its equality, but the traced
    body depends on them (their shardings, the manual axes they vary over), so
    they are spelled out.
    """
    return tuple(
        (typeof(x), tuple(typeof(x).lo_ty())) if hi_aval(x) is not None else typeof(x)
        for x in leaves
    )


# One retrace settles a wrapper change; anything still moving after that is not
# a structure a single traced body can represent.
_MAX_CARRY_RETRACES: Final = 3

_SHARP_BITS_URL: Final = "https://nstarman.github.io/quax/explanation/sharp-bits/"

_CARRY_METADATA_CHANGED: Final = (
    "`{primitive}` carry changed structure: the body was given\n"
    "    {before}\n"
    "and returned\n"
    "    {after}\n"
    "A carry must look the same every iteration, and for a `quax.Value` that "
    f"includes its metadata -- see {_SHARP_BITS_URL}"
)

_CARRY_DID_NOT_SETTLE: Final = (
    "`{primitive}` carry structure did not settle after {retraces} traces "
    f"of the body -- see {_SHARP_BITS_URL}"
)

_CARRY_LEAF_COUNT_CHANGED: Final = (
    "`lax.while_loop` carry changed its number of arrays inside the body, so "
    "it cannot be bound against the initial carry."
)

_COND_BRANCHES_DISAGREE: Final = (
    "`lax.cond` branches returned different pytrees, and still disagreed after "
    f"materialising every `quax.Value` -- see {_SHARP_BITS_URL}"
)


_CARRY_STARTS_PLAIN: Final = (
    "`{primitive}` carry entry {i} starts as a plain array and the body returns it "
    "as a `{cls}`, which has no `quax.lift` rule to convert the plain array with. "
    f"Start the carry as a `{{cls}}` -- see {_SHARP_BITS_URL}"
)

_LIFTED_TO_ANOTHER_TYPE: Final = (
    "`quax.lift` was asked for a `{cls}` like\n"
    "    {like}\n"
    "and its rule returned\n"
    "    {out}\n"
    "A rule must return the structure, shapes and dtypes of `like`."
)

_HI_CARRY_TYPE_CHANGED: Final = (
    "`{primitive}` carry changed its hijax type: leaf {i} was given as {before} "
    "and returned as {after}. A carry must keep its hijax types every "
    f"iteration, as it keeps its pytree -- see {_SHARP_BITS_URL}"
)

_COND_HI_TYPES_DISAGREE: Final = (
    "`lax.cond` branches returned different hijax types: output {i} is {before} "
    "in branch 0 and {after} in branch {j}. Every branch must agree on its "
    f"outputs' hijax types, as on their pytrees -- see {_SHARP_BITS_URL}"
)


def _hi_type_mismatch(before: Any, after: Any, /) -> "tuple[int, Any, Any] | None":
    """The first hijax leaf whose type differs between two flat lists of avals.

    A hijax type is held in a leaf's aval, so a pytree comparison, which is all
    `_check_carry_stable` and `cond_quax` do otherwise, cannot see it change. And
    the `bind`s of `cond_p`, `scan_p` and `while_p` do not run the type checks
    that `lax.cond`, `lax.scan` and `lax.while_loop` do, so an unchecked change
    would be silently relabelled with the first type.

    Only a leaf that is hi on both sides is compared. Plain leaves are left to
    JAX: their types are fixed by the outer program's avals. And a leaf that is
    plain on one side and hi on the other is how autodiff's plain zero
    accumulators meet hi cotangents (a `scan` under `grad` inside `quaxify`), so
    it stays allowed, as it was.
    """
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        if is_hi_type(b) and is_hi_type(a) and b != a:
            return i, b, a
    return None


def _check_carry_hi_types(
    jaxpr: Any, nconsts: int, ncarry: int, primitive: str
) -> None:
    """Reject a loop body whose carry leaves change their hijax type."""
    carry_in = jaxpr.in_avals[nconsts : nconsts + ncarry]
    bad = _hi_type_mismatch(carry_in, jaxpr.out_avals[:ncarry])
    if bad is not None:
        i, before, after = bad
        raise TypeError(
            _HI_CARRY_TYPE_CHANGED.format(
                primitive=primitive, i=i, before=before, after=after
            )
        )


def _check_carry_stable(before: Any, after: Any, primitive: str) -> None:
    """Reject a loop body that changes a carried `Value`'s metadata.

    A slot that gains or loses its `Value` wrapper is not this: materialising or
    promoting leaves an honest plain array, and the caller settles it by
    retracing. Only a slot that is a `Value` on both sides, with different
    metadata, is unrepresentable -- so compare slot by slot.
    """
    before_leaves = jtu.tree_leaves(before, is_leaf=_is_value)
    after_leaves = jtu.tree_leaves(after, is_leaf=_is_value)
    if len(before_leaves) != len(after_leaves):
        # A different count is a shape-level change; leave it to JAX to report.
        return
    for b, a in zip(before_leaves, after_leaves):
        if not (_is_value(b) and _is_value(a)):
            continue
        b_treedef = jtu.tree_structure(b)
        a_treedef = jtu.tree_structure(a)
        if b_treedef == a_treedef:
            continue
        msg = _CARRY_METADATA_CHANGED.format(
            primitive=primitive, before=b_treedef, after=a_treedef
        )
        raise TypeError(msg)


def _zero_like(leaf: Any, /) -> Any:
    """A zero of an abstract leaf's type, or `None` if its hijax type has none."""
    if not is_hi_type(leaf):
        return jnp.zeros(leaf.shape, leaf.dtype)
    try:
        return leaf.vspace_zero()
    except (AssertionError, NotImplementedError):  # `HiType`'s own: not overridden
        return None


def _lift_slot(x: Any, like: Any, /) -> Any:
    """Plain `x` as a `Value` like the abstract `like`, or `NotImplemented`."""
    if not lift._has_rule(x, like):  # so do not allocate the zeros
        return NotImplemented
    leaves, treedef = jtu.tree_flatten(like)
    zeros = [_zero_like(leaf) for leaf in leaves]
    if any(z is None for z in zeros):
        return NotImplemented
    out = lift(x, jtu.tree_unflatten(treedef, zeros))
    if out is NotImplemented:
        return out
    # The loop's `bind` does not check its carry, so a mismatch would be read from
    # the wrong arrays.
    out_leaves, out_treedef = jtu.tree_flatten(out)
    want = (treedef, _lowered_types(leaves))
    got = (out_treedef, _lowered_types([typeof(leaf) for leaf in out_leaves]))
    if got != want:
        raise TypeError(
            _LIFTED_TO_ANOTHER_TYPE.format(cls=type(like).__name__, like=want, out=got)
        )
    return out


def _lift_slots(carry: Sequence[Any], likes: Sequence[Any]) -> tuple[Any, ...]:
    """`carry`, with the slots `_settle_carry` found a `Value` for lifted to it."""
    return tuple(
        c if like is None else _lift_slot(c, like)
        for c, like in zip(carry, likes, strict=True)
    )


def _lowered_types(leaves: Any, /) -> list[tuple[Any, Any]]:
    """The shape and dtype of each array that these abstract leaves lower to."""
    lowered = (t for x in leaves for t in (x.lo_ty() if is_hi_type(x) else (x,)))
    return [(t.shape, t.dtype) for t in lowered]


def _settle_carry(
    trace: Any, init: Sequence[Any], primitive: str, *, promote: bool
) -> Any:
    """Trace a loop body until its carry's structure stops changing.

    `trace(carry)` returns `make_jaxpr(..., return_shape=True)` of the body, whose
    outputs start with the carry. Returns that last trace, the settled carry, and
    for each slot of `init` the abstract `Value` to lift it to, or `None`.

    A slot that is plain but comes back a `Value` is lifted with
    `quax.lift`, if the type has a rule. Otherwise it is retraced as that
    `Value` only if `promote`: `scan` keeps it plain, as that is how autodiff's
    plain zero accumulator meets a hijax cotangent, which does not bind as a
    `Value`. Either way its one array is then bound as the `Value`'s, so the
    `Value` must lower to one array of that type.
    """
    init = tuple(init)
    carry = init
    likes: list[Any] = [None] * len(init)
    traces = 0
    limit = _MAX_CARRY_RETRACES
    while traces < limit:
        result = trace(carry)
        traces += 1
        out_carry = tuple(result[1][: len(carry)])

        # Lift from `init` each time, as what a slot becomes can change once
        # another is lifted: a float32 pair may become a float64 one.
        lifted = False
        refused: dict[int, Any] = {}
        for i, (x, out) in enumerate(zip(init, out_carry, strict=True)):
            if _is_value(x) or not _is_value(out):
                continue
            if jtu.tree_flatten(likes[i]) == jtu.tree_flatten(out):
                continue
            if _lift_slot(x, out) is NotImplemented:
                refused[i] = out
            else:
                likes[i] = out
                lifted = True
        if lifted:
            carry = tuple(
                c if like is None else y
                for c, like, y in zip(
                    carry, likes, _lift_slots(init, likes), strict=True
                )
            )
            # Lifting one slot can make another a `Value`, or change its type.
            limit = _MAX_CARRY_RETRACES + 2 * len(init)
            continue

        _check_carry_stable(carry, out_carry, primitive)
        if not promote:
            out_carry = tuple(
                c if _is_value(o) else o for c, o in zip(carry, out_carry, strict=True)
            )
        if jtu.tree_structure(carry) == jtu.tree_structure(out_carry):
            for i, out in refused.items():
                _check_plain_start(init[i], out, i, primitive)
            return result, carry, tuple(likes)
        carry = out_carry
    msg = _CARRY_DID_NOT_SETTLE.format(primitive=primitive, retraces=traces)
    raise TypeError(msg)


def _check_plain_start(x: Any, out: Any, i: int, primitive: str) -> None:
    """Reject a plain slot whose array cannot stand for the `Value` it becomes."""
    ty = typeof(x)
    if _lowered_types(jtu.tree_leaves(out)) != [(ty.shape, ty.dtype)]:
        raise TypeError(
            _CARRY_STARTS_PLAIN.format(primitive=primitive, i=i, cls=type(out).__name__)
        )


def _materialised_slots(
    init: Sequence[Any], settled: Sequence[Any]
) -> tuple[bool, ...]:
    """The carry slots that are a `Value` initially but plain once settled.

    Their leaves are not the array the settled body expects, so they are
    materialised before the loop is bound.
    """
    return tuple(
        _is_value(a) and not _is_value(s) for a, s in zip(init, settled, strict=True)
    )


def _materialise_slots(carry: Sequence[Any], slots: tuple[bool, ...]) -> list[Any]:
    """`carry`, with the slots `_materialised_slots` picked out materialised."""
    return [
        type(x).materialise(x) if m else x for x, m in zip(carry, slots, strict=True)
    ]


def _as_function(fn: Any) -> Any:
    """`fn` as a plain function, for `jax.make_jaxpr`.

    JAX names a traced callable without `__code__` by `str(fn)`, and the `str`
    of a `quaxify(jaxpr_as_fun(jaxpr))` pretty-prints the whole jaxpr, on every
    trace. A plain function has a name, so JAX skips that.
    """
    return lambda *args: fn(*args)


@register(jax.lax.while_p)
def while_quax(
    *args: ArrayValue | ArrayLike,
    cond_nconsts: int,
    cond_jaxpr: ClosedJaxpr,
    body_nconsts: int,
    body_jaxpr: ClosedJaxpr,
) -> tuple[ArrayValue | ArrayLike, ...]:
    body_end = cond_nconsts + body_nconsts
    cond_consts = args[:cond_nconsts]
    body_consts = args[cond_nconsts:body_end]
    init_vals = args[body_end:]

    cond_leaves, cond_treedef = jtu.tree_flatten(cond_consts)
    body_leaves, body_treedef = jtu.tree_flatten(body_consts)
    init_val_leaves, val_treedef = jtu.tree_flatten(init_vals)

    # The quaxified jaxprs depend on the consts' types as well as the carry's.
    key = (
        id(cond_jaxpr),
        id(body_jaxpr),
        cond_treedef,
        body_treedef,
        val_treedef,
        _leaf_types((*cond_leaves, *body_leaves, *init_val_leaves)),
    )
    entry = _while_quax_cache.get(key)
    if entry is None:
        quax_body_fn = quaxify(jexc.jaxpr_as_fun(body_jaxpr))

        def trace(vals: tuple[Any, ...]) -> Any:
            return jax.make_jaxpr(_as_function(quax_body_fn), return_shape=True)(
                *body_consts, *vals
            )

        (quax_body_jaxpr, _), vals, likes = _settle_carry(
            trace, init_vals, "lax.while_loop", promote=True
        )
        slots = _materialised_slots(init_vals, vals)
        n_carry = len(jtu.tree_leaves(vals))
        _check_carry_hi_types(
            quax_body_jaxpr, len(body_leaves), n_carry, "lax.while_loop"
        )
        # The condition sees the settled carry too.
        quax_cond_fn = quaxify(jexc.jaxpr_as_fun(cond_jaxpr))
        quax_cond_jaxpr = jax.make_jaxpr(_as_function(quax_cond_fn))(
            *cond_consts, *vals
        )
        out_treedef = jtu.tree_structure(vals)
        fin = _make_cache_finalizer(_while_quax_cache, key)
        entry = (
            weakref.ref(cond_jaxpr, fin),
            weakref.ref(body_jaxpr, fin),
            quax_cond_jaxpr,
            quax_body_jaxpr,
            out_treedef,
            slots,
            likes,
        )
        _while_quax_cache[key] = entry
    else:
        _, _, quax_cond_jaxpr, quax_body_jaxpr, out_treedef, slots, likes = entry

    if any(slots) or any(like is not None for like in likes):
        init_vals = _materialise_slots(_lift_slots(init_vals, likes), slots)
        init_val_leaves = jtu.tree_leaves(init_vals)
    if len(init_val_leaves) != len(quax_body_jaxpr.out_avals):
        raise TypeError(_CARRY_LEAF_COUNT_CHANGED)

    out_val = jax.lax.while_p.bind(
        *cond_leaves,
        *body_leaves,
        *init_val_leaves,
        # A `Value` const flattens to several leaves, so count leaves, not args.
        cond_nconsts=len(cond_leaves),
        cond_jaxpr=quax_cond_jaxpr,
        body_nconsts=len(body_leaves),
        body_jaxpr=quax_body_jaxpr,
    )
    result = jtu.tree_unflatten(out_treedef, out_val)
    return result


@register(jax.lax.cond_p)
def cond_quax(
    index: ArrayLike,
    *args: ArrayValue | ArrayLike,
    branches: tuple[ClosedJaxpr, ...],
    **params: Any,  # `linear` and `branches_platforms`, on the JAXs that have them
) -> Any:
    flat_args, in_tree = jtu.tree_flatten(args)

    out_trees: list[Any] = []

    def _make_quax_branch(jaxpr: ClosedJaxpr, /, *, materialise: bool) -> ClosedJaxpr:
        def flat_quax_call(flat_args: list[Any]) -> list[Any]:
            _args = jtu.tree_unflatten(in_tree, flat_args)
            out = quaxify(jexc.jaxpr_as_fun(jaxpr))(*_args)
            if materialise:
                out = jtu.tree_map(
                    lambda x: type(x).materialise(x) if _is_value(x) else x,
                    out,
                    is_leaf=_is_value,
                )
            flat_out, out_tree = jtu.tree_flatten(out)
            out_trees.append(out_tree)
            return flat_out

        return jax.make_jaxpr(flat_quax_call)(flat_args)

    quax_branches = tuple(_make_quax_branch(j, materialise=False) for j in branches)

    if any(t != out_trees[0] for t in out_trees[1:]):
        # The branches disagree on which outputs are `Value`s, and `cond_p`
        # needs one structure. Retrace with every `Value` materialised --
        # the fallback `Value.default` already applies to any primitive with no
        # rule. A type that refuses to materialise raises from there instead.
        out_trees.clear()
        quax_branches = tuple(_make_quax_branch(j, materialise=True) for j in branches)
        if any(t != out_trees[0] for t in out_trees[1:]):
            raise TypeError(_COND_BRANCHES_DISAGREE)

    for j, branch in enumerate(quax_branches[1:], start=1):
        bad = _hi_type_mismatch(quax_branches[0].out_avals, branch.out_avals)
        if bad is not None:
            i, before, after = bad
            raise TypeError(
                _COND_HI_TYPES_DISAGREE.format(i=i, before=before, after=after, j=j)
            )

    out_val = jax.lax.cond_p.bind(index, *flat_args, branches=quax_branches, **params)
    return jtu.tree_unflatten(out_trees[0], out_val)


# Cache for scan_quax: (id(jaxpr), consts_treedef, carry_treedef, xs_treedef,
#   consts and carry leaf types, xs per-step types)
#   -> (jaxpr_wref, quax_jaxpr, out_treedef, materialised slots)
# entry[0] is a weakref; the finalizer evicts the entry when the jaxpr is
# collected, preventing unbounded growth.
_scan_quax_cache: dict[tuple, tuple] = {}


def _scan_step_type(x: Any, length: int) -> Any:
    """The type of one step of the scanned-over input `x`: the body's view of it.

    A plain array gives its aval without the leading axis, which keeps the
    manual mesh axes it varies over inside `shard_map`. A hijax value cannot:
    that would drop its type, so the body would be traced on the low-level
    array and miss the rules registered for the type.
    Instead ask the type itself for its per-step type (the same `dec_rank` that
    `lax.scan` uses).
    """
    aval = typeof(x)
    if is_hi_type(aval):
        return core.mapped_leading_aval(length, aval)  # a HiType
    # The aval rather than a `ShapeDtypeStruct`, which would drop the manual
    # mesh axes `x` varies over inside `shard_map`.
    return core.mapped_aval(length, 0, aval)


@register(jax.lax.scan_p)
def scan_quax(*args: ArrayValue | ArrayLike, jaxpr, **kwargs: Any) -> Any:
    """Quax handler for ``lax.scan_p``.

    Splits the flat ``args`` sequence into the three groups that ``lax.scan``
    uses — constants, initial carry, and stacked ``xs`` — then builds a
    quaxified jaxpr for the scan body and re-binds the primitive with it.

    How that grouping is encoded in the primitive's parameters changed in JAX
    0.11.0, so both the split and the re-bind go through `_compat`.

    The quaxified body jaxpr is cached by ``(id(jaxpr), consts_treedef,
    carry_treedef, xs_treedef, leaf types)`` so that repeated calls with the
    same scan body, pytree structure and leaf types skip the
    ``jax.make_jaxpr`` tracing step. The leaf types of ``xs`` are those of one
    step, so a different scan length reuses the cached body.
    """
    consts, carry, xs = unpack_scan_args(args, kwargs)

    consts_flat, c_tree = jtu.tree_flatten(consts)
    carry_flat, v_tree = jtu.tree_flatten(carry)
    xs_flat, x_tree = jtu.tree_flatten(xs)

    nc = len(consts_flat)

    steps = [_scan_step_type(x, kwargs["length"]) for x in xs_flat]
    key = (
        id(jaxpr),
        c_tree,
        v_tree,
        x_tree,
        _leaf_types((*consts_flat, *carry_flat)),
        tuple(steps),
    )
    entry = _scan_quax_cache.get(key)
    if entry is None:
        # Trace the body against one abstract per-step slice of each xs (its
        # shape without the leading scan axis). Using an abstract slice rather
        # than a concrete `x[0]` keeps this valid when the scan length is 0,
        # which `x[0]` would index out of bounds.
        xs_slices = [
            s.vspace_zero() if getattr(s, "is_high", False) else s for s in steps
        ]
        xs_step = jtu.tree_unflatten(x_tree, xs_slices)
        quax_fn = quaxify(core.jaxpr_as_fun(jaxpr))

        def trace(carry: tuple[Any, ...]) -> Any:
            return jax.make_jaxpr(_as_function(quax_fn), return_shape=True)(
                *consts, *carry, *xs_step
            )

        (quax_jaxpr, out_shape), settled, likes = _settle_carry(
            trace, carry, "lax.scan", promote=False
        )
        slots = _materialised_slots(carry, settled)
        _check_carry_hi_types(quax_jaxpr, nc, len(jtu.tree_leaves(settled)), "lax.scan")
        out_tree = jtu.tree_structure(out_shape)
        entry = (
            weakref.ref(jaxpr, _make_cache_finalizer(_scan_quax_cache, key)),
            quax_jaxpr,
            out_tree,
            slots,
            likes,
        )
        _scan_quax_cache[key] = entry
    else:
        _, quax_jaxpr, out_tree, slots, likes = entry

    if any(slots) or any(like is not None for like in likes):
        carry = _materialise_slots(_lift_slots(carry, likes), slots)
        carry_flat = jtu.tree_leaves(carry)
    nv = len(carry_flat)

    out_flat = jax.lax.scan_p.bind(
        *consts_flat,
        *carry_flat,
        *xs_flat,
        jaxpr=quax_jaxpr,
        **scan_bind_params(
            kwargs,
            num_consts=nc,
            num_carry=nv,
            num_xs=len(xs_flat),
            num_ys=len(quax_jaxpr.out_avals) - nv,
        ),
    )

    return jtu.tree_unflatten(out_tree, out_flat)


# Cache for remat_quax: (id(jaxpr), treedef, leaf avals)
#   -> (jaxpr_wref, quaxified open jaxpr, consts, out_tree)
# The leaf avals are part of the key because two values with the same aval and
# tree structure can still hold differently shaped arrays (a LoRA's rank).
_remat_quax_cache: dict[tuple, tuple] = {}
_caches_of_dispatch.extend(
    (_jit_quax_cache, _while_quax_cache, _scan_quax_cache, _remat_quax_cache)
)


@register(remat_p)
def remat_quax(
    *args: Any,  # a concrete hijax value is neither an `ArrayLike` nor a Value
    jaxpr: Any,
    prevent_cse: Any,
    **params: Any,
) -> Any:
    """Quax handler for ``remat_p``, which `jax.checkpoint` binds.

    Quaxifies the checkpointed body and binds `remat_p` again with it, so the
    body is still rematerialised rather than inlined, and every other
    parameter (`policy`, and `differentiated`, which JAX's own autodiff rules
    set) is passed through unchanged. A per-argument `prevent_cse` is repeated
    for each array of an argument that is a `quax.Value`.

    Before JAX 0.12.1, `jax.checkpoint` evaluated without `grad` drops a hijax
    type (a JAX bug), so there a body with a hijax leaf is inlined instead:
    correct, but not rematerialised.
    """
    leaves, treedef = jtu.tree_flatten(args)  # remove all Values

    if not JAX_GE_0_12_1 and any(hi_aval(x) is not None for x in leaves):
        fn = jexc.jaxpr_as_fun(ClosedJaxpr(jaxpr, ()))
        return _Quaxify(fn, True)(*args)

    if not any(_is_value(x) for x in args):  # nothing to quaxify
        return remat_p.bind(*args, jaxpr=jaxpr, prevent_cse=prevent_cse, **params)

    key = (id(jaxpr), treedef, _leaf_types(leaves))
    entry = _remat_quax_cache.get(key)
    if entry is None:
        fn = jexc.jaxpr_as_fun(ClosedJaxpr(jaxpr, ()))

        @no_type_check  # for beartype
        def quax_fn(*flat: Any) -> Any:
            body = _Quaxify(fn, True)
            return _Quaxify.__call__(body, *jtu.tree_unflatten(treedef, flat))

        closed, out_shape = jax.make_jaxpr(quax_fn, return_shape=True)(*leaves)
        entry = (
            weakref.ref(jaxpr, _make_cache_finalizer(_remat_quax_cache, key)),
            pe.convert_constvars_jaxpr(closed.jaxpr),
            tuple(closed.consts),
            jtu.tree_structure(out_shape),
        )
        _remat_quax_cache[key] = entry
    _, quax_jaxpr, consts, out_tree = entry

    # `prevent_cse` is a bool, or one per argument (now per array, then).
    if isinstance(prevent_cse, tuple):
        per_leaf = (
            flag
            for arg, flag in zip(args, prevent_cse, strict=True)
            for _ in jtu.tree_leaves(arg)
        )
        prevent_cse = (False,) * len(consts) + tuple(per_leaf)
    out_flat = remat_p.bind(
        *consts, *leaves, jaxpr=quax_jaxpr, prevent_cse=prevent_cse, **params
    )
    return jtu.tree_unflatten(out_tree, out_flat)


# Its all-dense case binds `remat_p` as is.
_bind_dense_directly(remat_p, remat_quax)


# ---------------------------------------------------------------------------
# Primitives that return their operands unchanged
# ---------------------------------------------------------------------------
#
# `lax.stop_gradient`, `lax.optimization_barrier`, `checkpoint_name` (`name_p`)
# and a copy (`copy_p`) each return values equal to their operands. For a
# `Value` that means binding the primitive on each of its arrays and keeping the
# `Value` around them: materialising, which is what a primitive with no rule
# does, would throw away the type (or fail, for one that refuses to
# materialise, such as `LoraArray` or a `HiValue`).


def _passes_through(x: Any, /) -> bool:
    """Whether `x` is a leaf the primitive should be bound on: an array."""
    return eqx.is_array(x) or hi_aval(x) is not None


def _bind_on_leaves(
    primitive: jexc.Primitive, args: tuple[Any, ...], params: dict[str, Any]
) -> tuple[Any, ...]:
    """Bind a value-preserving `primitive` on every array in `args`.

    Returns `args` with each array replaced by the primitive's result, so every
    `Value` keeps its type and its static fields. A hijax leaf cannot simply have
    the primitive bound on it: JAX gives these primitives no rule to lower a hijax
    operand under `jit`. It goes through its type's own lowering instead (see
    `quax.experimental.hijax`). A multiple-results primitive
    (`optimization_barrier`) is bound once, on every array together, as the
    caller asked.
    """
    leaves, treedef = jtu.tree_flatten(args)
    idx = [i for i, x in enumerate(leaves) if _passes_through(x)]
    arrays = [leaves[i] for i in idx]
    is_hi = [hi_aval(x) is not None for x in arrays]
    if not any(is_hi):
        out = (
            primitive.bind(*arrays, **params)
            if primitive.multiple_results
            else [_bind_one(primitive, x, params) for x in arrays]
        )
    else:
        # Lazy: the hijax module needs a newer JAX than quax does, so it is only
        # imported once a hijax operand shows that this JAX has it.
        from .experimental.hijax import _bind_lowered  # noqa: PLC0415

        if primitive.multiple_results:
            out = _bind_lowered(primitive, arrays, params)
        else:
            # One array at a time, so only a hijax one needs its type's lowering.
            out = [
                _bind_lowered(primitive, [x], params)[0]
                if hi
                else _bind_one(primitive, x, params)
                for x, hi in zip(arrays, is_hi, strict=True)
            ]
    for i, o in zip(idx, out, strict=True):
        leaves[i] = o
    return jtu.tree_unflatten(treedef, leaves)


def _bind_one(primitive: jexc.Primitive, x: Any, params: dict[str, Any]) -> Any:
    # `lax.stop_gradient` binds only on inexact arrays (an integer array has no
    # gradient to stop); keep to that, rather than give JAX operands it never
    # binds the primitive on.
    if primitive is jax.lax.stop_gradient_p and not jnp.issubdtype(
        x.dtype, jnp.inexact
    ):
        return x
    return primitive.bind(x, **params)


@register(jax.lax.stop_gradient_p)
def stop_gradient_value(x: Value, /) -> Value:
    """`lax.stop_gradient` on each array of `x`."""
    return _bind_on_leaves(jax.lax.stop_gradient_p, (x,), {})[0]


@register(name_p)
def name_value(x: Value, /, *, name: Any) -> Value:
    """`checkpoint_name` on each array of `x`, for a name-based remat policy."""
    return _bind_on_leaves(name_p, (x,), {"name": name})[0]


@register(jax.lax.copy_p)
def copy_value(x: Value, /) -> Value:
    """A copy of each array of `x`."""
    return _bind_on_leaves(jax.lax.copy_p, (x,), {})[0]


@register(jax.lax.optimization_barrier_p)
def optimization_barrier_value(*args: Value | ArrayLike) -> tuple[Any, ...]:
    """One `lax.optimization_barrier` across every array of every operand."""
    return _bind_on_leaves(jax.lax.optimization_barrier_p, args, {})


@register(core.pvary_p)
def pvary_value(*args: Value | ArrayLike, axes: Any, **params: Any) -> Any:
    """`pvary` on each array: `shard_map` marks its inputs as varying with it.

    JAX decides to insert a `pvary` from the `Value`'s `aval()`, which says
    nothing about the axes its arrays vary over, so an array that already varies
    over some of `axes` is only marked for the rest. Unlike the primitives above,
    `pvary` changes a hijax type, so a hijax leaf is handed to JAX as it is; a
    hijax type that needs more registers its own rule (as `quax.examples.hijax`
    does). `pvary` is a multiple-results primitive before JAX 0.10.
    """

    def vary(x: Any) -> Any:
        # A Python scalar (JAX hands literals over as `TypedFloat` and friends)
        # is invariant too, and must be marked or it meets a varying array.
        if not (_passes_through(x) or isinstance(x, (int, float, complex))):
            return x
        new = tuple(a for a in axes if a not in varying_axes(typeof(x)))
        if not new:
            return x
        out = core.pvary_p.bind(x, axes=new, **params)
        return out[0] if core.pvary_p.multiple_results else out

    result = jtu.tree_map(vary, args)
    return list(result) if core.pvary_p.multiple_results else result[0]


for _prim, _rule in (
    (core.pvary_p, pvary_value),
    (jax.lax.stop_gradient_p, stop_gradient_value),
    (name_p, name_value),
    (jax.lax.copy_p, copy_value),
    (jax.lax.optimization_barrier_p, optimization_barrier_value),
):
    _bind_dense_directly(_prim, _rule)
del _prim, _rule


# ---------------------------------------------------------------------------
# `lax.custom_linear_solve`
# ---------------------------------------------------------------------------


def _example_of(aval: Any, /) -> Any:
    """An argument of type `aval` to trace with: a hijax zero, or a shape."""
    if is_hi_type(aval):
        return aval.vspace_zero()
    return example_of(aval)


def _quaxify_jaxpr(jaxpr: ClosedJaxpr, consts: Any, ins: Any) -> tuple[Any, ...]:
    """Trace `jaxpr` under `quaxify` on `consts` and `ins`, which may be `Value`s.

    Returns the traced jaxpr with its constants made leading inputs, those
    constants followed by the leaves of `consts`, and the output values (whose
    leaves are only shapes).
    """
    c_leaves, c_tree = jtu.tree_flatten(consts)
    i_leaves, i_tree = jtu.tree_flatten(ins)
    nc = len(c_leaves)
    out_trees: list[Any] = []

    @no_type_check  # for beartype
    def flat_fn(*flat: Any) -> list[Any]:
        c = jtu.tree_unflatten(c_tree, flat[:nc])
        i = jtu.tree_unflatten(i_tree, flat[nc:])
        out = _Quaxify(jexc.jaxpr_as_fun(jaxpr), True)(*c, *i)
        out_leaves, out_tree = jtu.tree_flatten(list(out))
        out_trees.append(out_tree)
        return out_leaves

    closed = jax.make_jaxpr(flat_fn)(*c_leaves, *i_leaves)
    open_jaxpr = ClosedJaxpr(pe.convert_constvars_jaxpr(closed.jaxpr), ())
    examples = [_example_of(a) for a in closed.out_avals]
    out_values = jtu.tree_unflatten(out_trees[-1], examples)
    return open_jaxpr, [*closed.consts, *c_leaves], out_values


def _leaf_avals(values: Any, /) -> list[Any]:
    """The shape and dtype of each array of `values`, or its type if hijax.

    `weak_type` and the manual axes an array varies over are left out: neither
    changes the vector space, and the traced examples do not carry them.
    """
    out: list[Any] = []
    for x in jtu.tree_leaves(values):
        aval = x if isinstance(x, jax.ShapeDtypeStruct) else typeof(x)
        out.append(aval if is_hi_type(aval) else (tuple(aval.shape), aval.dtype))
    return out


def _implicit_solve(
    matvec: Any, solve: Any, mv_c: list[Any], s_c: list[Any], b: list[Any], /
) -> Any:
    """The quaxified `solve` on `b`, with the implicit derivative of a linear solve.

    Called where `custom_linear_solve` cannot be bound again. Its derivative
    is the one `custom_linear_solve` gives: for `matvec(x) = b`, the tangent of
    `x` is `solve(db - dmatvec(x))`, where `dmatvec` is `matvec`'s derivative
    in its own constants. `solve`'s constants get none: JAX stops their
    gradient (the LU factors of `jnp.linalg.solve`, say), so differentiating
    through `solve` alone would lose `matvec`'s dependence on them. The tangent
    is a call to `solve` again, so reverse mode needs `solve` to be
    transposable (not a `while_loop`).
    """
    mv_leaves, mv_tree = jtu.tree_flatten(mv_c)
    s_leaves, s_tree = jtu.tree_flatten(s_c)
    b_leaves, b_tree = jtu.tree_flatten(b)
    x_trees: list[Any] = []

    def solve_flat(s_l: list[Any], b_l: list[Any]) -> list[Any]:
        x = _Quaxify(jexc.jaxpr_as_fun(solve), True)(
            *jtu.tree_unflatten(s_tree, s_l), *jtu.tree_unflatten(b_tree, b_l)
        )
        x_leaves, x_tree = jtu.tree_flatten(list(x))
        x_trees.append(x_tree)
        return x_leaves

    def matvec_flat(c_l: list[Any], x_l: list[Any]) -> list[Any]:
        out = _Quaxify(jexc.jaxpr_as_fun(matvec), True)(
            *jtu.tree_unflatten(mv_tree, c_l), *jtu.tree_unflatten(x_trees[-1], x_l)
        )
        return jtu.tree_leaves(list(out))

    @jax.custom_jvp
    def implicit(mv_l: list[Any], s_l: list[Any], b_l: list[Any]) -> list[Any]:
        return solve_flat(s_l, b_l)

    @implicit.defjvp
    def implicit_jvp(primals: Any, tangents: Any) -> Any:
        mv_l, s_l, b_l = primals
        dmv, _, db = tangents
        x = implicit(mv_l, s_l, b_l)
        _, dmv_x = jax.jvp(lambda c: matvec_flat(c, x), (mv_l,), (dmv,))
        # On the arrays (a hijax one through its own `-`), as `b` and
        # `matvec(x)` have the same arrays.
        rhs = [u - v for u, v in zip(db, dmv_x, strict=True)]
        return x, solve_flat(s_l, rhs)

    out = implicit(mv_leaves, s_leaves, b_leaves)
    return jtu.tree_unflatten(x_trees[-1], out)


@register(jax.lax.linear_solve_p)
def linear_solve_quax(*args: Any, const_lengths: Any, jaxprs: Any) -> Any:
    """Quax handler for `lax.custom_linear_solve` (and so `jnp.linalg.solve`).

    Quaxifies the four functions (`matvec`, `vecmat`, `solve`,
    `transpose_solve`) and binds `custom_linear_solve` again with them, so its
    implicit derivative is kept. `solve` is traced on `b` to find the type of
    `x`, the others on `x` or `b` as they take them.

    JAX takes `x` to have `b`'s types (the same vector space), so this needs
    the solution's arrays to have `b`'s shapes and dtypes; a `Value`'s static
    metadata may differ (units, say). Otherwise, if a function's output does
    not match, or if any operand is a hijax value (which JAX's
    `custom_linear_solve` cannot type under `jit`), the quaxified `solve` is
    called directly: the same values, differentiated through the solver itself.
    """
    ends = list(itertools.accumulate(const_lengths, initial=0))
    mv_c, vm_c, s_c, ts_c = (list(args[a:b]) for a, b in itertools.pairwise(ends))
    b = list(args[ends[-1] :])

    def inline() -> Any:
        return _implicit_solve(jaxprs.matvec, jaxprs.solve, mv_c, s_c, b)

    if any(hi_aval(x) is not None for x in jtu.tree_leaves(args)):
        # JAX's `custom_linear_solve` cannot type a hijax operand under `jit`
        # (its abstract evaluation calls `ShapedArray.update` on every `b`).
        return inline()
    # Every function must map into `b`'s vector space. `b` holds no hijax array
    # here, so this also sends a solution that became hijax down `inline`.
    b_avals = _leaf_avals(b)
    s_jaxpr, s_args, x = _quaxify_jaxpr(jaxprs.solve, s_c, b)
    if _leaf_avals(x) != b_avals:
        return inline()
    mv_jaxpr, mv_args, mv_out = _quaxify_jaxpr(jaxprs.matvec, mv_c, x)
    if _leaf_avals(mv_out) != b_avals:
        return inline()
    if jaxprs.transpose_solve is None:
        vm_jaxpr, vm_args, ts_jaxpr, ts_args = None, [], None, []
    else:
        vm_jaxpr, vm_args, vm_out = _quaxify_jaxpr(jaxprs.vecmat, vm_c, b)
        ts_jaxpr, ts_args, ts_out = _quaxify_jaxpr(jaxprs.transpose_solve, ts_c, x)
        if not (_leaf_avals(vm_out) == _leaf_avals(ts_out) == b_avals):
            return inline()

    tuple_cls = type(const_lengths)
    out_leaves = jax.lax.linear_solve_p.bind(
        *mv_args,
        *vm_args,
        *s_args,
        *ts_args,
        *jtu.tree_leaves(b),
        const_lengths=tuple_cls(len(mv_args), len(vm_args), len(s_args), len(ts_args)),
        jaxprs=tuple_cls(mv_jaxpr, vm_jaxpr, s_jaxpr, ts_jaxpr),
    )
    return jtu.tree_unflatten(jtu.tree_structure(list(x)), out_leaves)


_bind_dense_directly(jax.lax.linear_solve_p, linear_solve_quax)


# ---------------------------------------------------------------------------
# `jax.custom_batching.custom_vmap`
# ---------------------------------------------------------------------------


@register(custom_vmap_p)
def custom_vmap_quax(
    *args: Any, call: Any, rule: Any, in_tree: Any, out_tree: Any
) -> Any:
    """Quax handler for `custom_vmap_call`, which a `custom_vmap` function binds.

    Builds the same `custom_vmap` function one level down, over the arrays of
    each `Value`: its body is the quaxified original, and its batching rule
    rebuilds the `Value`s, marks one batched if any of its arrays is (and
    broadcasts its other arrays along the batch axis), runs the
    original rule under `quaxify`, and marks each output array batched as its
    `Value` is. So `jax.vmap` outside `quaxify` still uses the custom rule.
    """
    del out_tree
    leaves, values_tree = jtu.tree_flatten(list(args))
    counts = [len(jtu.tree_leaves(a)) for a in args]
    out_trees: list[Any] = []

    def body(*flat: Any) -> list[Any]:
        values = jtu.tree_unflatten(values_tree, flat)
        out = _Quaxify(core.jaxpr_as_fun(call), True)(*values)
        out_leaves, tree = jtu.tree_flatten(list(out))
        out_trees.append(tree)
        return out_leaves

    def batch_rule(axis_size: int, in_batched: list[bool], *flat: Any) -> Any:
        # A `Value` is batched if any of its arrays is; its other arrays are
        # then broadcast along the batch axis, so that all of them carry it.
        flat_list, flags, i = list(flat), [], 0
        for n in counts:
            batched = any(in_batched[i : i + n])
            flags.append(batched)
            for j in range(i, i + n):
                if batched and not in_batched[j]:
                    x = flat_list[j]
                    flat_list[j] = jnp.broadcast_to(x, (axis_size, *jnp.shape(x)))
            i += n
        values = jtu.tree_unflatten(values_tree, flat_list)
        all_batched = jtu.tree_unflatten(in_tree, flags)

        def run(*vals: Any) -> Any:
            return rule(
                axis_size, list(all_batched), *jtu.tree_unflatten(in_tree, vals)
            )

        out, out_batched = _Quaxify(run, True)(*values)
        out_leaves, leaf_flags = [], []
        for v, b in zip(
            jtu.tree_leaves(out, is_leaf=_is_value),
            jtu.tree_leaves(out_batched),
            strict=True,
        ):
            v_leaves = jtu.tree_leaves(v)
            out_leaves += v_leaves
            leaf_flags += [b] * len(v_leaves)
        return out_leaves, leaf_flags

    if any(hi_aval(x) is not None for x in leaves):
        # JAX's batching rule for `custom_vmap` moves an integer batch axis,
        # which a hijax value does not have.
        from .experimental.hijax import _custom_vmap_call  # noqa: PLC0415

        out_leaves = _custom_vmap_call(body, batch_rule, leaves)
    else:
        fn = jax.custom_batching.custom_vmap(body)
        fn.def_vmap(batch_rule)
        out_leaves = fn(*leaves)
    return jtu.tree_unflatten(out_trees[-1], out_leaves)


_bind_dense_directly(custom_vmap_p, custom_vmap_quax)


# ---------------------------------------------------------------------------
# Callbacks: `jax.debug.print`, `jax.debug.callback`, `pure_callback`, `io_callback`
# ---------------------------------------------------------------------------


def _host_operands(args: Sequence[Any], /) -> list[Any]:
    """`args` as a callback hands them to the host, one tree per operand.

    Flattened, the trees give the arrays to pass to JAX; unflattened on the host
    they give back each operand: a `Value` with its arrays now on the host, and a
    hijax array built again by its type's `raise_val` from its plain arrays.
    """

    if not any(hi_aval(x) is not None for x in jtu.tree_leaves(args)):
        return list(args)
    # Lazy: the hijax module needs a newer JAX than quax does, so it is only
    # imported once a hijax operand shows that this JAX has it.
    from .experimental.hijax import _for_host  # noqa: PLC0415

    def leaf(x: Any) -> Any:
        return x if hi_aval(x) is None else _for_host(x)

    return [jtu.tree_map(leaf, a) for a in args]


@dataclasses.dataclass(frozen=True, slots=True, weakref_slot=True)
class _HostCallback:
    """`callback`, called with its operands rebuilt from their flat arrays.

    Equal for an equal `callback` and `tree`, because it is a primitive's
    parameter: JAX caches an eagerly bound primitive by its parameters, and a
    new closure on every call would compile the callback again each time.
    """

    callback: Any
    tree: Any

    def __call__(self, *host: Any) -> Any:
        return self.callback(*jtu.tree_unflatten(self.tree, host))


def _callback_rule(primitive: jexc.Primitive, /) -> Any:
    def rule(*args: Value | ArrayLike, callback: Any, **params: Any) -> Any:
        flat, tree = jtu.tree_flatten(_host_operands(args))
        return primitive.bind(*flat, callback=_HostCallback(callback, tree), **params)

    rule.__name__ = rule.__qualname__ = f"{primitive.name}_quax"
    rule.__doc__ = f"""`{primitive.name}` on `Value`s: the callback sees each as itself.

    The callback gets each operand as it was passed, a `Value` (with its arrays
    on the host) rather than the dense array it used to be materialised to,
    which a type that refuses to materialise (`LoraArray`, a `HiValue`) refused.
    Its results, if any, are the plain arrays it declares: a `Value` given as
    the result shape is flattened to its arrays, like any other pytree.
    """
    return rule


for _prim in (debug_callback_p, pure_callback_p, io_callback_p):
    _bind_dense_directly(_prim, register(_prim)(_callback_rule(_prim)))


@register(debug_print_p)
def debug_print_quax(*args: Value | ArrayLike, in_tree: Any, **params: Any) -> Any:
    """`jax.debug.print` on `Value`s: each is formatted as itself, on the host."""
    host = _host_operands(args)
    flat = jtu.tree_leaves(host)
    host_tree = jtu.tree_structure(jtu.tree_unflatten(in_tree, host))
    return debug_print_p.bind(*flat, in_tree=host_tree, **params)


_bind_dense_directly(debug_print_p, debug_print_quax)


def _resolve(
    fn: DispatchableFunction, in_tree: Any, static: Any, operands: Sequence[Any]
) -> "Callable[..., Any] | None":
    """A quax rule for this call of `fn`, as a function of its operands; or `None`.

    For `jvp(base)` and `transpose(jvp(base))` (bound by the primitive's JVP and
    transpose rules) this is the tangent map, or its transpose, of the rule for
    `base`, so that derivatives inside `quaxify` follow the rule.
    """
    if isinstance(fn, (JVPFunction, TransposeFunction)):
        jvp_fn = fn if isinstance(fn, JVPFunction) else fn.jvp_fn
        n = len(jvp_fn.zeros)
        base = _resolve(
            jvp_fn.base, jvp_fn.base_in_tree, jvp_fn.base_static, operands[:n]
        )
        if base is None:
            return None

        def flat_base(*ops: Any) -> list[Any]:
            return jtu.tree_leaves(base(*ops), is_leaf=_is_value)

        if isinstance(fn, JVPFunction):
            return lambda *ops: fn.tangents(flat_base, ops)
        return lambda *ops: fn.transpose(flat_base, ops)

    if (rule := _rules.get(fn)) is None:
        return None
    try:
        method, _ = rule.resolve_method(rebuild(in_tree, static, operands))
    except plum.NotFoundLookupError:
        return None
    return lambda *ops: method(*rebuild(in_tree, static, ops))


@register(dispatch_call_p)
def dispatch_call_quax(
    *operands: ArrayValue | ArrayLike,
    fn: DispatchableFunction,
    in_tree: Any,
    static: tuple[tuple[int, Any], ...],
    batch_axes: tuple[tuple[Any, Any], ...],
) -> list[Any]:
    """Dispatch a whole [`quax.dispatchable`][] function on its argument types.

    Rules are per-example; `batch_axes` records the `vmap`s between `quaxify` and
    the call (see `_dispatchable.py`), which are applied here to the rule -- but
    only when every value can be vmapped leaf-wise (`Value.batch_leaves`).
    """
    params = dict(fn=fn, in_tree=in_tree, static=static, batch_axes=batch_axes)
    values = [x for x in operands if _is_value(x)]
    if not values:
        return dispatch_call_p.bind(*operands, **params)

    impl = None
    if not batch_axes or all(type(x).batch_leaves for x in values):
        impl = _resolve(fn, in_tree, static, operands)
    if impl is None:  # No usable rule: run the body under Quax.
        body = vmapped(flat_body(fn, in_tree, static), batch_axes)
        return _Quaxify(body, True)(*operands)

    trees: list[Any] = []

    def per_example(*ops: Any) -> list[Any]:
        leaves, tree = jtu.tree_flatten(impl(*ops), is_leaf=_is_value)
        trees.append(tree)
        return leaves

    out = vmapped(per_example, batch_axes)(*operands)

    avals = tuple(type(x).aval(x) if _is_value(x) else typeof(x) for x in operands)
    expected_tree, expected_avals = out_info(fn, in_tree, static, batch_axes, avals)
    name = getattr(fn, "__name__", repr(fn))
    if trees[0] != expected_tree:
        raise ValueError(
            f"quax rule for {name!r} returned an output with structure {trees[0]}; "
            f"expected {expected_tree}."
        )
    for i, (x, expected) in enumerate(zip(out, expected_avals, strict=True)):
        got: Any = type(x).aval(x) if _is_value(x) else typeof(x)
        if (got.shape, got.dtype) != (expected.shape, expected.dtype):
            raise ValueError(
                f"quax rule for {name!r} returned output leaf {i} with shape "
                f"{got.shape} and dtype {got.dtype}; expected {expected.shape} "
                f"and {expected.dtype}."
            )
    return out
