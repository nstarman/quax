"""Quax's primitive handlers, and their caches for quaxified jaxprs."""

__all__ = ()

import weakref
from collections.abc import Sequence
from typing import Any, Final

import jax
import jax._src.core as core
import jax.extend.core as jexc
import jax.tree_util as jtu
from jax._src.callback import io_callback_p, pure_callback_p
from jax._src.debugging import debug_callback_p, debug_print_p
from jaxtyping import ArrayLike

from ._compat import (
    ClosedJaxpr,
    is_early_inline,
    jit_p,
    scan_bind_params,
    typeof,
    unpack_scan_args,
)
from ._dispatch import register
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
        return _Quaxify(jexc.jaxpr_as_fun(jaxpr), True, dynamic=False)(*args)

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
            fn = _Quaxify(jexc.jaxpr_as_fun(_ref()), True, dynamic=False)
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
    """
    return tuple(typeof(x) for x in leaves)


# One retrace settles a wrapper change; anything still moving after that is not
# a structure a single traced body can represent.
_MAX_CARRY_RETRACES: Final = 3

_SHARP_BITS_URL: Final = "https://nstarman.github.io/quax/sharp-bits/"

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


def _settle_carry(
    trace: Any, carry: Sequence[Any], primitive: str, *, promote: bool
) -> Any:
    """Trace a loop body until its carry's structure stops changing.

    `trace(carry)` returns `make_jaxpr(..., return_shape=True)` of the body, whose
    outputs start with the carry. Returns that last trace and the settled carry.
    A slot that is plain but comes back a `Value` is retraced as it only if
    `promote`: `scan` keeps it plain, matching how it binds the initial carry.
    """
    carry = tuple(carry)
    for _ in range(_MAX_CARRY_RETRACES):
        result = trace(carry)
        out_carry = tuple(result[1][: len(carry)])
        _check_carry_stable(carry, out_carry, primitive)
        if not promote:
            out_carry = tuple(
                c if _is_value(o) else o for c, o in zip(carry, out_carry, strict=True)
            )
        if jtu.tree_structure(carry) == jtu.tree_structure(out_carry):
            return result, carry
        carry = out_carry
    msg = _CARRY_DID_NOT_SETTLE.format(
        primitive=primitive, retraces=_MAX_CARRY_RETRACES
    )
    raise TypeError(msg)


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

        (quax_body_jaxpr, _), vals = _settle_carry(
            trace, init_vals, "lax.while_loop", promote=True
        )
        slots = _materialised_slots(init_vals, vals)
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
        )
        _while_quax_cache[key] = entry
    else:
        _, _, quax_cond_jaxpr, quax_body_jaxpr, out_treedef, slots = entry

    if any(slots):
        init_val_leaves = jtu.tree_leaves(_materialise_slots(init_vals, slots))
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


_sentinel = object()


@register(jax.lax.cond_p)
def cond_quax(
    index: ArrayLike,
    *args: ArrayValue | ArrayLike,
    branches: tuple[ClosedJaxpr, ...],
    linear: tuple[bool, ...] | object = _sentinel,
    branches_platforms: tuple[str, ...] | object = _sentinel,
) -> Any:
    flat_args, in_tree = jtu.tree_flatten(args)

    out_trees: list[Any] = []

    def _make_quax_branch(jaxpr: ClosedJaxpr, /) -> ClosedJaxpr:
        def flat_quax_call(flat_args: list[Any]) -> list[Any]:
            _args = jtu.tree_unflatten(in_tree, flat_args)
            flat_out, out_tree = jtu.tree_flatten(
                quaxify(jexc.jaxpr_as_fun(jaxpr))(*_args)
            )
            out_trees.append(out_tree)
            return flat_out

        return jax.make_jaxpr(flat_quax_call)(flat_args)

    quax_branches = tuple(_make_quax_branch(j) for j in branches)

    if any(t != out_trees[0] for t in out_trees[1:]):
        raise TypeError("all branches output must have the same pytree.")

    kwargs = {"linear": linear} if linear is not _sentinel else {}
    if branches_platforms is not _sentinel:
        kwargs["branches_platforms"] = branches_platforms

    out_val = jax.lax.cond_p.bind(index, *flat_args, branches=quax_branches, **kwargs)
    return jtu.tree_unflatten(out_trees[0], out_val)


# Cache for scan_quax: (id(jaxpr), consts_treedef, carry_treedef, xs_treedef,
#   consts and carry leaf types, xs per-step types)
#   -> (jaxpr_wref, quax_jaxpr, out_treedef, materialised slots)
# entry[0] is a weakref; the finalizer evicts the entry when the jaxpr is
# collected, preventing unbounded growth.
_scan_quax_cache: dict[tuple, tuple] = {}


def _scan_step_type(x: Any) -> Any:
    """The type of one step of the scanned-over input `x`: the body's view of it.

    A `ShapeDtypeStruct` of its shape without the leading axis.
    """
    return jax.ShapeDtypeStruct(x.shape[1:], x.dtype)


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

    steps = [_scan_step_type(x) for x in xs_flat]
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
        xs_slices = list(steps)
        xs_step = jtu.tree_unflatten(x_tree, xs_slices)
        quax_fn = quaxify(core.jaxpr_as_fun(jaxpr))

        def trace(carry: tuple[Any, ...]) -> Any:
            return jax.make_jaxpr(_as_function(quax_fn), return_shape=True)(
                *consts, *carry, *xs_step
            )

        (quax_jaxpr, out_shape), settled = _settle_carry(
            trace, carry, "lax.scan", promote=False
        )
        slots = _materialised_slots(carry, settled)
        out_tree = jtu.tree_structure(out_shape)
        entry = (
            weakref.ref(jaxpr, _make_cache_finalizer(_scan_quax_cache, key)),
            quax_jaxpr,
            out_tree,
            slots,
        )
        _scan_quax_cache[key] = entry
    else:
        _, quax_jaxpr, out_tree, slots = entry

    if any(slots):
        carry_flat = jtu.tree_leaves(_materialise_slots(carry, slots))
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


# ---------------------------------------------------------------------------
# Callbacks: `jax.debug.print`, `jax.debug.callback`, `pure_callback`, `io_callback`
# ---------------------------------------------------------------------------


class _HostCallback:
    """`callback`, called with its operands rebuilt from their flat arrays.

    Equal for an equal `callback` and `tree`, because it is a primitive's
    parameter: JAX caches an eagerly bound primitive by its parameters, and a
    new closure on every call would compile the callback again each time.
    """

    __slots__ = ("__weakref__", "callback", "tree")

    def __init__(self, callback: Any, tree: Any) -> None:
        self.callback = callback
        self.tree = tree

    def __call__(self, *host: Any) -> Any:
        return self.callback(*jtu.tree_unflatten(self.tree, host))

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is _HostCallback
            and self.callback == other.callback
            and self.tree == other.tree
        )

    def __hash__(self) -> int:
        return hash((self.callback, self.tree))


def _callback_rule(primitive: jexc.Primitive, /) -> Any:
    def rule(*args: Value | ArrayLike, callback: Any, **params: Any) -> Any:
        if not any(_is_value(a) for a in args):
            return primitive.bind(*args, callback=callback, **params)
        flat, tree = jtu.tree_flatten(list(args))
        return primitive.bind(*flat, callback=_HostCallback(callback, tree), **params)

    rule.__name__ = rule.__qualname__ = f"{primitive.name}_quax"
    rule.__doc__ = f"""`{primitive.name}` on `Value`s: the callback sees each as itself.

    The callback gets each operand as it was passed, a `Value` (with its arrays
    on the host) rather than the dense array it used to be materialised to,
    which a type that refuses to materialise (`LoraArray`) refused. Its results,
    if any, are the plain arrays it declares: a `Value` given as the result
    shape is flattened to its arrays, like any other pytree.
    """
    return rule


for _prim in (debug_callback_p, pure_callback_p, io_callback_p):
    register(_prim)(_callback_rule(_prim))
del _prim


@register(debug_print_p)
def debug_print_quax(
    *args: Value | ArrayLike, in_tree: Any, **params: Any
) -> Sequence[Any]:
    """`jax.debug.print` on `Value`s: each is formatted as itself, on the host."""
    if not any(_is_value(a) for a in args):
        return debug_print_p.bind(*args, in_tree=in_tree, **params)
    flat = jtu.tree_leaves(list(args))
    host_tree = jtu.tree_structure(jtu.tree_unflatten(in_tree, args))
    return debug_print_p.bind(*flat, in_tree=host_tree, **params)
