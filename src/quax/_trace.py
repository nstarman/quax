import functools as ft
import itertools as it
from collections.abc import Sequence
from typing import Any, Final, overload

import equinox as eqx
import jax
import jax._src.core as core
import jax._src.interpreters.partial_eval as pe
import jax.extend.core as jexc
import jax.extend.linear_util as lu
import jax.numpy as jnp
import jax.tree_util as jtu
import plum
from jax._src import ad_util, api_util
from jax._src.custom_derivatives import custom_jvp_call_p
from jax.custom_derivatives import SymbolicZero as SZ
from jax.interpreters.ad import Zero
from jax.sharding import PartitionSpec

from ._compat import (
    call_hi_primitive_p,
    custom_jvp3_enabled,
    CustomJVPTraced,
    flat_tree,
    hi_aval,
    JAX_GE_0_9_2,
    JAX_GE_0_11_0,
    manual_axes,
    to_ct_aval,
    typeof,
    varying_axes,
    with_varying,
)
from ._dispatch import (
    _bind_when_dense,
    _default_process,
    _dispatch_cache,
    _DISPATCH_MISS,
    _rules,
    _wrap_if_array,
)
from ._values import _dense, _DenseArrayValue, _is_value, T, Value


_PY_SCALARS: Final = (bool, int, float, complex)


class _QuaxTracer(core.Tracer):
    __slots__ = ("value", "_cached_aval")

    def __init__(self, trace: "_QuaxTrace", value: Value) -> None:
        assert _is_value(value)
        self._trace = trace
        self.value = value

        # Cache aval() once at construction rather than recomputing on every
        # access. aval() is pure by contract (Value is an eqx.Module — fields
        # are frozen after __init__; any Python/static metadata that determines
        # the resulting shape/dtype must itself be static/immutable; all
        # JAX/equinox transforms return new objects). aval() may still be
        # derived from dynamic jax.Array fields.
        #
        # Call aval unbound (via the type) rather than `value.aval()`: for user
        # Value types the latter goes through equinox's Module.__getattribute__,
        # which wraps the method in a fresh BoundMethod (itself a Module
        # allocation, ~20 µs) so that jax.jit(value.method) works. That wrapping
        # is pure overhead here — this aval is consumed immediately and never
        # handed to jax.jit. _DenseArrayValue already bypasses __getattribute__.
        self._cached_aval: core.AbstractValue
        if type(value) is _DenseArrayValue:
            # Fast path: no user code, no primitives bound, so no need to pay
            # for the trace-context manager below.
            self._cached_aval = _DenseArrayValue.aval(value)
        else:
            # `aval()` is user code and may bind JAX primitives (see
            # `StopGradArray` in tests/unit/test_aval_binds_primitive.py).
            # Tracers are constructed while the current trace has been taken --
            # inside `core.take_current_trace()`, or inside `Primitive.bind`
            # while it dispatches to `process_primitive` -- and JAX >=0.11
            # leaves the current trace as `None` there (it used to be
            # `eval_trace`), so binding anything would fail. Evaluate the aval
            # under the parent trace, which is where the value's leaves live.
            with core.set_current_trace(trace.parent_trace):
                self._cached_aval = type(value).aval(value)
            if manual_axes():
                self._cached_aval = _with_leaf_varying(self._cached_aval, value)

    @property
    def aval(self) -> core.AbstractValue:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self._cached_aval

    def full_lower(self) -> "core.Tracer | _QuaxTracer":  # pyright: ignore[reportIncompatibleVariableOverride]
        return (
            core.full_lower(self.value.array)  # pyright: ignore[reportAttributeAccessIssue]
            if type(self.value) is _DenseArrayValue
            else self
        )


class _QuaxTrace(
    core.Trace if JAX_GE_0_9_2 else core.Trace[_QuaxTracer],  # pyright: ignore[reportGeneralTypeIssues, reportInvalidTypeArguments]
):
    __slots__ = ("tag", "parent_trace", "hi_prims")

    def __init__(self, parent_trace: core.Trace | None, tag: core.TraceTag) -> None:
        self.tag = tag
        self.parent_trace = parent_trace
        super().__init__()
        # With `jax_custom_jvp3` on, have `bind` hand hijax primitives to
        # `process_primitive` instead of lowering them first, so that a
        # `custom_jvp` call arrives intact. `_process_hi_primitive` lowers every
        # other hi primitive itself, as `bind` would have done.
        self.hi_prims = custom_jvp3_enabled()
        if self.hi_prims:
            self.requires_low = False

    def to_value(self, val: Any) -> Any:
        if isinstance(val, _QuaxTracer) and val._trace.tag is self.tag:  # type: ignore[attr-defined]
            return val.value
        return _dense(val)

    # ===========================================
    # Override methods from jax.core.Trace

    def process_primitive(
        self, primitive: jexc.Primitive, tracers: Sequence[Any], params: dict[str, Any]
    ) -> Any:
        """Processes a primitive with the given tracers and parameters.

        This is the main entry point for processing primitives in JAX. It is
        called when a primitive is encountered during the evaluation of a JAX
        expression.

        **Arguments:**
        - `primitive`: The primitive to be processed.
        - `tracers`: A sequence of tracers that represent the inputs to the
          primitive.
        - `params`: A dictionary of parameters for the primitive.

        **Returns:**
        A ``_QuaxTracer`` (or list thereof) representing the result of
        processing the primitive. A lowered hijax primitive (see
        `_process_hi_primitive`) may instead return hi values, as `bind` does.

        """
        if (
            self.hi_prims
            and primitive not in _rules
            and primitive.is_high(
                *(t.aval if isinstance(t, core.Tracer) else typeof(t) for t in tracers),
                **params,
            )
        ):
            return self._process_hi_primitive(primitive, tracers, params)

        # ── O1: fast path for all-dense inputs with no registered rule ──────
        # When every input is one of *our* _QuaxTracer wrappers around a plain
        # JAX array (_DenseArrayValue) and there is no registered quax rule for
        # this primitive, skip the entire dispatch stack and delegate directly
        # to the parent trace.  This avoids per-call allocations of
        # _DenseArrayValue objects, the plum lookup, _default_process, and the
        # materialise loop — the common case when quaxify wraps pure-JAX code.
        if primitive not in _rules or primitive in _bind_when_dense:
            tag = self.tag
            arrays: list[Any] = []
            for t in tracers:
                if not (isinstance(t, _QuaxTracer) and t._trace.tag is tag):  # type: ignore[attr-defined]
                    break
                v = t.value
                # `type() is` rather than `isinstance`: _DenseArrayValue is
                # internal and never subclassed, and it inherits an ABC metaclass,
                # so `isinstance` would pay for ABCMeta.__instancecheck__ on every
                # input of every primitive. This is the hottest predicate in O1.
                if type(v) is not _DenseArrayValue:
                    break
                arrays.append(v.array)
            else:
                # All inputs were our dense tracers
                with core.set_current_trace(self.parent_trace):
                    out = primitive.bind(*arrays, **params)
                if primitive.multiple_results:
                    return [_QuaxTracer(self, _dense(x)) for x in out]  # pyright: ignore[reportGeneralTypeIssues]
                return _QuaxTracer(self, _dense(out))  # pyright: ignore[reportArgumentType]

        # ── full dispatch path ───────────────────────────────────────────────
        # Parse the tracers into values, unpacking any _DenseArrayValues.
        values = tuple(
            (x.array if type(x := self.to_value(t)) is _DenseArrayValue else x)
            for t in tracers
        )

        # ── O2: cache resolved dispatch method per (primitive, arg-types) ───
        # plum's resolve_method performs MRO inspection on every call; cache
        # the result so repeated invocations with the same type signature pay
        # the lookup cost only once. Primitives with an unfaithful rule are never
        # cached, so they always resolve per value below.
        cache_key = (primitive, tuple(type(v) for v in values))
        cached = _dispatch_cache.get(cache_key)

        with core.set_current_trace(self.parent_trace):
            if cached is _DISPATCH_MISS:
                out = _default_process(primitive, values, params)
            elif cached is not None:
                out = cached(*values, **params)
            elif (rule := _rules.get(primitive)) is None:
                # First time seeing this (primitive, types) combination.
                _dispatch_cache[cache_key] = _DISPATCH_MISS
                out = _default_process(primitive, values, params)
            else:
                # Like plum, cache by type only if every registered signature is
                # faithful: an unfaithful type's `isinstance` depends on the
                # value, so another value of the same type may resolve elsewhere.
                try:
                    method, _ = rule.resolve_method(values)
                except plum.NotFoundLookupError:
                    if rule._resolver.is_faithful:
                        _dispatch_cache[cache_key] = _DISPATCH_MISS
                    out = _default_process(primitive, values, params)
                else:
                    if rule._resolver.is_faithful:
                        _dispatch_cache[cache_key] = method
                    out = method(*values, **params)

        # Post-process the output
        if primitive.multiple_results:
            return [_QuaxTracer(self, _wrap_if_array(x)) for x in out]  # pyright: ignore[reportGeneralTypeIssues]
        return _QuaxTracer(self, _wrap_if_array(out))  # pyright: ignore[reportArgumentType]

    def stage_value(self, val: Any) -> Any:
        """Lifts a value into this trace.

        Behavior:

        - If `val` is a JAX `SymbolicZero` (SZ), return it unchanged.
        - If `val` is a sequence (but not bytes/str), lift each element
          and return a list of tracers.
        - Otherwise wrap array-likes into `_DenseArrayValue` via
          `_wrap_if_array` and return a single `_QuaxTracer`.

        This mirrors the semantic intent of JAX's Trace.stage_value: create
        tracers for concrete values without emitting an identity primitive.
        """
        # Preserve JAX's SymbolicZero sentinel as-is so callers that check
        # `type(x) is SZ` continue to work.
        if type(val) is SZ:
            return val

        # Treat sequences (lists/tuples) as multiple staged values.
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            return [_QuaxTracer(self, _wrap_if_array(v)) for v in val]

        # Default: wrap arrays into a Value and return a tracer.
        return _QuaxTracer(self, _wrap_if_array(val))

    def process_custom_jvp_call(
        self, primitive, fun, jvp, tracers, *, symbolic_zeros
    ) -> "list[_QuaxTracer]":
        # Each `t.value` will be some `Value`, and thus a PyTree. Here we
        # flatten the `Value`-ness away.
        in_leaves, in_treedef = jtu.tree_flatten([self.to_value(t) for t in tracers])
        fun, out_treedef1 = _custom_jvp_fun_wrap(fun, self.tag, in_treedef)
        jvp, out_treedef2 = _custom_jvp_jvp_wrap(jvp, self.tag, in_treedef)
        if JAX_GE_0_9_2:
            # JAX 0.9.2 (https://github.com/jax-ml/jax/pull/35730) passes the
            # subfunctions as a param, and the input avals before the params.
            avals = tuple(x.aval if type(x) is SZ else typeof(x) for x in in_leaves)
            params = dict(subfuns=(fun, jvp), symbolic_zeros=symbolic_zeros)
            out_leaves = primitive.bind_with_trace(
                self.parent_trace, tuple(in_leaves), avals, params
            )
        else:
            out_leaves = primitive.bind_with_trace(
                self.parent_trace,
                (fun, jvp, *in_leaves),
                dict(symbolic_zeros=symbolic_zeros),
            )
        _, out_treedef = lu.merge_linear_aux(out_treedef1, out_treedef2)
        out_values = jtu.tree_unflatten(out_treedef, out_leaves)
        return [_QuaxTracer(self, x) for x in out_values]

    def process_custom_vjp_call(
        self, primitive, fun, fwd, bwd, tracers, *, out_trees, symbolic_zeros
    ) -> "list[_QuaxTracer]":
        # Each `t.value` is a `Value`, and thus a PyTree; flatten the
        # `Value`-ness away and re-bind the primitive over the leaves.
        in_values = [self.to_value(t) for t in tracers]
        in_leaves, in_treedef = jtu.tree_flatten(in_values)
        in_leaf_avals = tuple(typeof(x) for x in in_leaves)

        fun, fun_aux = _custom_vjp_fun_wrap(fun, self.tag, in_treedef)
        fwd, fwd_aux = _custom_vjp_fwd_wrap(fwd, self.tag, in_treedef, out_trees)
        bwd = _custom_vjp_bwd_wrap(bwd, self.tag, in_treedef, in_leaf_avals, fwd_aux)

        def quax_out_trees():
            # Downstream only reads leaf counts and the forwarding list. Our
            # `fwd` returns every residual explicitly, so nothing is forwarded.
            out_treedef, res_treedef = fwd_aux()
            return out_treedef, res_treedef, [None] * res_treedef.num_leaves

        if JAX_GE_0_9_2:
            params = dict(
                subfuns=(fun, fwd, bwd),
                out_trees=quax_out_trees,
                symbolic_zeros=symbolic_zeros,
            )
            out_leaves = primitive.bind_with_trace(
                self.parent_trace, tuple(in_leaves), in_leaf_avals, params
            )
        else:
            out_leaves = primitive.bind_with_trace(
                self.parent_trace,
                (fun, fwd, bwd, *in_leaves),
                dict(out_trees=quax_out_trees, symbolic_zeros=symbolic_zeros),
            )

        # Either the primal or the fwd rule ran, depending on the parent trace.
        fst, aux = lu.merge_linear_aux(fun_aux, fwd_aux)
        out_treedef = aux if fst else aux[0]
        out_values = jtu.tree_unflatten(out_treedef, out_leaves)
        return [_QuaxTracer(self, x) for x in out_values]

    def process_shard_map(
        self, primitive: Any, fun: Any, tracers: Sequence[Any], **params: Any
    ) -> Any:
        """`jax.shard_map` inside `quaxify`: map each `Value` by its arrays.

        A `Value` is one operand to `shard_map` but several arrays to JAX, so each
        array gets the `Value`'s spec, and the body is run on the `Value`s rebuilt
        from the per-device arrays. That is only right when every array is laid
        out like the `Value` itself, which `_leaf_specs` checks.
        """
        if flat_tree is None:  # pragma: no cover -- needs an old JAX to reach
            msg = "`jax.shard_map` inside `quaxify` needs JAX 0.9.2 or newer."
            raise NotImplementedError(msg)
        mesh = params["mesh"]
        in_values = [self.to_value(t) for t in tracers]
        in_leaves, in_tree = jtu.tree_flatten(in_values)
        in_leaf_specs = _leaf_specs(in_values, params["in_specs"], mesh, "an input")
        tag = self.tag
        out_info: list[Any] = []

        def fun_quax(*leaves: Any) -> Any:
            values = jtu.tree_unflatten(in_tree, leaves)
            with core.take_current_trace() as parent_trace:
                trace = _QuaxTrace(parent_trace, tag)
                in_tracers = [_QuaxTracer(trace, v) for v in values]
                with core.set_current_trace(trace):
                    ans, out_specs = fun(*in_tracers).unpack_aux()
                    out_values = _flat_tree_vals(ans.map(trace.to_value))
                del trace, in_tracers
            _check_body_values(ans, out_specs)
            out_leaves, out_tree = jtu.tree_flatten(out_values)
            out_leaf_specs = _leaf_specs(out_values, out_specs, mesh, "an output")
            out_info.append((ans.map(lambda _: None), out_tree))
            return flat_tree(tuple(out_leaves)).with_aux(tuple(out_leaf_specs))

        new_params = dict(params, in_specs=tuple(in_leaf_specs))
        # The body's argument and result names are per `Value`; JAX now sees
        # one per array, so drop the names rather than misattribute them.
        if (debug_info := params.get("debug_info")) is not None:
            new_params["debug_info"] = debug_info.with_unknown_names()

        def bind(*leaves: Any) -> list[Any]:
            out = primitive.bind(*leaves, subfuns=(fun_quax,), **new_params)
            return _flat_tree_vals(out)

        if not isinstance(self.parent_trace, pe.DynamicJaxprTrace) and any(
            hi_aval(x) is not None for x in in_leaves
        ):
            # JAX's eager `shard_map` cannot take a hijax value (it reads a
            # plain `PartitionSpec`'s `partitions` off a hijax spec, and passes
            # the hijax type to primitives that refuse it), while under `jit` it
            # can. So stage this one `shard_map` out, as JAX's eager path does
            # for plain arrays anyway.
            bind = jax.jit(bind)
        with core.set_current_trace(self.parent_trace):
            out_vals = bind(*in_leaves)
        template, out_tree = out_info[-1]
        out_values = iter(jtu.tree_unflatten(out_tree, out_vals))
        return template.map(lambda _: _QuaxTracer(self, next(out_values)))

    def _process_hi_primitive(
        self, primitive: jexc.Primitive, tracers: Sequence[Any], params: dict
    ) -> Any:
        """Handle a hijax primitive; only reached with `jax_custom_jvp3` on.

        That flag makes `jax.custom_jvp` bind `call_hi_primitive_p` with a
        `CustomJVPTraced`, which holds the body pre-traced to a jaxpr and the
        user's JVP rule. Unpack both and hand them to `process_custom_jvp_call`,
        exactly as a classic `custom_jvp_call` would arrive: the body's jaxpr is
        then evaluated under quax, and the JVP rule is used for differentiation.
        Any other hi primitive is lowered, as `bind` does when `requires_low`.
        """
        prim: Any = params.get("_prim")
        if primitive is not call_hi_primitive_p or type(prim) is not CustomJVPTraced:
            with core.set_current_trace(self):
                return primitive.to_lojax(*tracers, **params)

        in_tree, out_tree = prim.in_tree, prim.out_tree
        body = jexc.jaxpr_as_fun(prim.traced.jaxpr)

        def jvp(*primals_and_tangents):
            split = len(primals_and_tangents) // 2
            primals = in_tree.unflatten(primals_and_tangents[:split])
            tangents = in_tree.unflatten(primals_and_tangents[split:])
            out, out_dot = prim.jvp_rule(primals, tangents)
            # The rule turns symbolic-zero outputs into `ad_util.Zero`, which the
            # classic `custom_jvp_call` doesn't accept back.
            out_dot = map(ad_util.instantiate, out_tree.flatten_up_to(out_dot))
            return [*out_tree.flatten_up_to(out), *out_dot]

        args = tuple(tracers)
        fun = lu.wrap_init(
            body, debug_info=api_util.debug_info("custom_jvp fun", body, args, {})
        )
        jvp_fun = lu.wrap_init(
            jvp,
            debug_info=api_util.debug_info("custom_jvp jvp", jvp, args + args, {}),
        )
        return self.process_custom_jvp_call(
            custom_jvp_call_p,
            fun,
            jvp_fun,
            tracers,
            symbolic_zeros=prim.symbolic_zeros,
        )

    # TODO: add other process_* rules


def _with_leaf_varying(aval: Any, value: Value, /) -> Any:
    """`aval`, marked as varying over the manual axes any array of `value` does.

    Inside `shard_map`, JAX reads which mesh axes an operand varies over from its
    aval, and inserts `pvary` on the others so that they agree. A `Value`'s
    `aval()` is written without a mesh in mind, so the axes are read off its
    arrays instead; otherwise JAX would leave, say, a replicated scalar invariant
    beside a split `Value`, and the `Value`'s rule would multiply mismatched
    arrays.
    """
    axes = frozenset().union(
        *(varying_axes(typeof(x)) for x in jtu.tree_leaves(value) if _is_arraylike(x))
    )
    if not axes or axes <= varying_axes(aval):
        return aval
    return with_varying(aval, axes | varying_axes(aval))


def _is_arraylike(x: Any, /) -> bool:
    return eqx.is_array(x) or isinstance(x, core.Tracer) or hi_aval(x) is not None


def _flat_tree_vals(tree: Any, /) -> list[Any]:
    """The values of a JAX `FlatTree`, whose accessors differ between releases."""
    vals: list[Any] = []
    tree.map(vals.append)
    return vals


def _spec_axes(entry: Any, /) -> tuple[Any, ...]:
    """The mesh axis names in one entry of a `PartitionSpec`."""
    if entry is None:
        return ()
    return tuple(entry) if isinstance(entry, tuple) else (entry,)


def _splits(spec: Any, /) -> bool:
    """Whether `spec` is a `PartitionSpec` that splits along some mesh axis."""
    return isinstance(spec, PartitionSpec) and any(map(_spec_axes, spec))


def _local_shape(shape: tuple[int, ...], spec: Any, mesh: Any, /) -> tuple[int, ...]:
    """The per-device shape of an array of `shape` split by `spec` over `mesh`."""
    sizes = dict(mesh.shape)
    out = list(shape)
    for i, entry in enumerate(tuple(spec)[: len(shape)]):
        for name in _spec_axes(entry):
            out[i] //= sizes[name]
    return tuple(out)


def _check_layout(value: Any, spec: Any, where: str, /) -> None:
    """Refuse to split `value` by `spec` unless its arrays are laid out like it.

    Quax gives each array of a `Value` the `Value`'s spec, which is only right
    for an array of the `Value`'s own shape.
    """
    shape = tuple(value.aval().shape)
    for leaf in jtu.tree_leaves(value):
        if (leaf_shape := tuple(typeof(leaf).shape)) != shape:
            why = f"it holds an array of shape {leaf_shape}, not {shape}"
            raise NotImplementedError(
                _SHARD_MAP_LAYOUT.format(
                    where=where, cls=type(value).__name__, spec=spec, why=why
                )
            )


_SHARD_MAP_LAYOUT: Final = (
    "`jax.shard_map` inside `quaxify` cannot split {where} of type {cls} by "
    "{spec}: {why}. Quax gives each array of a `quax.Value` the `Value`'s spec, "
    "which is only right for an array laid out like the `Value` itself. Use a "
    "replicated spec (`P()`) for it, or call `quaxify` inside the `shard_map` body."
)


def _leaf_specs(values: Sequence[Any], specs: Any, mesh: Any, where: str) -> list[Any]:
    """One `shard_map` spec per array of `values`, from one spec per value.

    An array of a `Value`'s own shape takes the `Value`'s spec; any other array
    (a LoRA factor, say) can only be replicated, so the `Value`'s spec must be
    too. A `Value` whose shape is not its arrays' (`Zero` keeps its shape as a
    static field) would keep the global shape inside the body, so it too must be
    replicated. A hijax spec (`HiPspec`) is the hijax type's to interpret.
    """
    out: list[Any] = []
    for value, spec in zip(values, specs, strict=True):
        leaves = jtu.tree_leaves(value)
        if type(value) is not _DenseArrayValue and _splits(spec):
            shape = tuple(value.aval().shape)
            if not leaves and _local_shape(shape, spec, mesh) != shape:
                why = "it has no arrays, so its shape cannot follow the split"
                raise NotImplementedError(
                    _SHARD_MAP_LAYOUT.format(
                        where=where, cls=type(value).__name__, spec=spec, why=why
                    )
                )
            _check_layout(value, spec, where)
        out.extend([spec] * len(leaves))
    return out


def _check_body_values(ans: Any, specs: Any, /) -> None:
    """Check a `Value` the body built and returned, as `_leaf_specs` does inputs.

    JAX flattens the body's result before Quax sees it, so a `Value` made there
    (rather than one that came in) arrives as its arrays, each with the
    `Value`'s spec. A split one whose arrays are not laid out like itself would
    be put back together from mismatched pieces, so it is refused. One with no
    arrays (a `Zero`) leaves no spec to check: like any pytree's static fields,
    its shape stays the body's.
    """
    specs = list(specs)
    # Not `ans.tree`: under `jax.vmap` (JAX 0.12) the body's result also carries
    # the batched output axes as a static part, which `tree` counts as a leaf
    # but `map` skips. `unflatten` puts the static part back in both trees alike.
    nodes = jtu.tree_leaves(ans.unflatten(), is_leaf=_is_value)
    index = ans.update(range(len(_flat_tree_vals(ans)))).unflatten()
    for node, idx in zip(nodes, jtu.tree_leaves(index, is_leaf=_is_value), strict=True):
        if not _is_value(node) or not (positions := jtu.tree_leaves(idx)):
            continue
        if _splits(spec := specs[positions[0]]):
            _check_layout(node, spec, "an output")


class _held_trace:  # noqa: N801
    """Make a new `_QuaxTrace` current, for a block that spans a `yield`.

    Equivalent to `take_current_trace()` + `set_current_trace(_QuaxTrace(...))`, with
    one difference: nothing is restored if the block is left via `GeneratorExit`.
    The `lu.transformation` generators below keep this trace current while the
    function they wrap runs -- across a `yield` -- and when that function raises,
    JAX drops the generator where it stands rather than throwing into it. The block
    then unwinds whenever Python finalises the generator, by which point JAX has
    moved on, so restoring the stale trace would clobber whatever trace is live and
    surface much later as an `UnexpectedTracerError` in unrelated code. On
    abandonment, leave the trace context to its new owner.
    """

    __slots__ = ("_set", "_take", "_tag")

    def __init__(self, tag: core.TraceTag) -> None:
        self._tag = tag

    def __enter__(self) -> _QuaxTrace:
        self._take = core.take_current_trace()
        trace = _QuaxTrace(self._take.__enter__(), self._tag)
        self._set = core.set_current_trace(trace)
        self._set.__enter__()
        return trace

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if exc_type is GeneratorExit:
            return
        self._set.__exit__(exc_type, exc_value, traceback)
        self._take.__exit__(exc_type, exc_value, traceback)


@lu.transformation_with_aux
def _custom_jvp_fun_wrap(tag, in_treedef, *in_leaves):
    in_values = jtu.tree_unflatten(in_treedef, in_leaves)
    with _held_trace(tag) as trace:
        in_tracers = [x if type(x) is SZ else _QuaxTracer(trace, x) for x in in_values]
        out_tracers = yield in_tracers, {}
        # The symbolic zero branch here will actually create a `quax.zero.Zero`!
        out_tracers = [
            jnp.zeros(t.aval.shape, t.aval.dtype) if type(t) is SZ else t  # pyright: ignore[reportAttributeAccessIssue]
            for t in out_tracers
        ]
        out_values = [trace.to_value(t) for t in out_tracers]
        del out_tracers, in_tracers
    del trace
    out_leaves, out_treedef = jtu.tree_flatten(out_values)
    yield out_leaves, out_treedef


@lu.transformation_with_aux
def _custom_jvp_jvp_wrap(tag, in_treedef, *in_primals_and_tangents):
    split = len(in_primals_and_tangents) // 2
    in_primal_values = jtu.tree_unflatten(in_treedef, in_primals_and_tangents[:split])
    in_tangent_values_raw = jtu.tree_unflatten(
        in_treedef, in_primals_and_tangents[split:]
    )
    # When symbolic_zeros=True, JAX may pass SymbolicZero tangent leaves. After
    # unflattening, SZs can be embedded inside a Value (e.g. MyArray(SZ)),
    # breaking .aval() calls. Promote only fully-symbolic tangents back to a
    # value-level SZ so the JVP rule can check `type(t) is SZ` directly, while
    # leaving mixed tangents untouched.
    in_tangent_values = [
        SZ(type(p).aval(p))
        if (leaves := jtu.tree_leaves(t)) and all(type(l) is SZ for l in leaves)
        else t
        for p, t in zip(in_primal_values, in_tangent_values_raw)
    ]
    # Calling `_QuaxTracer` directly here, not using `trace.{pure,lift}` as each `x` is
    # a `Value`, not an array (=> pure) or tracer (=> lift).
    with _held_trace(tag) as trace:
        in_tracers = [
            x if type(x) is SZ else _QuaxTracer(trace, x)
            for x in it.chain(in_primal_values, in_tangent_values)
        ]
        out_tracers = yield in_tracers, {}
        # The symbolic zero branch here will actually create a `quax.zero.Zero`!
        out_tracers = [
            jnp.zeros(t.aval.shape, t.aval.dtype) if type(t) is SZ else t  # pyright: ignore[reportAttributeAccessIssue]
            for t in out_tracers
        ]
        out_values = [trace.to_value(t) for t in out_tracers]
        # Pre-calculate split point
        out_split = len(out_values) // 2
        out_primal_values = out_values[:out_split]
        out_tangent_values = out_values[out_split:]
        out_primal_values2 = []
        out_tangent_values2 = []
        for primal, tangent in zip(out_primal_values, out_tangent_values, strict=True):
            if primal.__class__ != tangent.__class__:
                # Unbound calls skip equinox's BoundMethod-wrapping
                # __getattribute__ (see _QuaxTracer.__init__).
                primal = type(primal).materialise(primal)
                tangent = type(tangent).materialise(tangent)
            out_primal_values2.append(primal)
            out_tangent_values2.append(tangent)
        del out_tracers, in_tracers
    del trace
    out_primals, out_primal_treedef = jtu.tree_flatten(out_primal_values2)
    out_tangents, out_tangent_treedef = jtu.tree_flatten(out_tangent_values2)
    if out_primal_treedef != out_tangent_treedef:
        raise ValueError(
            "Primals and tangents had the same class, but different flattened results."
        )
    yield out_primals + out_tangents, out_primal_treedef


def _keep_static(trace: "_QuaxTrace", x: Any) -> Any:
    """Leave Python scalars alone; densifying them would erase their staticness."""
    return x if isinstance(x, _PY_SCALARS) else trace.to_value(x)


def _leaf_counts(treedef: jtu.PyTreeDef, /) -> list[int]:  # pyright: ignore[reportInvalidTypeForm]
    """Number of leaves contributed by each element of a flattened list."""
    return [child.num_leaves for child in treedef.children()]


@ft.partial(lu.transformation_with_aux2, use_eq_store=True)
def _custom_vjp_fun_wrap(f, store, tag, in_treedef, *in_leaves):
    """Run the primal function on re-inflated `Value`s; store the out treedef."""
    in_values = jtu.tree_unflatten(in_treedef, in_leaves)
    with core.take_current_trace() as parent_trace:
        trace = _QuaxTrace(parent_trace, tag)
        in_tracers = [_QuaxTracer(trace, x) for x in in_values]
        with core.set_current_trace(trace):
            out_values = [trace.to_value(t) for t in f(*in_tracers)]
        del trace, in_tracers
    out_leaves, out_treedef = jtu.tree_flatten(out_values)
    store.store(out_treedef)
    return out_leaves


@ft.partial(lu.transformation_with_aux2, use_eq_store=True)
def _custom_vjp_fwd_wrap(f, store, tag, in_treedef, out_trees, *in_leaves_and_nz):
    """Run the fwd rule on `Value`s, returning `(*residuals, *primal_outs)` as leaves.

    JAX interleaves each argument with a "this argument has a nonzero tangent"
    flag. Those flags arrive per *leaf*; the wrapped rule wants one per `Value`,
    so they are OR-ed together over each value's leaves.
    """
    leaves = in_leaves_and_nz[::2]
    nzs = in_leaves_and_nz[1::2]
    in_values = jtu.tree_unflatten(in_treedef, leaves)

    value_nzs = []
    i = 0
    for n in _leaf_counts(in_treedef):
        value_nzs.append(any(nzs[i : i + n]))
        i += n

    with core.take_current_trace() as parent_trace:
        trace = _QuaxTrace(parent_trace, tag)
        in_tracers = [_QuaxTracer(trace, x) for x in in_values]
        interleaved = [x for pair in zip(in_tracers, value_nzs) for x in pair]
        with core.set_current_trace(trace):
            res_and_primals_out = f(*interleaved)
            # JAX prunes residuals that are identical to an input, recording the
            # index in `input_forwards`; splice them back so we can flatten the
            # full residual list (see `ad.JVPTrace.process_custom_vjp_call`).
            _, res_tree, input_forwards = out_trees()
            n_forwarded = sum(idx is not None for idx in input_forwards)
            n_res_out = res_tree.num_leaves - n_forwarded
            res_out = iter(res_and_primals_out[:n_res_out])
            res = [
                next(res_out) if idx is None else in_tracers[idx]
                for idx in input_forwards
            ]
            res_values = [_keep_static(trace, t) for t in res]
            out_values = [trace.to_value(t) for t in res_and_primals_out[n_res_out:]]
        del trace, in_tracers

    res_leaves, res_treedef = jtu.tree_flatten(res_values)
    out_leaves, out_treedef = jtu.tree_flatten(out_values)
    store.store((out_treedef, res_treedef))
    return [*res_leaves, *out_leaves]


@lu.transformation2
def _custom_vjp_bwd_wrap(f, tag, in_treedef, in_leaf_avals, fwd_aux, *res_and_cts):
    """Run the bwd rule on `Value`s, returning one cotangent per input *leaf*."""
    out_treedef, res_treedef = fwd_aux()
    n_res = res_treedef.num_leaves
    res_values = jtu.tree_unflatten(res_treedef, res_and_cts[:n_res])
    ct_values = jtu.tree_unflatten(out_treedef, res_and_cts[n_res:])
    # A `Value` holding SZ leaves cannot answer `aval()`, so lift a single-leaf
    # symbolic cotangent back to a value-level SZ (`all(...)` checks the leaf
    # *is* an SZ). Multi-leaf symbolic cotangents fall through unhandled.
    ct_values = [
        # The leaf's aval, not the `Value`'s (`_custom_jvp_jvp_wrap` uses the
        # latter); they agree for every single-leaf `Value` we know of.
        SZ(leaves[0].aval)
        if (leaves := jtu.tree_leaves(c, is_leaf=lambda x: type(x) is SZ))
        and all(type(x) is SZ for x in leaves)
        and len(leaves) == 1
        else c
        for c in ct_values
    ]

    with core.take_current_trace() as parent_trace:
        trace = _QuaxTrace(parent_trace, tag)
        in_tracers = [
            x if type(x) is SZ or isinstance(x, _PY_SCALARS) else _QuaxTracer(trace, x)  # pyright: ignore[reportArgumentType]
            for x in (*res_values, *ct_values)
        ]
        with core.set_current_trace(trace):
            # JAX 0.11's `defvjp_with_logs` made the flat bwd rule return a
            # `(cotangents, logs)` pair, which our caller unpacks in turn.
            raw = f(*in_tracers)
            raw, logs = raw if JAX_GE_0_11_0 else (raw, None)
            cts_in = [
                x if x is None or type(x) in (Zero, SZ) else trace.to_value(x)
                for x in raw
            ]
        del trace, in_tracers

    out: list[Any] = []
    i = 0
    for n, ct in zip(_leaf_counts(in_treedef), cts_in, strict=True):
        avals = in_leaf_avals[i : i + n]
        if ct is None or type(ct) in (Zero, SZ):
            out.extend(Zero(to_ct_aval(a)) for a in avals)
        else:
            leaves = jtu.tree_leaves(ct)
            if len(leaves) != n:
                msg = (
                    "custom_vjp bwd rule returned a cotangent that flattens to "
                    f"{len(leaves)} leaves for an input that flattens to {n}. "
                    "The cotangent must have the same structure as the primal."
                )
                raise TypeError(msg)
            out.extend(leaves)
        i += n
    return (out, logs) if JAX_GE_0_11_0 else out


# Any -> Any so overloads carry the public types. mypy can't prove the else
# branch is T (since T may be Value). To type the body, use Union[Value, T]
# + cast(T, x), or constrain T to exclude Value.
@overload
def _wrap_tracer(trace: _QuaxTrace, x: Value) -> _QuaxTracer: ...
@overload
def _wrap_tracer(trace: _QuaxTrace, x: T) -> T: ...
def _wrap_tracer(trace: _QuaxTrace, x: Any) -> Any:
    return _QuaxTracer(trace, x) if _is_value(x) else x


def _unwrap_tracer(trace: _QuaxTrace, x: Any, /) -> Any:
    """`x` as it leaves `trace`: a tracer of `trace` gives back its value.

    A tracer of an enclosing `quaxify` (a `Value` passed through by a
    `filter_spec`, say) is still that trace's, so it is returned as it is.

    A hijax value is an opaque leaf, so `tree_map` hands it here whole, but its
    components may be our tracers (a hi primitive applied under this trace runs
    its `expand` on whatever we gave it). It is taken apart with its type's own
    lowering, each component unwrapped, and rebuilt, so no `_QuaxTracer` leaks
    past the `quaxify` boundary.
    """
    if isinstance(x, _QuaxTracer) and x._trace.tag is trace.tag:  # type: ignore[attr-defined]
        value = x.value
        return value.array if type(value) is _DenseArrayValue else value
    elif (aval := hi_aval(x)) is not None:
        # A list, not a generator: a discarded generator frame keeps its tracers
        # alive long enough for `JAX_CHECK_TRACER_LEAKS` to report them.
        return aval.raise_val(*[_unwrap_tracer(trace, v) for v in aval.lower_val(x)])
    else:
        return x
