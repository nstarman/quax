import itertools as it
from collections.abc import Sequence
from typing import Any, overload

import jax._src.core as core
import jax.extend.core as jexc
import jax.extend.linear_util as lu
import jax.numpy as jnp
import jax.tree_util as jtu
import plum
from jax.custom_derivatives import SymbolicZero as SZ

from ._compat import JAX_GE_0_9_2, typeof
from ._dispatch import (
    _default_process,
    _dispatch_cache,
    _DISPATCH_MISS,
    _rules,
    _wrap_if_array,
)
from ._values import _dense, _DenseArrayValue, _is_value, T, Value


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
            # `aval()` is user code and may bind JAX primitives (e.g.
            # `lora.LoraArray.aval` calls `lax.stop_gradient`). Tracers are
            # constructed while the current trace has been taken -- inside
            # `core.take_current_trace()`, or inside `Primitive.bind` while it
            # dispatches to `process_primitive` -- and JAX >=0.11 leaves the
            # current trace as `None` there (it used to be `eval_trace`), so
            # binding anything would fail. Evaluate the aval under the parent
            # trace, which is where the value's leaves live.
            with core.set_current_trace(trace.parent_trace):
                self._cached_aval = type(value).aval(value)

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
    __slots__ = ("tag", "parent_trace")

    def __init__(self, parent_trace: core.Trace | None, tag: core.TraceTag) -> None:
        self.tag = tag
        self.parent_trace = parent_trace
        super().__init__()

    def to_value(self, val: Any) -> Any:
        if isinstance(val, _QuaxTracer) and val._trace.tag is self.tag:  # type: ignore[attr-defined]
            return val.value
        return _dense(val)

    # ===========================================
    # Override methods from jax.core.Trace

    def process_primitive(
        self, primitive: jexc.Primitive, tracers: Sequence[Any], params: dict[str, Any]
    ) -> "_QuaxTracer | list[_QuaxTracer]":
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
        processing the primitive.

        """
        # ── O1: fast path for all-dense inputs with no registered rule ──────
        # When every input is one of *our* _QuaxTracer wrappers around a plain
        # JAX array (_DenseArrayValue) and there is no registered quax rule for
        # this primitive, skip the entire dispatch stack and delegate directly
        # to the parent trace.  This avoids per-call allocations of
        # _DenseArrayValue objects, the plum lookup, _default_process, and the
        # materialise loop — the common case when quaxify wraps pure-JAX code.
        if primitive not in _rules:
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

    if JAX_GE_0_9_2:
        # In JAX v0.9.2+ (PR https://github.com/jax-ml/jax/pull/35730) JAX was
        # changed to have an extra argument -- `avals` -- in bind_with_trace
        # before params.

        def process_custom_jvp_call(
            self, primitive, fun, jvp, tracers, *, symbolic_zeros
        ) -> "list[_QuaxTracer]":
            # Each `t.value` will be some `Value`, and thus a PyTree. Here we
            # flatten the `Value`-ness away.
            in_leaves, in_treedef = jtu.tree_flatten(
                [self.to_value(t) for t in tracers]
            )
            fun, out_treedef1 = _custom_jvp_fun_wrap(fun, self.tag, in_treedef)
            jvp, out_treedef2 = _custom_jvp_jvp_wrap(jvp, self.tag, in_treedef)
            avals = tuple(x.aval if type(x) is SZ else typeof(x) for x in in_leaves)
            params = dict(subfuns=(fun, jvp), symbolic_zeros=symbolic_zeros)
            out_leaves = primitive.bind_with_trace(
                self.parent_trace, tuple(in_leaves), avals, params
            )
            _, out_treedef = lu.merge_linear_aux(out_treedef1, out_treedef2)
            out_values = jtu.tree_unflatten(out_treedef, out_leaves)
            return [_QuaxTracer(self, x) for x in out_values]

    else:

        def process_custom_jvp_call(
            self, primitive, fun, jvp, tracers, *, symbolic_zeros
        ) -> "list[_QuaxTracer]":
            # Each `t.value` will be some `Value`, and thus a PyTree. Here we
            # flatten the `Value`-ness away.
            in_leaves, in_treedef = jtu.tree_flatten(
                [self.to_value(t) for t in tracers]
            )
            fun, out_treedef1 = _custom_jvp_fun_wrap(fun, self.tag, in_treedef)
            jvp, out_treedef2 = _custom_jvp_jvp_wrap(jvp, self.tag, in_treedef)
            out_leaves = primitive.bind_with_trace(
                self.parent_trace,
                (fun, jvp, *in_leaves),
                dict(symbolic_zeros=symbolic_zeros),
            )
            _, out_treedef = lu.merge_linear_aux(out_treedef1, out_treedef2)
            out_values = jtu.tree_unflatten(out_treedef, out_leaves)
            return [_QuaxTracer(self, x) for x in out_values]

    # TODO: add other process_* rules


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
    """
    if isinstance(x, _QuaxTracer) and x._trace.tag is trace.tag:  # type: ignore[attr-defined]
        value = x.value
        return value.array if type(value) is _DenseArrayValue else value
    else:
        return x
