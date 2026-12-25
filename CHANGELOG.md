# Changelog

Notable changes to Quax. Patch releases on the `versions/v0.4.x` branch are
listed on the [GitHub releases page](https://github.com/nstarman/quax/releases).

## Unreleased

- **`quax.Value.lift_carry`**: a hook to convert a loop carry that starts plain and
  comes back from the body a `Value`, as in `lax.scan(step, 0.0, xs)`. A `HiValue`
  whose `unwrap_operands` lifts plain arrays gets it without further code.
- A `scan` or `while_loop` whose carry starts plain and becomes a `Value` made of
  several arrays, without a `lift_carry`, now raises a `TypeError`. A `scan` returned
  a wrong result, silently.
- `quax.examples.structured_matrices`: a `TridiagonalMatrix` product now honours
  `preferred_element_type`. It was ignored, so float16 operands with a float32 result
  overflowed. The product stays O(n) and does not materialise.
- `jax.custom_jvp` works under `quaxify` with JAX's opt-in `jax_custom_jvp3` flag
  (JAX 0.12+): the body runs under Quax and the custom JVP rule is used for
  differentiation, as without the flag
  ([#289](https://github.com/nstarman/quax/pull/289)).

## v0.5.0 (2026-12-24)

The headline is interoperation with JAX's own extension API for custom types,
[`jax.experimental.hijax`](https://docs.jax.dev/en/latest/301/hijax-types.html),
together with a single registration API, `quax.register`, that covers both
ordinary Quax rules and rules written against a hijax type.

Compared with v0.4.6, v0.5.0 adds everything below. Fixes that were already
backported to v0.4.x are listed at the end.

### Highlights

- **hijax interoperation** ([#245](https://github.com/nstarman/quax/pull/245)).
  Quax and hijax answer opposite questions: Quax runs *existing* JAX code on a
  new type, hijax gives a new type its *own* operations. They compose, and the
  combination gives a type that keeps its identity through `jit`, `grad`, `vjp`,
  `jvp` and `custom_vjp`, so for example a cotangent can carry different units
  from its primal.
  - New `quax.experimental.hijax` module. `HiValue` wraps a hijax value as a
    `quax.Value`, with an `aval()` that stays a `ShapedArray` and a leaf that is
    not re-wrapped. The module also re-exports the hijax names that JAX renames
    between releases (`HiPrim`, `HiType`, `MappingSpec`, `register_hitype`,
    `instantiate_zeros`, ...), so downstream code never spells either upstream
    name.
  - New worked example, `quax.examples.hijax`: units built the hijax way and
    wrapped in a Quax type, so unmodified `jnp` code runs and the units appear in
    the jaxpr.
  - `quaxify` no longer leaks a `_QuaxTracer` inside a hijax value in its output.
  - New docs: [Quax and hijax](docs/explanation/hijax.md),
    [what does not work with a hijax value](docs/reference/hijax-limits.md),
    [build a hijax value](docs/how-to/build-a-hijax-value.md),
    [transform metadata under autodiff](docs/how-to/transform-metadata-under-autodiff.md)
    and [why Quax is not built on hijax](docs/explanation/why-not-built-on-hijax.md).
- **One registration API** ([#312](https://github.com/nstarman/quax/pull/312)).
  `quax.register` gains an `unwrap=` option, so a rule can be written against
  the hijax leaf and Quax handles unwrapping and re-wrapping:

  ```python
  quax.register(lax.mul_p, unwrap=Unitful)(hi.mul)
  quax.register(lax.reduce_sum_p, unwrap=Unitful)(lambda q, *, axes: hi.sum(q, axes))
  ```

  With `unwrap=Cls`, one method is registered for every combination of `Cls` and
  `ArrayLike` operands that contains at least one `Cls`. Operands are the rule's
  positional parameters without defaults; `*args` is refused at registration.
  A rule receives the primitive params it names, or all of them with
  `**kwargs`. An unnamed param is dropped only when it is `None`; any other
  value raises `TypeError`, so dropping a param can never change a result.
  Multiple-result primitives are supported. `HiValue` gains two overridable
  classmethods, `unwrap_operands(args)` and `wrap_result(args, out)`.
  Rules registered without `unwrap=` behave exactly as before.
- **`jax.custom_vjp` under `quaxify`**
  ([#219](https://github.com/nstarman/quax/pull/219)). This was the last entry
  in the list of unsupported JAX features. Reverse mode through libraries built
  on `custom_vjp` (for example `diffrax`, via `equinox.internal`) now works,
  helped by two follow-ups:
  - `cond` materialises mismatched branch outputs instead of failing, which
    happens when a library pre-allocates a buffer Quax never saw
    ([#222](https://github.com/nstarman/quax/pull/222)).
  - Python scalar residuals stay static through `custom_vjp`
    ([#223](https://github.com/nstarman/quax/pull/223)).

### Since the first release candidate, v0.5.0rc1

From working through the known limitations below
([#315](https://github.com/nstarman/quax/pull/315)):

- `quax.register` warns when a rule replaces an earlier one for the same
  primitive, signature and precedence, which plum used to do silently. The
  warning is plum's own `MethodRedefinitionWarning`, raised when plum next
  resolves the primitive's rules.
- `jax.checkpoint` *inside* `quaxify` works for every Quax type: a new rule for
  `remat_p` quaxifies the body and checkpoints it again. It used to materialise
  each value, which `LoraArray` and the hijax `Unitful` refuse. A name-based
  policy works too (see `checkpoint_name` below), except on a hijax array.
- `jax.grad` *inside* `quaxify` runs on a `HiValue`: summing two cotangents
  (`add_any`) now uses the hijax type's own `vspace_add`.
- `quax.experimental.hijax` re-exports `HiPspec`.
- `quax.examples.hijax`: `UnitfulArray` supports `+`, `-`, `*` and negation, so
  `jax.tree.map` arithmetic (and Optax's scaling transforms) work on it; and
  the type supports `jax.shard_map` under `jit` through the new
  `UnitfulArrayPspec` (a plain `PartitionSpec` also works, and an omitted
  `in_specs` is inferred from the argument's sharding), with `grad` inside and
  across the `shard_map` (a replicated operand's cotangent is summed over the
  devices, like a plain array's).
- `quax.examples.hijax` registers `dot_general` (`@`), `gather` (indexing),
  `squeeze`, `reshape`, `transpose`, `rev`, `slice`, `lu` and
  `triangular_solve`, so `jnp.linalg.solve` runs on a `Unitful` matrix or
  right-hand side, with `jit`, `grad` and `vmap`. Its `Unwrap` primitive, under
  `jax.vmap` of a jitted function, gave the result an element's shape rather
  than the batch's ([#334](https://github.com/nstarman/quax/pull/334)).

From a second audit of the hijax support
([#320](https://github.com/nstarman/quax/pull/320)):

- `lax.cond` inside `quaxify` rejects branches that return different hijax
  types, and `lax.scan` and `lax.while_loop` reject a carry whose hijax type
  changes. Both used to be accepted silently, and the result was labelled with
  one branch's or the first iteration's type (metres for a value in square
  metres, say). A hijax type is part of a leaf's type, not its pytree, so the
  pytree checks did not see it.
- The workaround for JAX's `checkpoint` bug now applies up to JAX 0.12.0, not
  only below 0.12: the bug was fixed in 0.12.1, and `quaxify(jax.checkpoint(f))`
  lost or mislabelled a hijax type on 0.12.0. CI also runs the hijax tests on
  JAX 0.12.0.

From a pre-release audit of the primitives Quax has no rule for
([#323](https://github.com/nstarman/quax/pull/323)):

- `lax.stop_gradient`, `lax.optimization_barrier`, `checkpoint_name` (`name_p`)
  and copies (`copy_p`, as in `jnp.array(x, copy=True)`) keep a `quax.Value`'s
  type: the primitive is bound on each of its arrays. They used to materialise
  it, so `LoraArray` and a `HiValue` refused them and a `Zero` became a dense
  array. On a hijax leaf they go through the type's own `lower_val` and
  `raise_val`, because JAX cannot lower `stop_gradient` or `name` on a hijax
  value under `jit` (nor `optimization_barrier` or `copy` before 0.12.1); the
  derivative is the identity, or zero for `stop_gradient`, under `grad`, `jvp`,
  `linearize` and `vmap`. A name-based remat policy does not see the name of
  a hijax array: JAX only applies the name inside that hidden step, after the
  policy has run, so the value is saved or recomputed as the policy's default
  says. The values and derivatives are still right.
  These rules are registered on `quax.Value`, so a type's own
  `Value.default` no longer sees these four primitives; register a rule for
  the type to override them.
- `jax.shard_map` works *inside* `quaxify` (on JAX 0.9.2 and newer); it used to
  raise `AttributeError: '_QuaxTrace' object has no attribute
  'process_shard_map'` for every Quax type. Each array of a `quax.Value` gets the
  `Value`'s spec, and the body runs on the `Value`s rebuilt from one device's
  arrays. A `Value` whose arrays are not laid out like itself (a `LoraArray`'s
  factors, a `Zero` with no arrays) can only be replicated (`P()`); split, it
  raises `NotImplementedError` naming the type. `pvary`, which `shard_map`
  inserts on its inputs, keeps a `Value`'s type too, and a `Value` built from a
  split operand counts as varying over the mesh axes, so a replicated array, a
  Python scalar or a `scan` carry that meets it is marked as varying as well.
  Use a mesh whose axes are `AxisType.Auto`: a `quax.Value`'s `aval()` carries no
  sharding, so with `Explicit` axes JAX rejects any `Value` that is not a hijax
  type (`in_specs passed to shard_map: P('i',) does not match the specs of the
  input: P(None,)`). A `Value` the body builds and returns is checked like an
  input, except one with no arrays (a `Zero`), whose static shape stays the
  body's; and only when a `Value` is among the operands, since a `shard_map` of
  plain arrays alone is JAX's, which splits a returned `Value` as any pytree.
  Collectives (`psum`, `all_gather`) on a `Value` need a rule of the
  type's own; `quax.examples.hijax` registers one for each of `psum`, `pmax`,
  `pmin`, `ppermute`, `pbroadcast`, `all_gather`, `all_to_all` and
  `psum_scatter`, which keeps the units
  ([#330](https://github.com/nstarman/quax/pull/330)). The body sees one
  device's shapes, so a `Value` whose type fixes its
  shape (a static `shape` field, say) fails inside the body with JAX's shape
  error ([#324](https://github.com/nstarman/quax/pull/324)). On a hijax value
  it works eagerly too: JAX's eager `shard_map` fails there, so Quax stages
  that one `shard_map` under `jit`
  ([#331](https://github.com/nstarman/quax/pull/331)). `quaxify(jax.vmap(f))`
  of an `f` that contains a `shard_map` works on JAX 0.12 too; it used to fail
  with `Too few leaves for PyTreeDef` for every Quax type
  ([#350](https://github.com/nstarman/quax/pull/350)).
- `lax.custom_linear_solve` (and so `jnp.linalg.solve`) and
  `jax.custom_batching.custom_vmap` work inside `quaxify`; they used to
  materialise every `Value`. Each is bound again with quaxified functions, so
  the implicit derivative of a linear solve, and the custom batching rule of a
  `custom_vmap` function under a `jax.vmap` outside `quaxify`, are kept. If
  `solve`, `matvec`, `vecmat` or `transpose_solve` returns arrays of other
  shapes or dtypes than the right-hand side's, or an operand is hijax (which
  JAX cannot type in `custom_linear_solve` under `jit`), the quaxified `solve`
  is called directly instead: the same values, but differentiated through the
  solver, so an iterative solver (a `while_loop`) then has no reverse mode. A
  `Value` that is only partly batched (one LoRA factor, say) is broadcast so
  that the `custom_vmap` rule sees all of its arrays batched
  ([#326](https://github.com/nstarman/quax/pull/326)).
- Where Quax calls the quaxified `solve` of a `custom_linear_solve` directly
  (a hijax operand, or a `solve` whose arrays differ from the right-hand
  side's), it now gives it the implicit derivative. Before, it differentiated
  through `solve` alone, which drops what `matvec`'s constants contribute: the
  gradient of `jnp.linalg.solve` with respect to a hijax matrix was zero,
  because JAX stops the gradient of the LU factors `solve` uses
  ([#334](https://github.com/nstarman/quax/pull/334)).
- `jax.debug.print`, `jax.debug.callback`, `jax.pure_callback` and
  `io_callback` hand the callback each `quax.Value` as itself, with its arrays
  on the host; they used to materialise it, which `LoraArray` and a `HiValue`
  refused, and printed a `Zero` as a dense array. A hijax value is passed to
  JAX as its plain arrays (JAX cannot send a hijax value to the host) and built
  again on the host with its type's `raise_val`
  ([#327](https://github.com/nstarman/quax/pull/327); also in v0.4.7).
- `jax.vmap` of a `custom_vmap` function on a hijax value works, and uses the
  custom rule. JAX's own batching rule for `custom_vmap` moves an integer batch
  axis, which a hijax value does not have, so on a hijax operand Quax binds a
  hi primitive of its own that passes the value to the rule as it is (batched
  along its leading axis) and gives a batched hijax output the `MappingSpec` of
  a batched hijax operand of its type; with no such operand it raises
  `NotImplementedError`. Derivatives go through the body, so reverse mode works
  there (JAX's `custom_vmap` has none even for plain arrays), and `jax.vmap` of
  a derivative batches the body rather than the rule
  ([#332](https://github.com/nstarman/quax/pull/332)). The body is traced once
  per call ([#339](https://github.com/nstarman/quax/pull/339)).
- A `lax.scan`, `lax.while_loop` or `lax.fori_loop` carry that the body
  materialises is materialised before the loop, so the first iteration starts
  from that array rather than the `Value`'s own leaves (a wrong result for any
  `Value` whose leaves are not its materialised array, and a bind error for a
  `Zero`). `scan` now retraces its body until the carry settles
  ([#337](https://github.com/nstarman/quax/pull/337); also in v0.4.7).

Packaging:

- The minimum `plum-dispatch` is now 2.10.0, on every Python version. beartype
  0.23 changed how `Any` compares with other types, and plum before 2.10 then
  let an unannotated rule outrank a typed one
  ([beartype/plum#295](https://github.com/beartype/plum/issues/295)). Quax used
  to raise at import time on that pairing; the floor now rules it out at
  install time.

### hijax fixes and limits

From an audit of `quax.experimental.hijax` and `quax.examples.hijax` on JAX
0.9.2 through 0.12.1 ([#310](https://github.com/nstarman/quax/pull/310),
[#311](https://github.com/nstarman/quax/pull/311),
[#313](https://github.com/nstarman/quax/pull/313)):

- `jax.linearize` and `jax.checkpoint` (under `grad`) now work on the hijax
  example: `linearize` and the transpose `checkpoint` needs are derived from each
  primitive's `jvp` and `vjp`.
- A primitive with no rule raises "Refusing to materialise <type> in
  `<primitive>`", naming the primitive.
- `lax.scan` over a hijax input inside `quaxify` keeps the hijax type when
  slicing; a `Unitful` carry under `jit`/`grad` works on JAX 0.10.2 and 0.11.0.
- `Unitful` under `vmap` broadcasts a per-example scalar against a per-example
  array.
- `quaxify` no longer raises for a `str` or a scalar-type class such as
  `jnp.float32` in its output.
- `x**0` has a zero gradient at 0 instead of NaN.
- `HiValue` results are rebuilt with `eqx.tree_at`, so subclasses with extra
  fields or a richer `__init__` keep working.
- CI now runs the hijax tests on JAX 0.10.2, 0.11.0, 0.11.1 and the latest
  release.

**Known limitations.** The full list, each reproduced on a real JAX, is in
[docs/reference/hijax-limits.md](docs/reference/hijax-limits.md). In short:

- `quax.experimental.hijax` needs JAX 0.10.2 or newer; 0.11.1 is the
  recommended minimum. Quax itself still supports JAX 0.7.2 and newer.
- `jax.jacfwd`, `jax.jacrev` and `jax.hessian` on a hijax *argument* fail
  ([jax#39701](https://github.com/jax-ml/jax/issues/39701)); build the hijax
  value inside the function instead.
- Forward-only `checkpoint` (no `grad`) on a hijax argument drops the type on
  JAX 0.10.1 to 0.12.0 (a JAX bug, fixed in 0.12.1); `quaxify(jax.checkpoint(f))`
  works on every tested JAX for hijax inputs, but before 0.12.1 still loses a
  hijax value that the body makes itself.
- `jax.vmap` of a checkpointed function fails before JAX 0.12.2 (a JAX bug,
  [jax#43350](https://github.com/jax-ml/jax/issues/43350), fixed in 0.12.2);
  there, use `quaxify(jax.vmap(jax.checkpoint(f)))`.
- `jax.shard_map` on the example type needs `jit` (or `quaxify`) and inputs already sharded to
  match the spec. `grad` across it fails when a 0-d hijax value is a residual
  (a JAX bug); give that value shape `(1,)`. `jax.device_put` refuses every
  hijax value; put the array on its devices before wrapping it.
- `jax.grad` *inside* `quaxify` seeds the output with a dimensionless `1.0`, so
  the result has the output's units divided by the primal's (a plain array
  when they cancel) rather than the hijax cotangent type; put `grad` outside
  `quaxify`, or seed `jax.vjp` with a typed cotangent.
- A hijax value is a single opaque pytree leaf. `jax.tree.map` arithmetic works
  on the example type, but `eqx.filter_*` does not see the leaf as an array:
  `eqx.filter_grad` silently returns an empty gradient, so use `jax.grad`.

`quax.experimental` is outside Quax's semantic-versioning promise and may
change in any release. `HiValue` and `quax.register(..., unwrap=...)` are the
parts other libraries depend on, and will change last, with a note here.

### Other additions

- `quax.examples.lora.trainable_filter(model)` returns a filter spec that keeps
  the frozen `w` out of the gradient and out of parameter counts
  ([#248](https://github.com/nstarman/quax/pull/248)).

### Other fixes

- A `quax.Value` passed through a nested `quaxify` by a `filter_spec` comes
  back to the enclosing function still traced. The inner `quaxify` used to
  unwrap it, so the next operation on it failed
  ([#338](https://github.com/nstarman/quax/pull/338)).
- `TridiagonalMatrix` handles batched `dot_general` with interleaved or permuted
  batch axes ([#287](https://github.com/nstarman/quax/pull/287); also in v0.4.7).

### Performance

- `LoraArray.aval()` no longer binds a primitive
  ([#249](https://github.com/nstarman/quax/pull/249)).
- Tracing a `lax.scan`, `lax.while_loop` or `lax.fori_loop` no longer
  pretty-prints the loop body's jaxpr each time, which JAX did to name the
  traced function and then threw away. This undoes the 13-19% slower scan
  tracing that came with #337, and traces a `while_loop` about 12% faster than
  any earlier release (a 500-op body: scan 69 to 62 ms, while 84 to 73 ms)
  ([#348](https://github.com/nstarman/quax/pull/348)).

### Documentation

- The docs are reorganized into tutorials, how-to guides, explanation and
  reference ([#234](https://github.com/nstarman/quax/pull/234),
  [#236](https://github.com/nstarman/quax/pull/236)), with new pages on
  autodiff, control flow and the loop-carry trap, recovering a NaN gradient, the
  sharp bits, and using a custom kernel
  ([#309](https://github.com/nstarman/quax/pull/309)).
- `quaxify` documents that a `Value` captured by a closure is not quaxified
  ([#301](https://github.com/nstarman/quax/pull/301)).
- README examples and the `skills/quax` Agent Skill are executed as tests.

### Already released in v0.4.x

These fixes are in v0.5.0 too, and were backported to the v0.4.x series:
`dataclass_transform` for `Value` subclasses (#196, v0.4.1), concrete return
type from `_FastModuleMeta.__call__` (#198, v0.4.2), `scan_p`'s removed `linear`
param (#205, v0.4.3), `Value.aval()` evaluated under the parent trace (#216),
loop carries whose static metadata changes are rejected (#233), dispatch not
cached by type for unfaithful rules (#258), `while_p` consts counted by leaf
(#260), minimum equinox 0.13.3 (#211) (all v0.4.4), beartype 0.23 support
(#269, v0.4.5), `Zero` negative integer powers (#276), `Zero` static-slice
validation (#282) and JAX 0.12 support (#284) (v0.4.6), and `TridiagonalMatrix`
batch axes under nested `vmap` (#287), `scan` and `while_loop` caches keyed on
leaf types (#317, #318), callbacks that keep a `Value` (#327) and loop carries
started from their materialised value (#337) (v0.4.7).
