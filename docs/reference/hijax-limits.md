# What does not work with a hijax value

*Everything on this page was reproduced on a real JAX. It covers
[`quax.experimental.hijax`](api/experimental.md) and the worked type in
[`quax.examples.hijax`](api/hijax.md). Read it before you choose the
[combination](../explanation/hijax.md#which-should-you-use): most of these limits come from
JAX, not from Quax, and Quax cannot remove them.*

## Stability

`quax.experimental` is outside Quax's semantic-versioning promise: anything in it
may change or be removed in any release, because it follows
`jax.experimental.hijax`, which is itself experimental. What Quax does promise is
narrower. Names that JAX renames (`HiPrim` was `VJPHiPrimitive` up to 0.11.1,
`MappingSpec` became public in 0.11.0) are resolved inside Quax, so you import
them from `quax.experimental.hijax` and never spell either. `HiValue` and
`quax.register(..., unwrap=...)` are the surface other libraries depend on;
they will change last, and with a note in the release notes.

## JAX versions

| JAX | Status |
|---|---|
| below 0.7.2 | Not supported by Quax. |
| 0.7.2 to 0.10.1 | Quax works; `quax.experimental.hijax` is not tested here and `quax.examples.hijax` may not import. |
| 0.10.2, 0.11.0 | Tested. Consuming a hijax value under `jit` reports a false leaked tracer under `JAX_CHECK_TRACER_LEAKS`. A `scan` carry under `jit`/`grad` needs the `mat` attribute, which `UnitfulArrayTy` provides. |
| 0.11.1 | Tested. The leak report and the `mat` requirement are gone. **Recommended minimum.** |
| 0.12.0 | Tested. The text of a printed jaxpr changes (see below). `jax.checkpoint` still drops a hijax type (fixed in 0.12.1), so Quax inlines a checkpointed body there as on older releases. |
| 0.12.1 and newer | Tested. |

`HIJAX_FLOOR` is the oldest *tested* JAX, not a check: importing
`quax.experimental.hijax` on an older JAX works if the hijax names resolve, and
raises an `ImportError` naming what is missing if they do not. Note that
`from quax.examples import *` imports `quax.examples.hijax` too, and so raises
below 0.10.2: import the example you want by name.

The printed form of a hijax equation differs between releases: 0.10.2 to 0.11.1
print `call_hi_primitive[_prim=Mul[{}]] a b`, 0.12 prints `Mul a b`. The *type*
of each variable, such as `a:u[]{kg}`, is the same in both.

## Transformations

| Transformation | On a hijax argument | Notes |
|---|---|---|
| `jax.jit`, `jax.grad`, `jax.vjp`, `jax.jvp`, `jax.value_and_grad`, `custom_vjp` | Works | |
| `jax.vmap` | Works with a spec | Pass the type's spec, e.g. `in_axes=MAPPED, out_axes=MAPPED`, and `axis_size` when no plain array is mapped. The default `in_axes=0` is an error. |
| `quaxify(jax.vmap(f))` | Works | No spec needed. |
| `jax.lax.scan` | Works | Under `jit`/`grad` on JAX below 0.11.1 the type needs `mat` (and `vma` on 0.9.x). In raw JAX, scanning over hijax `xs` needs `length=`; inside `quaxify` it does not. A carry must keep its hijax type: Quax raises a `TypeError` if the body changes it, as JAX does. `jax.vmap` of a function containing a scan over a hijax carry fails on every JAX; use `quaxify(vmap(...))`. |
| `jax.lax.while_loop`, `jax.lax.fori_loop` | Works | As for `scan`, a carry must keep its hijax type. `jax.vmap` with a spec around a `while_loop` on a hijax carry fails on every tested JAX (`moveaxis requires ndarray or scalar arguments`); use `quaxify(vmap(...))`. |
| `jax.lax.cond`, `jax.lax.switch` | Works | Every branch must return the same hijax types: Quax raises a `TypeError` otherwise, as JAX does. `jax.vmap` with a spec around a `cond` on a hijax value fails on every tested JAX, also without Quax (`'UnitfulArraySpec' object is not iterable`); use `quaxify(vmap(...))`. |
| `jax.jacfwd`, `jax.jacrev`, `jax.hessian` | **Fails** | `Cannot determine dtype of ...`. JAX builds the Jacobian's basis from each leaf's dtype and maps it with integer `vmap` axes, neither of which a hijax type has ([jax#39701](https://github.com/jax-ml/jax/issues/39701)). See the workaround below. |
| `jax.linearize`, `jax.checkpoint` | Works | `linearize` and the transpose that `checkpoint` needs are derived from each primitive's `jvp` and `vjp`. Forward-only `checkpoint` (no `grad`) on a hijax argument drops the type on JAX 0.10.1 to 0.12.0, a JAX bug fixed in 0.12.1. |
| `quaxify(jax.checkpoint(f))` | Works | On every tested JAX, under `jit` and `grad`, for a hijax value inside a `quax.Value` (on JAX below 0.12.1 the JAX bug above still applies to a raw hijax argument: alone it is not traced by `quaxify`, and beside a `quax.Value` JAX lowers it to its plain array before Quax sees it). On JAX below 0.12.1 the body is inlined rather than rematerialised, to avoid the bug above; a hijax value the body itself makes (from inputs that are not hijax) is still lost there, because `jax.checkpoint` drops it before Quax sees the body. |
| `checkpoint_name` with a name-based remat policy | Works; the policy ignores the name | Quax binds `name` on a hijax array inside a lowered step of its own, because JAX cannot lower `name` on a hijax value under `jit`. The remat policy runs before that step and never sees the name, so the array is saved or recomputed as the policy does for unnamed values. Values and derivatives are unaffected; plain arrays in a `quax.Value` are named as usual. |
| `jax.vmap` of a checkpointed function | Works on JAX 0.12.2 and newer | Before 0.12.2 it fails with `Store empty`, because JAX's batching rule for `checkpoint` assumed an integer batch axis, which a hijax output does not have ([jax#43350](https://github.com/jax-ml/jax/issues/43350), fixed in 0.12.2). On an older JAX, use `quaxify(jax.vmap(jax.checkpoint(f)))`, which batches plain arrays. |
| `jax.shard_map` | Works under `jit` | Pass a `UnitfulArrayPspec(P(...))` or a plain `P(...)` as the spec (left out, `in_specs` is inferred from the argument's sharding), and shard the array *before* wrapping it: JAX checks a plain argument against its spec but not a hijax one, and a mismatch surfaces as an XLA verifier error. JAX does not check a hijax *output* against `out_specs` either, so `UnitfulArrayTy.unshard` checks the replication itself; a type of your own should too. Outside `jit`, JAX's eager `shard_map` fails on a hijax value (`no attribute 'partitions'` with a hijax spec, and an unexpected type passed to `broadcast_in_dim` under `grad` with a plain one); inside `quaxify` it works, because Quax stages such a `shard_map` under `jit`. `grad` inside and across the `shard_map` works with the default `check_vma=True` (with `check_vma=False` JAX's transpose reads a plain `PartitionSpec`'s `partitions` off the hijax spec and fails), except when a 0-d hijax value is a residual (a scalar `u[]` operand of a product, say): JAX's `shard_map` linearisation reshapes scalar residuals with `lax.broadcast`, which has no hijax rule (a JAX bug, in `shard_map.py`'s `promote`; fails on 0.10.2 to 0.12.1). Give such a value shape `(1,)`. `jax.sharding.reshard` needs JAX 0.12. `jax.vmap` with a spec around a `shard_map` on a hijax value fails on every tested JAX (`unsupported operand type(s) for -: 'UnitfulArraySpec' and 'int'`, from JAX's `shard_map` batching rule, which assumes an integer batch axis); use `quaxify(jax.vmap(...))`, which works. |
| `quaxify(jax.shard_map(f))` | Works | Eagerly as well as under `jit` and `grad`: on a hijax value Quax stages the `shard_map` under `jit`, since JAX's eager one fails there. Otherwise as for `jax.shard_map` above. Each array of a `quax.Value` gets the `Value`'s spec, so a split spec needs every array laid out like the `Value` (a `HiValue`'s one leaf is); Quax raises `NotImplementedError` otherwise. Use a mesh with `AxisType.Auto` axes: a `quax.Value` that is not hijax has no sharding in its `aval()`, which JAX rejects on `Explicit` axes with `in_specs passed to shard_map: P('i',) does not match the specs of the input: P(None,)`. A collective (`psum`, `pmax`, `pmin`, `ppermute`, `all_gather`, `all_to_all`, `psum_scatter`) on a hijax value needs a rule of the type's own; the example registers one for each, binding the collective on the plain array between `unwrap` and `wrap`, so the units are kept and JAX's own derivative applies (`pmax` and `pmin` have none in JAX). `pmean` divides, which the example has no rule for. |
| `lax.custom_linear_solve`, `jnp.linalg.solve` | Works inside `quaxify` | JAX's `custom_linear_solve` cannot type a hijax operand under `jit` (its abstract evaluation calls `ShapedArray.update` on every right-hand side), so on a hijax value Quax calls the quaxified `solve` directly, eagerly as well as under `jit`, with `custom_linear_solve`'s implicit derivative (the tangent is `solve` applied to `db - dmatvec(x)`). That tangent calls `solve` again, so reverse mode needs `solve` to be transposable: an iterative solver (a `while_loop`) has none there. The solver's own operations need rules; the example registers those of `jnp.linalg.solve` (`lu`, `triangular_solve`, `gather`, `dot_general`, ...). |
| `jax.custom_batching.custom_vmap` | Works inside `quaxify`, also under `jax.vmap` and `grad` | JAX's batching rule for `custom_vmap` moves an integer batch axis, which a hijax value does not have, so on a hijax operand Quax binds a hi primitive of its own. Its batching rule passes a hijax value to the custom rule as it is, taken to be batched along its leading axis, and gives a batched hijax output the `MappingSpec` of a batched hijax operand of the same type; when no hijax operand of that type is batched it raises `NotImplementedError`. Derivatives go through the body: reverse mode works (JAX's `custom_vmap` has none, for plain arrays too), and `jax.vmap` of a derivative batches the body, not the custom rule. |
| `jax.debug.print`, `jax.debug.callback`, `jax.pure_callback`, `io_callback` inside `quaxify` | Works | JAX cannot send a hijax value to the host, so Quax passes its plain arrays (`lower_val`) and the callback gets the value built again with `raise_val`. Under `jax.vmap`, each plain array is taken to be batched along the hijax value's axis, the leading one for the type's own `MappingSpec`, as for the example type. Outside `quaxify`, JAX fails on a hijax operand. |
| `jax.device_put` | **Fails** | JAX refuses every hijax value ("does not yet support values of hijax type"). Put the array on its devices before wrapping it. |
| `jax.grad` *inside* `quaxify` | Works; the result is not the hijax cotangent type | Inside `quaxify`, JAX sees the plain `ShapedArray` that `HiValue.aval()` must report, so `grad` seeds the output with a dimensionless `1.0`. The result is then the derivative itself, in the output's units divided by the primal's (metres for the gradient of an area with respect to a length, a plain array when they cancel), not the cotangent type the hijax rules would give. Put `grad` *outside* `quaxify` for the hijax cotangent type, or call `jax.vjp` inside it with a cotangent of the output's cotangent type. The example's `add_any` rule gives a plain cotangent the other one's units, since a plain one there is usually a zero that JAX started (a `scan` accumulator); it cannot tell a zero from this dimensionless seed under a trace, so mixing the two paths for one primal is not checked for units. |

**Workaround for Jacobians.** The limit is on a hijax *argument*. Build the hijax
value inside the function from a plain array and differentiate that:

<!--- skip: start if(not have_hijax, 'hijax needs a newer JAX than quax does') -->
```python
import jax
import jax.numpy as jnp
import quax
from quax.examples.hijax import Unitful
from quax.examples.unitful import meters

def energy(a):
    x = Unitful(a, meters)
    return quax.quaxify(lambda v: jnp.sum(v * v))(x).array

print(jax.hessian(energy)(jnp.arange(3.0)).shape)  # (3, 3)
```

<!--- skip: end -->

## Pytrees and the ecosystem

A hijax leaf is opaque, by design: JAX flattens a pytree before it consults the
type registry, so a type that is a pytree can never carry a hijax type. The
consequences are the price of the combination.

| | |
|---|---|
| `jax.tree.leaves`, `jax.tree.map` | The hijax value is one leaf. The example type defines `+`, `-`, `*` and negation on it, eagerly and under a trace, so `tree.map(lambda z: 0.1 * z, v)` works and keeps the units. Under a trace, a *traced* plain array must go on the right (`z * lr`, not `lr * z`): both are tracers of one class, so Python never asks the hijax one. |
| Optax | Transformations that scale by a Python number, such as `optax.sgd`'s update with a constant learning rate, work; a schedule, which multiplies by a traced step size on the left, does not. `optax.apply_updates` then adds a per-length gradient to a length, which the type rejects as a units error: that is the hijax cotangent type doing its job. Optimisers whose state is built with `jnp.zeros_like` (Adam) fail. |
| `eqx.filter_jit` | Raises `Non-hashable static arguments`: the leaf is not an array, so it is treated as static. Use `jax.jit`. |
| `eqx.filter_grad` | **Silently returns an empty gradient**, since there is no array leaf to differentiate. Use `jax.grad`. |
| A hijax value inside an `eqx.Module` | Works under plain `jax.grad`, not under `eqx.filter_*`. |

If you need the whole ecosystem and do not need a distinct cotangent type, the
pytree version of your type is the better choice; see
[Quax and hijax](../explanation/hijax.md#which-should-you-use).

## Errors and the unsupported

- An operation with no registered rule raises "Refusing to materialise <type> in
  `<primitive>`", naming the primitive. Mixed dtypes fail on
  `convert_element_type`.
- Registering a function with no positional parameters is refused. Registering
  a second rule with the same signature and precedence for a primitive replaces
  the first, and plum warns when it next resolves the primitive's rules.
- Broadcasting in the example is limited to a scalar against an array. A scalar
  operand under `vmap` is broadcast to its peers' shape for you.

## Reporting a bug

Most failures on this page reproduce with one `HiPrim` and no Quax. If yours does
not, it is a Quax bug: please open an issue with the JAX version.
