# What does not work with a hijax value

*Everything on this page was reproduced on a real JAX. It covers
[`quax.experimental.hijax`](api/experimental.md) and the worked type in
[`quax.examples.hijax`](api/hijax.md). Read it before you choose the
[combination](hijax.md#which-should-you-use): most of these limits come from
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
| 0.12.x | Tested. The text of a printed jaxpr changes (see below). |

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
| `jax.lax.scan` | Works | Under `jit`/`grad` on JAX below 0.11.1 the type needs `mat` (and `vma` on 0.9.x). Scanning over hijax `xs` needs `length=`. `jax.vmap` of a function containing a scan over a hijax carry fails on every JAX; use `quaxify(vmap(...))`. |
| `jax.jacfwd`, `jax.jacrev`, `jax.hessian` | **Fails** | `Cannot determine dtype of ...`. See the workaround below. |
| `jax.checkpoint`, `jax.linearize` | **Fails** | The example's `HiPrim`s define `jvp` and `vjp`, not `transpose` (`checkpoint` raises `NotImplementedError ... must implement transpose`) or `lin`/`linearized` (`linearize`). A known limitation of the example, not of `HiValue`: a type whose primitives implement them works. Forward-only `checkpoint` drops the type on JAX 0.10.1 to 0.11.1 (a JAX bug, fixed in 0.12). |
| `jax.shard_map`, `jax.device_put` | **Fails** | The example type implements no `shard`, `unshard` or `nospec`. |
| `jax.grad` *inside* `quaxify` | Runs, but the cotangent is the primal's type | Inside `quaxify`, JAX sees the plain `ShapedArray` that `HiValue.aval()` must report, not the hijax type, so it cannot choose a different cotangent type. Put `grad` *outside* `quaxify`, as in the examples. |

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
| `jax.tree.leaves`, `jax.tree.map` | The hijax value is one leaf, and `tree.map(lambda z: z * 0.1, v)` fails: arithmetic on it is not defined. |
| Optax | Fails for the same reason (`float * UnitfulArray`, `zeros_like`). |
| `eqx.filter_jit` | Raises `Non-hashable static arguments`: the leaf is not an array, so it is treated as static. Use `jax.jit`. |
| `eqx.filter_grad` | **Silently returns an empty gradient**, since there is no array leaf to differentiate. Use `jax.grad`. |
| A hijax value inside an `eqx.Module` | Works under plain `jax.grad`, not under `eqx.filter_*`. |

If you need the whole ecosystem and do not need a distinct cotangent type, the
pytree version of your type is the better choice; see
[Quax and hijax](hijax.md#which-should-you-use).

## Errors and the unsupported

- An operation with no registered rule raises "Refusing to materialise <type> in
  `<primitive>`", naming the primitive. `quaxify(jax.grad(f))` on a hijax
  value fails on `add_any`, and mixed dtypes fail on `convert_element_type`.
- Registering a function with no positional parameters is refused. Registering
  the same primitive for the same class twice silently replaces the first rule.
- Broadcasting in the example is limited to a scalar against an array. A scalar
  operand under `vmap` is broadcast to its peers' shape for you.

## Reporting a bug

Most failures on this page reproduce with one `HiPrim` and no Quax. If yours does
not, it is a Quax bug: please open an issue with the JAX version.
