# Compensated float-float arithmetic

Some hardware has no fast float64. TPUs emulate it, Apple GPUs (through
[jax-graft](https://github.com/dfm/jax-graft)) have none, and consumer NVIDIA
GPUs run it at 1/32 or 1/64 of the float32 rate. The classic workaround is
*float-float* (or "double-float32") arithmetic: store each number as an
unevaluated sum `hi + lo` of two float32s, and use error-free transformations
(Knuth's TwoSum, Dekker's TwoProduct) so that the pair carries about 48 bits of
significand, roughly 14 decimal digits.

This page answers one question: **can that be a dtype, or does it have to be a
Quax type?** It then describes the prototype in `quax.examples.doublefloat`,
what it measured, and the sharp bits found along the way.

## Can it be a dtype?

There are three places a "float-float" could live.

**A real dtype, like the `ml_dtypes` ones.** `ml_dtypes` (bfloat16, the float8s,
int4) only defines the NumPy side. JAX accepts one of those dtypes because XLA
already has a matching `PrimitiveType` (`BF16`, `F8E4M3FN`, `S4`, ...) and every
backend knows how to compile ops on it. There is no hook to add a
`PrimitiveType` from Python, and a structured NumPy dtype such as
`[("hi", f4), ("lo", f4)]` is rejected outright by `jnp.asarray`. So a true
float-float dtype is an upstream XLA change: a new primitive type, plus a pass
that expands each op on it into float32 pairs on every backend. That is
plausible as an XLA feature (it is how XLA already handles some narrow float
types), but nothing that can be shipped as a library.

**A JAX extended dtype or a hijax type.** JAX has two extension points for
types it does not natively know. Extended dtypes (`jax.dtypes.extended`, the
mechanism behind `jax.random.key`) are private API, and every existing
primitive rejects them: `key + key` raises `add does not accept dtype
key<fry>`. [Hijax](hijax.md) is the public, experimental successor, and it
behaves the same way by design: a hi type gets only the primitives you write for
it. Either route gives a type that shows up honestly in jaxprs, but no existing
`jnp` code runs on it.

**A Quax `ArrayValue`.** A pytree holding two float32 arrays, with a rule per
primitive. Existing code (`jnp.sum`, `x @ y`, `jnp.where`, a solver you did not
write) runs on it unchanged, and anything without a rule fails loudly rather
than quietly rounding.

| | Real dtype | Extended dtype / hijax | Quax `ArrayValue` |
|---|---|---|---|
| Can ship as a library today | No (needs XLA) | Yes (hijax is experimental) | Yes |
| Existing `jnp`/`lax` code runs on it | Yes, once XLA supports it | No | Yes |
| Type visible in the jaxpr | Yes | Yes | No, it is two `f32` arrays |
| `jit`, `vmap`, `grad` | Native | Rules you write per transform | Free, via the rules' `jnp` bodies |
| Who writes the arithmetic | XLA | You, per primitive | You, per primitive |

So for now, the answer is Quax, optionally with hijax underneath if the type
needs to be visible in jaxprs (see [the leaf-hybrid pattern](hijax.md)).

## The prototype

`quax.examples.doublefloat.DoubleFloat` has two fields, `hi` and `lo`, and
reports itself to JAX as a float32 array of the same shape:

```python
import jax, jax.numpy as jnp, numpy as np, quax
from quax.examples.doublefloat import DoubleFloat

x = DoubleFloat.from_float64(np.linspace(0.5, 2.0, 1000))
y = jax.jit(quax.quaxify(lambda x: jnp.sum(3 * x**3 + x / (x + 1))))(x)
y.to_float64()   # agrees with a float64 reference to ~1e-15 here
```

It has rules for `add`, `sub`, `mul`, `div`, `neg`, `abs`, `sqrt`,
`integer_pow`, the six comparisons, `reduce_sum` (a pairwise tree of
compensated adds), `dot_general` (exact products, then a compensated sum), the
structural ops (`reshape`, `transpose`, `broadcast_in_dim`, `slice`, `squeeze`,
`rev`, `concatenate`, `select_n`), `convert_element_type`, and `add_any` for
autodiff. Addition and multiplication follow the "accurate" double-word
algorithms of Joldes, Muller and Popescu (2017).

Measured on XLA:CPU with JAX 0.10.2, relative to a float64 reference:

| Operation | float32 | `DoubleFloat` |
|---|---|---|
| `x + y`, `x * y`, `x / y`, `sqrt(x)` | ~1e-7 | ~1e-14 |
| `x - y` with cancellation | 1e-3 | 7e-15 |
| `jnp.sum` of 10^6 values near 1e3 | 3e-8 | 6e-16 |
| 64×128 @ 128×32 matmul (max abs error) | 1e-5 | 2e-13 |

Transforms:

- `jit` and `vmap` work unchanged.
- **Put `quaxify` outside `grad`** to get float-float gradients:
  `quax.quaxify(jax.grad(f))(x)` returns a `DoubleFloat` gradient accurate to
  ~1e-14. `jax.grad(quax.quaxify(f))` instead differentiates the float-float
  algorithm itself; its cotangent has separate `hi` and `lo` partials, each
  only float32-accurate.

## Sharp bits

### XLA contracts `a * b + c` into an FMA

This is the important one. Error-free transformations depend on each product
being rounded to float32 before it is added or subtracted. XLA:CPU emits its
fused kernels with LLVM's "contract" flag, so inside one `jit` a rounded product
feeding an add may become a fused multiply-add. On x86, `jit(lambda a, b, c: a
* b + c)` disagrees with the unfused result in about 20% of elements, and the
first version of the prototype lost seven digits on `x * x` under `jit` (but not
eagerly). None of `lax.optimization_barrier`, `lax.reduce_precision`, or an
int32 bitcast round trip survives optimisation; a data-dependent select does:

```python
def _rounded(x):
    return jnp.where(jnp.isnan(x), jnp.float32(jnp.nan), x)
```

That works today on XLA:CPU, but it is a workaround, not a guarantee. GPU and
TPU backends need the same check (the test suite has an exactness test for
`two_sum`/`two_prod` under `jit` for exactly this reason). A real fix would be a
way to ask XLA for no contraction, or a `lax.fma` primitive, which would also
make TwoProduct a single instruction.

### It reports `float32`

`aval()` says `float32`, so code that branches on dtype sees float32. The main
victim is tolerances: a solver that uses `jnp.finfo(x.dtype).eps` will stop at
float32 accuracy. Reporting `float64` instead would fix that when x64 is
enabled, but it changes type promotion against real float64 arrays, and it is
not allowed when x64 is off. Which one is right is an open design question.

### Range is still float32

Float-float extends precision, not range: the exponent is float32's, so values
past ~3e38 overflow, and `lo` underflows sooner than `hi`. GPUs and TPUs that
flush subnormals to zero lose `lo` earlier still.

### Every function needs an algorithm

`materialise()` deliberately raises, so `jnp.exp(x)` is an error rather than a
silent float32 answer. Each transcendental (`exp`, `log`, `sin`, `pow`, ...)
needs its own float-float algorithm (argument reduction plus a polynomial, as
in the QD library). That is most of the work in a real library.

### Cost

Each float-float operation is 10 to 20 float32 operations. On a CPU with native
float64 it is a loss (an elementwise multiply was ~4× slower than float32 and
~2× slower than float64 here), so the point is hardware where float64 is
missing or slow. `dot_general` currently materialises the full broadcast
product, which is O(M·N·K) memory; a real version would block over K, which is
a natural fit for a Pallas kernel.
