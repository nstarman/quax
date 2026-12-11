# How to use a custom kernel with a Quax type

You have a hand-written kernel (Pallas, Triton, CUDA, or anything else behind an
XLA custom call) and a Quax type, and you want them to work together. There are
three ways they meet. Most of the time you want the first.

The examples run on CPU through Pallas's `interpret=True`. Drop that argument to
run the kernels on a GPU or TPU.

## What Quax sees

Every route to a custom kernel ends in a single primitive in the jaxpr:

| Kernel source | Primitive |
|---|---|
| `jax.experimental.pallas.pallas_call` (TPU, GPU, or CPU with `interpret=True`) | `pallas_call` |
| `jax.ffi.ffi_call` (a CUDA or C++ handler registered with `jax.ffi.register_ffi_target`) | `ffi_call` |
| `jax_triton.triton_call` | `triton_kernel_call` |
| A kernel exposed by a PJRT plugin, such as one for Apple GPUs | that plugin's custom-call primitive |

Quax has no rule for any of these, so the [default rule](../tutorials/default_rules.md)
applies: every `quax.Value` input is materialised, and the kernel runs on plain
arrays.

```python
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

import quax
from quax.examples import zero


def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]


def pallas_add(x, y):
    out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
    return pl.pallas_call(add_kernel, out_shape=out_shape, interpret=True)(x, y)


z = zero.Zero((2, 4), jnp.float32)
out = quax.quaxify(pallas_add)(z, jnp.ones((2, 4)))
print(type(out).__name__)  # ArrayImpl: the Zero was materialised
```

A type whose `materialise` raises, such as `LoraArray(allow_materialise=False)`,
raises here too.

So a kernel never sees your type's structure. Do not register a rule on
`pallas_call` or `ffi_call` themselves to change that: their parameters describe
memory references and a launch grid, not array semantics, so there is no general
rule to write.

## Implement a rule with a kernel

Register the rule on the operation your type changes, such as `dot_general_p`,
and call the kernel from the rule body on your type's leaves. Rule bodies run
outside the Quax trace, so the kernel call is ordinary JAX: `jit`, `vmap` and
`grad` behave exactly as they would without Quax.

This fuses a LoRA matmul, `x @ (W + AB)`, into one kernel:

```python
import equinox as eqx
from typing import Any
from quax.examples import lora


def _lora_kernel(x_ref, w_ref, a_ref, b_ref, o_ref):
    x = x_ref[...]
    o_ref[...] = x @ w_ref[...] + (x @ a_ref[...]) @ b_ref[...]


def _fused(x, w, a, b):
    out_shape = jax.ShapeDtypeStruct((x.shape[0], w.shape[1]), x.dtype)
    return pl.pallas_call(_lora_kernel, out_shape=out_shape, interpret=True)(x, w, a, b)


# `pallas_call` has no reverse-mode rule of its own, so give it one.
@jax.custom_vjp
def fused_lora_matmul(x, w, a, b):
    return _fused(x, w, a, b)


def _fused_fwd(x, w, a, b):
    return _fused(x, w, a, b), (x, w, a, b)


def _fused_bwd(res, g):
    x, w, a, b = res
    gb = g @ b.T
    return (g @ w.T + gb @ a.T, x.T @ g, x.T @ gb, (x @ a).T @ g)


fused_lora_matmul.defvjp(_fused_fwd, _fused_bwd)


class KernelLora(lora.LoraArray):
    pass


@quax.register(jax.lax.dot_general_p, precedence=1)
def dot_general_array_kernellora(
    x: jax.Array, y: KernelLora, *, dimension_numbers: Any, **kw: Any
) -> jax.Array:
    # A real rule would check `dimension_numbers` and fall back for anything
    # other than a plain 2D matmul.
    return fused_lora_matmul(x, y.w, y.a, y.b)


x = jax.random.normal(jax.random.key(0), (8, 16))
w = KernelLora(jax.random.normal(jax.random.key(1), (16, 4)), rank=2, key=jax.random.key(2))

matmul = quax.quaxify(lambda x, w: x @ w)
print(jax.jit(matmul)(x, w).shape)  # (8, 4), from one pallas_call

grads = eqx.filter_grad(lambda w, x: jnp.sum(matmul(x, w) ** 2))(w, x)
print(grads.a.shape)  # (16, 2): the gradient reaches the adapter through the kernel
```

This is also how a kernel takes a Quax value as input: through its leaves. The
type carries the structure, and the rule decides how to lay its leaves out for
the kernel.

## Give the kernel its own primitive

If you want other types to be able to intercept the kernel call itself, put the
kernel behind a primitive of your own and lower it to the kernel. Quax can then
dispatch on it like any built-in primitive:

```python
from jax.extend.core import Primitive
from jax.interpreters import mlir

fused_add_p = Primitive("fused_add")
fused_add_p.def_impl(pallas_add)
fused_add_p.def_abstract_eval(lambda x, y: jax.core.ShapedArray(x.shape, x.dtype))
mlir.register_lowering(fused_add_p, mlir.lower_fun(pallas_add, multiple_results=False))


def fused_add(x, y):
    return fused_add_p.bind(x, y)


@quax.register(fused_add_p)
def fused_add_zero_array(x: zero.Zero, y: jax.Array) -> jax.Array:
    return y  # adding a known zero skips the kernel entirely


y = jnp.ones((2, 4))
print(quax.quaxify(fused_add)(z, y))  # no kernel in the jaxpr
```

You then own the primitive's JVP, transpose and batching rules, as for any
custom primitive. If the type should also have a lowering of its own, see
[Quax and hijax](../explanation/hijax.md).

## Use a Quax type inside a kernel

A Pallas kernel body is traced as ordinary JAX on the values it loads from its
refs, and `quaxify` only emits standard primitives. So a Quax type can be used
inside a kernel, as long as only plain arrays are stored back:

```python
from quax.examples.unitful import kilograms, meters, Unitful


def moment_kernel(m_ref, r_ref, o_ref):
    m = Unitful(m_ref[...], kilograms)
    r = Unitful(r_ref[...], meters)
    o_ref[...] = quax.quaxify(lambda m, r: m * r * r)(m, r).array


masses = jnp.ones((2, 4))
out_shape = jax.ShapeDtypeStruct(masses.shape, masses.dtype)
print(pl.pallas_call(moment_kernel, out_shape=out_shape, interpret=True)(masses, masses))
```

Whether it compiles for a real backend depends on that backend supporting the
primitives your rules emit, which is the usual Pallas constraint.

## Sharp bits

- **Differentiate through `custom_vjp`.** `pallas_call` supports no general
  reverse-mode autodiff. Wrap a kernel you want gradients through in
  `jax.custom_vjp`, as above.
- **Call a `custom_vjp` kernel from a rule, not on a `Value`.** If a `Value` is
  passed straight into a `custom_vjp` function, the fwd and bwd rules run under
  the Quax trace (see [Autodiff](../explanation/autodiff.md)). The forward pass works: the
  kernel materialises its input. But a bwd rule written for plain arrays returns
  a plain-array cotangent for a `Value` input, and JAX rejects it because the
  cotangent must have the `Value`'s structure. Calling the kernel from a rule on
  the leaves avoids this.
- **`vmap` adds a grid dimension.** Batching a `pallas_call` turns the batch axis
  into an extra grid axis. This is correct, but check the performance.
