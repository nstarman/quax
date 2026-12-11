# Is Quax right for you?

Find your situation in the first column. Each row names the part of Quax that
handles it and the page to read next.

## What you have

| You have | Use | Read more |
|---|---|---|
| A function you did not write (`jnp`, a solver, someone's model) and values that carry more than an array does | `quax.quaxify` around the function, and a `quax.ArrayValue` type for the values | [Use a Quax type](../tutorials/use-a-quax-type.md) |
| An Equinox model you want to fine-tune with low-rank adapters | `quax.examples.lora.loraify` | [Quickstart](quickstart.md) |
| Arrays with physical units | `quax.examples.unitful.Unitful`, or [unxt](https://github.com/GalacticDynamics/unxt), which is built on Quax | [Use a Quax type](../tutorials/use-a-quax-type.md) |
| Symbolic zeros, sparse, tridiagonal or named-axis arrays | the matching module in `quax.examples` | [Example libraries](../reference/examples.md) |
| A gradient that comes out `nan` although the function is smooth | a `Value` that defers the singular step | [How to recover a NaN gradient](../how-to/recover-a-nan-gradient.md) |
| A hand-written kernel (Pallas, Triton, an FFI call) | a rule that calls the kernel on your type's leaves | [How to use a custom kernel](../how-to/use-a-custom-kernel.md) |
| Two libraries' Quax types meeting in one call | `quaxify`'s `filter_spec`, with one `quaxify` per library | [How to quaxify only some arguments](../how-to/quaxify-part-of-a-function.md) |
| A new type that no existing code has to run on: a mutable cell, a log, a handle | JAX's own [hijax](https://docs.jax.dev/en/latest/301/hijax-types.html), without Quax | [Quax and hijax](../explanation/hijax.md#which-should-you-use) |
| Plain arrays, and nothing extra to carry | nothing here: plain JAX already does it | |

## What you want

| You want | Quax gives | Read more |
|---|---|---|
| Existing code to keep your type from end to end | a rule for each primitive on the path; anything else falls back to a plain array | [How quaxify works](../explanation/how-quaxify-works.md) |
| An error, not a silent plain array, when your type would be lost | a `materialise` method that raises | [Sharp bits](../explanation/sharp-bits.md) |
| A gradient that is your type, not a plain array | `jax.grad(quax.quaxify(f))` | [How to combine quaxify with other transforms](../how-to/combine-with-jit-and-vmap.md) |
| Metadata that changes under differentiation, such as a gradient per metre | a hijax value inside a `quax.experimental.hijax.HiValue` | [How to transform metadata under autodiff](../how-to/transform-metadata-under-autodiff.md) |
| Compiled code with no dispatch cost per call | `jax.jit(quax.quaxify(f))` | [How to combine quaxify with other transforms](../how-to/combine-with-jit-and-vmap.md) |
| An array-ish type of your own | a `quax.ArrayValue` subclass, and `quax.register` rules | [Custom rules](../tutorials/custom_rules.ipynb) |

## What it does not do

- It cannot see an array a library allocates from a shape, such as
  `jnp.zeros(...)` or `jnp.zeros_like(x)`. Your type does not survive into that
  array. See [Sharp bits](../explanation/sharp-bits.md#a-value-went-in-and-a-plain-array-came-out).
- It does not change metadata under differentiation: a gradient carries the
  metadata of the value it belongs to. See
  [Autodiff](../explanation/autodiff.md#metadata-on-a-cotangent-is-the-primals).
- A loop carry cannot change its metadata from one iteration to the next. See
  [Control flow](../explanation/control-flow.md#the-loop-carry-constraint).
- It does not cover the whole of `jnp` for your type. You write a rule for each
  primitive you need, and the rest fall back.

## What it costs

- Dependencies: JAX, Equinox, plum and jaxtyping. The supported versions are in
  [`pyproject.toml`](https://github.com/nstarman/quax/blob/main/pyproject.toml).
- Global state: `quax.register` adds to one process-wide dispatch table, so a
  rule you register applies to everyone in the process. See
  [How to resolve an ambiguous rule](../how-to/resolve-an-ambiguous-rule.md#if-the-clash-is-between-two-libraries).
- Python time on every call, unless `jax.jit` is on the outside. See
  [How to combine quaxify with other transforms](../how-to/combine-with-jit-and-vmap.md#put-jit-outermost).
- For a type of your own, one rule per primitive you want it to keep its type
  through.
