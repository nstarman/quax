# What Quax does

Quax runs JAX code you did not write on array-ish objects it was never written
for.

You hand `quax.quaxify` a function, and you get back a function that accepts
your own types wherever the original accepted arrays. Call it with a low-rank
weight matrix, a symbolic zero, an array tagged with physical units, or a sparse
matrix, and the function runs unchanged. What comes out is your type again,
wherever your type knew how to handle the operations along the way.

<!--- skip: next -->
```python
quax.quaxify(fn)(my_value, plain_array)  # -> whatever fn returns, with your types inside
```

## The mental model

Think of `quaxify` the way you think of `jax.vmap`. `vmap` takes a program and
reinterprets each operation as its batched version. `quaxify` takes a program and
reinterprets each operation according to the types you passed in.

Every JAX program, however large, bottoms out in a few hundred primitive
operations: multiply, add, sum, matmul. Quax intercepts those. For each one that
touches your type, it looks for a rule you registered for that combination of
types. If there is one, it runs. If there is not, your value is turned into a
plain array and ordinary JAX carries on. So you write rules for the operations
you care about, and everything else keeps working.

That is what lets a LoRA matrix rewrite `(W + AB)v` into the cheaper `Wv + ABv`,
or a units type refuse to add metres to seconds, inside code whose author never
heard of either.

## What you get back

- **Your type, where your rules reached.** A `quax.ArrayValue` subclass is an
  [Equinox](https://github.com/patrick-kidger/equinox) module, so it is a pytree.
  It passes through `jax.jit`, `jax.grad`, `jax.vmap` and the control-flow
  primitives, and the gradient of a quaxified function comes back as your type.
- **A plain array, where they did not.** This is deliberate, and a type can opt
  out of it by refusing to be turned into a plain array.

Quax ships several working types in `quax.examples`: LoRA, physical units,
symbolic zeros, sparse and structured matrices, named axes and PRNG keys. Most
people start by using one of those, and some go on to write their own.

## Where to next

- [Is Quax right for you?](is-it-right.md) matches your situation to the part of
  Quax that handles it.
- [Quickstart](quickstart.md) runs a LoRA example in a few lines.
- [How quaxify works](../explanation/how-quaxify-works.md) is the full version of
  the model above.
