# How-to guides

Solutions to specific problems, for people already using Quax. If you have never
used it, start with the [tutorials](../tutorials/index.md).

## Using Quax with the rest of JAX

- [How to combine `quaxify` with `jit`, `vmap` and `grad`](combine-with-jit-and-vmap.md)
- [How to call a method on a `Value`](call-a-method-on-a-value.md)
- [How to type-check a quaxified function](type-check-a-quaxified-function.md)
- [How to quaxify only some arguments](quaxify-part-of-a-function.md)

## Writing rules

- [How to resolve an ambiguous rule](resolve-an-ambiguous-rule.md)
- [How to recover a gradient JAX computes as NaN](recover-a-nan-gradient.md)
- [How to use a custom kernel with a Quax type](use-a-custom-kernel.md)

## Quax and hijax

- [How to transform metadata under autodiff](transform-metadata-under-autodiff.md)
- [How to build a hijax value from scratch](build-a-hijax-value.md)

## Not yet written

- **How to keep your type through a library that allocates its own buffers.**
  [Sharp bits](../explanation/sharp-bits.md#a-value-went-in-and-a-plain-array-came-out)
  says there is no general fix; a guide would collect the per-library ones.
