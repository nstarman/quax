# Explanation

Background for reading away from the keyboard: why Quax behaves as it does. Read
these in order if you want the whole model; each stands alone if you came for
one question.

If you have a task to finish, the [how-to guides](../how-to/index.md) are
quicker.

The terms these pages use are defined in the
[glossary](../reference/glossary.md).

## How Quax works

1. [How quaxify works](how-quaxify-works.md). Dispatch on primitives, the
   fallback to plain arrays, and the three methods of a `Value`.
2. [Autodiff](autodiff.md). Why a gradient keeps your type, and why it carries
   the primal's metadata rather than the derivative's.
3. [Control flow](control-flow.md). Why `jit`, `cond` and the loops are
   re-traced, and why a loop carry cannot change its metadata.
4. [Sharp bits](sharp-bits.md). Where Quax stops being transparent, and what that
   looks like.

## Quax and hijax

- [Quax and hijax](hijax.md). When to use Quax, JAX's hijax, or both.
- [Why Quax is not built on hijax](why-not-built-on-hijax.md). The design
  reasoning behind how the two fit together.
