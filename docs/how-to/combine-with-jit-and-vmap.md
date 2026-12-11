# How to combine `quaxify` with `jit`, `vmap` and `grad`

`quaxify` is a JAX transform, so it nests with the others in either order. This
guide shows which order to choose for each.

## Put `jit` outermost

`quaxify` costs Python time on every call: it installs a trace, walks the program
primitive by primitive, and allocates as it goes. That cost is per call and
roughly independent of array size, so it dominates small operations.

`jax.jit` on the outside pays it once, at compile time:

```python
import jax
import jax.numpy as jnp
import quax

# Preferred: jit sees the whole quaxified computation.
fast = jax.jit(quax.quaxify(jnp.add))

# Also correct, but the dispatch runs on every call.
slow = quax.quaxify(jax.jit(jnp.add))
```

Both give the same answer. The first compiles the dispatch away; the second
re-enters the Quax trace on every call. Because the difference is a fixed cost
per call, the gap is widest for small arrays and closes as arrays get larger.

## Put `vmap` in either order

`quaxify(vmap(f))` and `vmap(quaxify(f))` do the same thing. Pick whichever
describes what you mean.

## Put `quaxify` inside `grad` to keep your type

`grad(quaxify(f))` and `quaxify(grad(f))` give the same numbers but differ in the
type of the gradient. Whichever side of the `quaxify` boundary the
differentiation happens on decides it:

```python
from typing import Any

import equinox as eqx
from jaxtyping import ArrayLike


class Tracked(quax.ArrayValue):
    array: jax.Array = eqx.field(converter=jnp.asarray)

    def materialise(self):
        return self.array

    def aval(self):
        return jax.typeof(self.array)


@quax.register(jax.lax.mul_p)
def mul_tracked(x: Tracked, y: Tracked | ArrayLike, **kw: Any) -> Tracked:
    return Tracked(jax.lax.mul_p.bind(x.array, getattr(y, "array", y), **kw))


def square_sum(z):
    return jnp.sum(z * z)


t = Tracked(jnp.asarray([2.0, 3.0]))

print(type(jax.grad(quax.quaxify(square_sum))(t)).__name__)  # Tracked
print(type(quax.quaxify(jax.grad(square_sum))(t)).__name__)  # ArrayImpl
```

If you want the gradient to be your type, put `quaxify` on the inside. The
cotangent then matches the primal you passed in.

If you want a plain-array gradient, put `quaxify` on the outside.

## See also

- [Autodiff](../explanation/autodiff.md) covers what a gradient of your type
  carries, and what it cannot.
- [Control flow](../explanation/control-flow.md) covers `lax.cond`, `lax.scan`
  and the loops.
