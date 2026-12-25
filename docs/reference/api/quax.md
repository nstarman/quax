# quax

An end user of a library built on Quax needs only one thing from this section: the [`quax.quaxify`][] function.

::: quax.quaxify

---

A developer of a library built on Quax (e.g. if you wanted to write your own library analogous to `quax.examples.lora`) should additionally know about the following functionality.

!!! Info

    See also the [tutorials](../../tutorials/custom_rules.md) for creating your own array-ish Quax types.

::: quax.register

::: quax.dispatchable

::: quax.Value
    options:
        members:
            - batch_leaves
            - aval
            - default
            - materialise
            - lift_carry

### Implementing `aval()`

[`quax.Value.aval`][] must be pure. The two examples below show which fields that
requires to be static.

In practice, any **Python/static metadata** that `aval()` uses to determine shape or dtype (for example cached shapes, symbolic dimensions, or units) should be declared with `eqx.field(static=True)`. Array payload fields do not need `static=True` just because `aval()` reads their shape or dtype:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import quax


class MyArray(quax.ArrayValue):
    array: jax.Array
    # shape and dtype are derived from `array`, which is static in the sense
    # that JAX arrays are immutable — no eqx.field annotation needed here.

    def aval(self):
        return jax.core.ShapedArray(self.array.shape, self.array.dtype)

    def materialise(self):
        return self.array
```

If you store the shape separately (e.g. to support lazy or symbolic shapes), mark it static:

```python
class MyArray(quax.ArrayValue):
    data: jax.Array
    _shape: tuple[int, ...] = eqx.field(static=True)  # REQUIRED

    def aval(self):
        return jax.core.ShapedArray(self._shape, self.data.dtype)

    def materialise(self):
        return self.data
```

Forgetting `static=True` on a shape field causes JAX to attempt tracing through the integer — which raises an error long before any caching issue arises.

::: quax.ArrayValue
    options:
        members:
            - aval
            - materialise
            - shape
            - dtype
            - ndim
            - size
