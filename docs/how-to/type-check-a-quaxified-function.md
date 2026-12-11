# How to type-check a quaxified function

Inside a `quaxify`, your function is not handed your `Value`. It is handed a
tracer, and the tracer presents as a plain array:

```python
import jax
import jax.numpy as jnp
import quax
from quax.examples.unitful import meters, Unitful


def peek(x):
    print(type(x).__name__)  # _QuaxTracer
    print(jax.typeof(x))  # float32[1]
    return x


quax.quaxify(peek)(Unitful(jnp.asarray([1.0]), meters))
```

So a runtime type checker such as jaxtyping sees `f32[1]` where you wrote
`Unitful`, and rejects the call.

## Annotate the array, not your type

On a function that runs inside `quaxify`, annotate what the body works with:

```python
import beartype
from jaxtyping import Array, Float, jaxtyped


@jaxtyped(typechecker=beartype.beartype)
def double(x: Float[Array, "..."]) -> Float[Array, "..."]:
    return x * 2.0


out = quax.quaxify(double)(Unitful(jnp.asarray([1.0]), meters))
print(type(out).__name__, out.units)  # Unitful {m: 1}
```

Your type is what crosses the `quaxify` boundary, and it still comes back out.

## Annotate with your type outside `quaxify`

Use your `Value` type in annotations only on functions that receive it outside a
`quaxify`: a constructor, a function that calls `quax.quaxify` itself, or a rule
registered with [`quax.register`][].
