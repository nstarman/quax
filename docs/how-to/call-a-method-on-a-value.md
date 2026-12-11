# How to call a method on a `Value`

A method on your `quax.Value` subclass is ordinary code. Its operations dispatch
to your rules only while a `quaxify` trace is installed, so call the method
across a `quaxify` boundary.

Outside one, the operators have nothing to hook into:

```python
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import quax
from jaxtyping import ArrayLike


class Tracked(quax.ArrayValue):
    array: jax.Array = eqx.field(converter=jnp.asarray)

    def materialise(self):
        return self.array

    def aval(self):
        return jax.typeof(self.array)

    def doubled(self):
        return self * 2.0


@quax.register(jax.lax.mul_p)
def mul_tracked(x: Tracked, y: Tracked | ArrayLike, **kw: Any) -> Tracked:
    return Tracked(jax.lax.mul_p.bind(x.array, getattr(y, "array", y), **kw))


try:
    Tracked(jnp.ones(2)).doubled()
except TypeError as e:
    print(e)  # unsupported operand type(s) for *: 'Tracked' and 'float'
```

Quaxify the method as you would any other function. `quax.quaxify(Type.method)`
takes the instance as its first argument, like the unbound function it is:

```python
out = quax.quaxify(Tracked.doubled)(Tracked(jnp.ones(2)))
print(type(out).__name__, out.array)  # Tracked [2. 2.]
```

If users of your type will call its methods directly, quaxify inside the method
body instead, so the boundary travels with the method.
