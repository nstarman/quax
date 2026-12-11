# Quickstart

Add low-rank adapters to an Equinox linear layer and run it, without changing the
function that calls the layer.

Install Quax:

```
pip install quax
```

Quax runs on any JAX backend. To use an Apple Silicon GPU, also install
[jax-graft](https://github.com/dfm/jax-graft) (`pip install jax-graft`). It
does not support every JAX operation yet; `eig`, for example, is missing.
Apple's own [jax-metal](https://developer.apple.com/metal/jax/) plugin has not
been updated since JAX 0.4.34 and fails on the JAX versions Quax supports.

Start from any JAX program. Here it is the forward pass through a linear layer:

```python
import equinox as eqx
import jax.random as jr
import quax
import quax.examples.lora as lora

key1, key2, key3 = jr.split(jr.key(0), 3)
linear = eqx.nn.Linear(10, 12, key=key1)
vector = jr.normal(key2, (10,))


def run(model, x):
    return model(x)


print(run(linear, vector).shape)  # (12,)
```

Replace the layer's weight with a `LoraArray`. `loraify` does this for every
`eqx.nn.Linear` in a model:

```python
lora_linear = lora.loraify(linear, rank=2, key=key3)
print(type(lora_linear.weight).__name__)  # LoraArray
```

Call the *unchanged* `run`, wrapped in `quax.quaxify`:

```python
out = quax.quaxify(run)(lora_linear, vector)
print(out.shape)  # (12,)
```

The matmul inside the layer was dispatched to the LoRA rule, which computes
`Wx + ABx` without forming `W + AB`. `run` was not edited.

To learn how this works on a type whose effect you can see, go to the tutorial
[Use a Quax type](../tutorials/use-a-quax-type.md).
