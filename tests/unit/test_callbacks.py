"""Callbacks inside `quaxify` hand the callback each `Value` as itself."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.experimental import io_callback

import quax
from quax.examples.lora import LoraArray
from quax.examples.unitful import meters, Unitful
from quax.examples.zero import Zero


def _values():
    lora = LoraArray(jnp.ones((2, 2)), rank=1, key=jax.random.key(0))
    lora = eqx.tree_at(lambda x: x.b, lora, jnp.ones_like(lora.b))
    return {
        "unitful": Unitful(jnp.array([1.0, 2.0]), meters),
        "lora": lora,
        "zero": Zero((2,), jnp.float32),
    }


VALUES = _values()
RESULT = jax.ShapeDtypeStruct((), jnp.float32)


def _check_same(seen, value):
    assert type(seen) is type(value)
    for a, b in zip(jax.tree.leaves(seen), jax.tree.leaves(value), strict=True):
        assert jnp.array_equal(a, b)


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_debug_callback_sees_the_value(name, jit):
    value, seen = VALUES[name], []

    def body(x):
        jax.debug.callback(seen.append, x)
        return x

    f = quax.quaxify(body)
    (jax.jit(f) if jit else f)(value)
    jax.effects_barrier()

    (one,) = seen
    _check_same(one, value)


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("which", ["pure", "io"])
def test_a_value_returning_callback_sees_the_value(name, jit, which):
    value, seen = VALUES[name], []

    def host(x):
        seen.append(x)
        return jnp.float32(len(jax.tree.leaves(x)))

    def body(x):
        if which == "pure":
            return jax.pure_callback(host, RESULT, x)
        return io_callback(host, RESULT, x)

    f = quax.quaxify(body)
    out = (jax.jit(f) if jit else f)(value)

    assert out == len(jax.tree.leaves(value))
    _check_same(seen[-1], value)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_debug_print_formats_the_value(capfd, jit):
    def body(x):
        jax.debug.print("x={x} k={k}", x=x, k=3)
        return x

    f = quax.quaxify(body)
    (jax.jit(f) if jit else f)(VALUES["unitful"])
    jax.effects_barrier()

    out = capfd.readouterr().out
    assert "x=Unitful(" in out
    assert "units={m: 1}" in out
    assert "k=3" in out


def test_a_callback_under_vmap_outside_quaxify():
    seen = []

    def body(x):
        jax.debug.callback(seen.append, x)
        return x

    arr = jnp.arange(4.0).reshape(2, 2)
    jax.vmap(lambda a: quax.quaxify(body)(Unitful(a, meters)))(arr)
    jax.effects_barrier()

    assert all(type(s) is Unitful for s in seen)
    assert sorted(float(s.array.sum()) for s in seen) == [1.0, 5.0]


def test_a_callback_under_grad_outside_quaxify():
    seen = []

    def body(x):
        jax.debug.callback(seen.append, x)
        return x * x

    def loss(a):
        return quax.quaxify(body)(Unitful(a, meters)).array.sum()

    grad = jax.grad(loss)(jnp.array([1.0, 2.0]))

    jax.effects_barrier()
    assert jnp.allclose(grad, jnp.array([2.0, 4.0]))
    assert type(seen[0]) is Unitful


def test_the_rebuilt_callback_is_equal_across_calls():
    """JAX caches an eager primitive by its parameters, the callback included: an
    equal callback for equal operands lets it reuse the compilation.
    """

    def host(_):
        return jnp.float32(1)

    def trace():  # a new function each time, so nothing is reused
        f = quax.quaxify(lambda x: jax.pure_callback(host, RESULT, x))
        return jax.make_jaxpr(f)(VALUES["unitful"])

    first, second = trace(), trace()
    (a,), (b,) = first.eqns, second.eqns

    assert a.params["callback"] is not b.params["callback"]
    assert a.params["callback"] == b.params["callback"]
    assert hash(a.params["callback"]) == hash(b.params["callback"])
