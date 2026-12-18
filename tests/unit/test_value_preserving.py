"""Primitives that return their operands unchanged keep a `Value`'s type.

`lax.stop_gradient`, `lax.optimization_barrier`, `checkpoint_name` and a copy
are bound on each array of a `Value`, rather than materialising it (which
`LoraArray` refuses, and which would turn a `Zero` into a dense array).
"""

import jax
import jax.numpy as jnp
import pytest
from jax.ad_checkpoint import checkpoint_name

import quax
from quax.examples.lora import LoraArray
from quax.examples.unitful import meters, Unitful
from quax.examples.zero import Zero


IDENTITIES = {
    "stop_gradient": jax.lax.stop_gradient,
    "optimization_barrier": lambda v: jax.lax.optimization_barrier((v, 2.0))[0],
    "checkpoint_name": lambda v: checkpoint_name(v, "a"),
    "copy": lambda v: jnp.array(v, copy=True),
}


@pytest.fixture
def lora(getkey):
    return LoraArray(jnp.eye(3), rank=1, key=getkey())


@pytest.mark.parametrize("fn", IDENTITIES.values(), ids=IDENTITIES)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_lora_keeps_its_type(fn, jit, lora):
    f = quax.quaxify(fn)
    out = (jax.jit(f) if jit else f)(lora)

    assert isinstance(out, LoraArray)
    for got, want in zip(jax.tree.leaves(out), jax.tree.leaves(lora), strict=True):
        assert jnp.array_equal(got, want)


@pytest.mark.parametrize("fn", IDENTITIES.values(), ids=IDENTITIES)
def test_zero_stays_symbolic(fn):
    out = quax.quaxify(fn)(Zero((3,), jnp.float32))

    assert isinstance(out, Zero)
    assert out.shape == (3,)


@pytest.mark.parametrize("fn", IDENTITIES.values(), ids=IDENTITIES)
def test_static_fields_are_kept(fn):
    out = quax.quaxify(fn)(Unitful(jnp.arange(3.0), meters))

    assert isinstance(out, Unitful)
    assert out.units == {meters: 1}


def test_stop_gradient_stops_every_array(getkey):
    lora = LoraArray(jnp.eye(3), rank=1, stop_gradient=False, key=getkey())

    def loss(stop):
        def f(v):
            return jnp.sum((jax.lax.stop_gradient(v) if stop else v) @ jnp.ones(3))

        return lambda a: quax.quaxify(f)(a)

    stopped = jax.tree.leaves(jax.grad(loss(stop=True))(lora))
    live = jax.tree.leaves(jax.grad(loss(stop=False))(lora))

    assert all(jnp.all(g == 0) for g in stopped)
    assert any(jnp.any(g != 0) for g in live)


def test_stop_gradient_leaves_integer_arrays_alone():
    """As `lax.stop_gradient` does: an integer array has no gradient to stop."""
    jaxpr = jax.make_jaxpr(quax.quaxify(jax.lax.stop_gradient))(
        Unitful(jnp.arange(3), meters)
    )

    assert all(e.primitive.name != "stop_gradient" for e in jaxpr.eqns)


def test_optimization_barrier_is_one_barrier(lora):
    """Every array of every operand goes through the same barrier."""
    jaxpr = jax.make_jaxpr(
        quax.quaxify(lambda v, x: jax.lax.optimization_barrier((v, x)))
    )(lora, jnp.ones(3))

    (eqn,) = [e for e in jaxpr.eqns if e.primitive.name == "optimization_barrier"]
    assert len(eqn.invars) == 4  # the LoRA's three arrays, and `x`


def test_name_policy_saves_a_named_value(lora):
    """A name-based remat policy works on a type that refuses to materialise."""
    policy = jax.checkpoint_policies.save_only_these_names("w")

    def body(v):
        return jnp.sin(checkpoint_name(v @ jnp.ones(3), "w"))

    f = quax.quaxify(jax.checkpoint(body, policy=policy))
    out = f(lora)

    dense = lora._w + lora.a @ lora.b
    assert jnp.allclose(out, jnp.sin(dense @ jnp.ones(3)))
