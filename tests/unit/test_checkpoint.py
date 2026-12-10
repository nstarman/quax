"""`jax.checkpoint` *inside* `quaxify`: the `remat_p` rule."""

import jax
import jax.numpy as jnp
import pytest

import quax
from quax.examples.lora import LoraArray
from quax.examples.unitful import meters, Unitful
from quax.examples.zero import Zero


def _remat_eqns(jaxpr):
    return [e for e in jaxpr.eqns if e.primitive.name.startswith("remat")]


def test_a_value_flows_through_checkpoint():
    """This used to materialise the value, which `Unitful` refuses to do."""
    f = quax.quaxify(jax.checkpoint(lambda a: a * a))
    x = Unitful(jnp.arange(3.0), meters)

    out = f(x)

    assert isinstance(out, Unitful)
    assert out.units == {meters: 2}
    assert jnp.array_equal(out.array, jnp.arange(3.0) ** 2)


def test_the_body_is_still_checkpointed():
    """The rule re-checkpoints the quaxified body rather than inlining it."""
    f = quax.quaxify(jax.checkpoint(lambda a: a * a))
    jaxpr = jax.make_jaxpr(f)(Unitful(jnp.arange(3.0), meters))

    (eqn,) = _remat_eqns(jaxpr)
    assert eqn.params["prevent_cse"]


@pytest.mark.parametrize("prevent_cse", [True, False])
def test_params_are_kept(prevent_cse):
    policy = jax.checkpoint_policies.nothing_saveable
    f = quax.quaxify(
        jax.checkpoint(lambda a: a * a, prevent_cse=prevent_cse, policy=policy)
    )
    jaxpr = jax.make_jaxpr(f)(Unitful(jnp.arange(3.0), meters))

    (eqn,) = _remat_eqns(jaxpr)
    assert eqn.params["prevent_cse"] == prevent_cse
    assert eqn.params["policy"] is policy


def test_checkpoint_under_jit_and_grad():
    lora = LoraArray(jnp.ones((3, 3)), rank=1, key=jax.random.key(0))
    body = lambda w, v: jnp.sum(w @ v)  # noqa: E731

    expected = jax.grad(quax.quaxify(body), argnums=1)(lora, jnp.ones(3))
    f = quax.quaxify(jax.checkpoint(body))
    got = jax.jit(jax.grad(f, argnums=1))(lora, jnp.ones(3))

    assert jnp.allclose(got, expected)


def test_grad_inside_quaxify_of_checkpoint():
    f = quax.quaxify(jax.grad(jax.checkpoint(lambda z, v: jnp.sum(z + v)), argnums=1))
    out = f(Zero((3,), jnp.float32), jnp.ones(3))
    assert jnp.array_equal(out, jnp.ones(3))
