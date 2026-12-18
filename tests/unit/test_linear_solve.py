"""`lax.custom_linear_solve` and `custom_vmap` *inside* `quaxify`."""

import jax
import jax.numpy as jnp
import pytest

import quax
from quax.examples.unitful import meters, seconds, Unitful


def _solve(v, k=2.0):
    """`k x = v`, with the transposed solve, so reverse mode has a rule."""
    return jax.lax.custom_linear_solve(
        lambda t: k * t, v, lambda mv, r: r * k**-1, lambda mv, r: r * k**-1
    )


def _eqn_names(jaxpr):
    return [e.primitive.name for e in jaxpr.eqns]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_linear_solve_keeps_the_value(jit):
    b = Unitful(jnp.array([2.0, 4.0, 6.0]), meters)
    f = quax.quaxify(_solve)

    x = (jax.jit(f) if jit else f)(b)

    assert isinstance(x, Unitful)
    assert x.units == {meters: 1}
    assert jnp.allclose(x.array, jnp.array([1.0, 2.0, 3.0]))


def test_the_solve_is_still_custom():
    """`custom_linear_solve` is bound again, so its implicit derivative is kept."""
    b = Unitful(jnp.array([2.0, 4.0, 6.0]), meters)

    jaxpr = jax.make_jaxpr(quax.quaxify(_solve))(b)

    assert "custom_linear_solve" in _eqn_names(jaxpr)


def test_the_solution_may_have_other_metadata():
    """`k` in seconds: `x` is in metres per second, while `b` is in metres."""
    b = Unitful(jnp.array([2.0, 4.0]), meters)
    k = Unitful(jnp.asarray(2.0), seconds)

    x = quax.quaxify(_solve)(b, k)

    assert x.units == {meters: 1, seconds: -1}
    assert jnp.allclose(x.array, jnp.array([1.0, 2.0]))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_grad_through_the_solve(jit):
    def loss(arr):
        x = quax.quaxify(_solve)(Unitful(arr, meters))
        return jnp.sum(x.array**2)

    arr = jnp.array([2.0, 4.0, 6.0])
    grad = (jax.jit(jax.grad(loss)) if jit else jax.grad(loss))(arr)

    assert jnp.allclose(grad, jax.grad(lambda a: jnp.sum(_solve(a) ** 2))(arr))


def test_linalg_solve_with_a_plain_operand():
    """A plain `b` is unchanged."""
    a = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    b = jnp.array([1.0, 2.0])

    assert jnp.allclose(quax.quaxify(jnp.linalg.solve)(a, b), jnp.linalg.solve(a, b))


@jax.custom_batching.custom_vmap
def _square(v):
    return v * v


_RULE_CALLS: list = []


@_square.def_vmap
def _square_rule(axis_size, in_batched, v):
    _RULE_CALLS.append(list(in_batched))
    return v * v, in_batched[0]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_custom_vmap_keeps_the_value(jit):
    f = quax.quaxify(_square)

    out = (jax.jit(f) if jit else f)(Unitful(jnp.arange(3.0), meters))

    assert out.units == {meters: 2}
    assert jnp.array_equal(out.array, jnp.arange(3.0) ** 2)


def test_vmap_outside_quaxify_runs_the_custom_rule():
    _RULE_CALLS.clear()
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    out = jax.vmap(quax.quaxify(_square))(xs)

    assert _RULE_CALLS == [[True]]
    assert out.units == {meters: 2}
    assert jnp.array_equal(out.array, jnp.arange(6.0).reshape(3, 2) ** 2)


def test_jvp_through_custom_vmap():
    def f(arr):
        return quax.quaxify(_square)(Unitful(arr, meters)).array

    x = jnp.arange(3.0)
    _, t = jax.jvp(f, (x,), (jnp.ones(3),))

    assert jnp.allclose(t, 2 * x)
