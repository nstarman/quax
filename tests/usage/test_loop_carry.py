"""A loop carry's structure must settle.

A `Value`'s metadata lives in its pytree structure rather than its aval, so
JAX's carry-stability check cannot see it. A body that changes it used to pass
that check and have the change dropped, returning a correct array wearing the
wrong units.
"""

import jax
import jax.numpy as jnp
import pytest
from jax import lax

import quax
from quax.examples.unitful import meters, Unitful

from ..unit.myarray import DenseArray


def _while_squares(x):
    return lax.while_loop(
        lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] * c[1]), (0, x)
    )[1]


def _fori_squares(x):
    return lax.fori_loop(0, 3, lambda i, c: c * c, x)


def _scan_squares(x):
    return lax.scan(lambda c, _: (c * c, None), x, None, length=2)[0]


@pytest.mark.parametrize(
    "fn", [_while_squares, _fori_squares, _scan_squares], ids=["while", "fori", "scan"]
)
def test_changing_carry_metadata_raises(fn):
    """Squaring takes the units somewhere new on every iteration."""
    x = Unitful(jnp.asarray([2.0]), meters)

    with pytest.raises(TypeError, match="carry changed structure"):
        quax.quaxify(fn)(x)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: lax.while_loop(
            lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] + c[1]), (0, x)
        )[1],
        lambda x: lax.fori_loop(0, 3, lambda i, c: c + c, x),
        lambda x: lax.scan(lambda c, _: (c + c, None), x, None, length=2)[0],
    ],
    ids=["while", "fori", "scan"],
)
def test_stable_carry_metadata_still_runs(fn):
    """Doubling keeps the units, so the loop is representable."""
    x = Unitful(jnp.asarray([2.0]), meters)

    out = quax.quaxify(fn)(x)

    assert isinstance(out, Unitful)
    assert out.units == {meters: 1}


def test_materialising_carry_is_not_an_error():
    """Losing the wrapper is the documented fallback, not the failure above."""

    # `DenseArray` has no registered rules, so `c + x` materialises it.
    def f(carry, xs):
        return lax.scan(lambda c, x: (c + x, None), carry, xs)[0]

    out = quax.quaxify(jax.jit(f))(DenseArray(jnp.asarray(1.0)), jnp.arange(3.0))

    assert not isinstance(out, quax.ArrayValue)
    assert jnp.allclose(out, 1.0 + 0.0 + 1.0 + 2.0)


def test_materialised_while_carry_is_not_rewrapped():
    """`while_loop` labels its result from the settled body, not the input.

    It used to unflatten with the input treedef, so a materialised carry came
    back as the `Value` it no longer was.
    """

    def loop(x):
        return lax.while_loop(
            lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] + 1.0), (0, x)
        )[1]

    out = quax.quaxify(jax.jit(loop))(DenseArray(jnp.asarray([1.0])))

    assert not isinstance(out, quax.ArrayValue)
    assert jnp.allclose(out, 4.0)


class _Negated(quax.ArrayValue):
    """Stands for `-x`: its leaf is not the array it materialises to."""

    x: jax.Array

    def aval(self):
        return jax.core.ShapedArray(jnp.shape(self.x), jnp.result_type(self.x))

    def materialise(self):
        return -self.x


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    "fn",
    [
        # From -1 the body runs twice; read as +1 it would not run at all.
        lambda c: lax.while_loop(lambda c: c < 0.0, lambda c: c + 0.5, c),
        lambda c: lax.scan(lambda c, _: (c + 1.0, None), c, None, length=3)[0],
        lambda c: lax.fori_loop(0, 3, lambda i, c: c + 1.0, c),
    ],
    ids=["while", "scan", "fori"],
)
def test_materialised_carry_starts_from_the_materialised_value(fn, jit):
    """A carry the body materialises enters the loop materialised.

    The settled body takes the slot as a plain array, so binding the `Value`'s
    own leaves there read `-x` as `x`. A `scan` also fed the plain array back
    into the `Value`'s slot on every iteration after the first.
    """
    x = _Negated(jnp.asarray(1.0))
    f = jax.jit(fn) if jit else fn

    out = quax.quaxify(f)(x)

    assert not isinstance(out, quax.ArrayValue)
    assert jnp.allclose(out, fn(-1.0))


def test_materialised_carry_with_no_arrays():
    """A `Zero` has no arrays to bind, so it must be materialised to one."""
    from quax.examples.zero import Zero

    def f(c):
        return lax.scan(lambda c, x: (c + x, None), c, jnp.arange(3.0))[0]

    out = quax.quaxify(f)(Zero((), jnp.float32))

    assert jnp.allclose(out, 3.0)
