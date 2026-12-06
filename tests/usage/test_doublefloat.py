"""Accuracy tests for `quax.examples.doublefloat`.

References are float64 numpy computations on the *exact* values the
`DoubleFloat`s hold, so the measured error is the arithmetic's alone.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import quax
from quax.examples.doublefloat import DoubleFloat, two_prod, two_sum


# ~4 * 2**-48: a few float-float ulps. Plain float32 sits near 1e-7.
TOL = 5e-14


@pytest.fixture
def xy():
    rng = np.random.default_rng(0)
    x = DoubleFloat.from_float64(rng.uniform(0.5, 2.0, 1000))
    y = DoubleFloat.from_float64(rng.uniform(0.5, 2.0, 1000))
    return x, y, x.to_float64(), y.to_float64()


def _relerr(out, ref):
    return float(np.max(np.abs(out.to_float64() - ref) / np.abs(ref)))


@pytest.mark.parametrize("jit", [False, True])
def test_error_free_transforms(jit):
    rng = np.random.default_rng(1)
    a = jnp.asarray(rng.standard_normal(10_000), jnp.float32)
    b = jnp.asarray(rng.standard_normal(10_000) * 1e-3, jnp.float32)
    a64, b64 = np.float64(a), np.float64(b)
    ts, tp = (jax.jit(two_sum), jax.jit(two_prod)) if jit else (two_sum, two_prod)
    s, e = ts(a, b)
    assert np.array_equal(np.float64(s) + np.float64(e), a64 + b64)
    p, e = tp(a, b)
    assert np.array_equal(np.float64(p) + np.float64(e), a64 * b64)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: x + y,
        lambda x, y: x - 0.5 * y,
        lambda x, y: x * y,
        lambda x, y: x / y,
        # `x * x` under jit is the case XLA's FMA contraction used to break.
        lambda x, y: x * x + y * y,
        lambda x, y: 3 * x**3 + 2 * x * y + y / x,
    ],
)
def test_elementwise(xy, fn, jit):
    x, y, x64, y64 = xy
    f = quax.quaxify(fn)
    out = (jax.jit(f) if jit else f)(x, y)
    assert isinstance(out, DoubleFloat)
    assert _relerr(out, fn(x64, y64)) < TOL


@pytest.mark.parametrize("jit", [False, True])
def test_sqrt(xy, jit):
    x, _, x64, _ = xy
    f = quax.quaxify(jnp.sqrt)
    assert _relerr((jax.jit(f) if jit else f)(x), np.sqrt(x64)) < TOL


def test_sum_and_matmul():
    rng = np.random.default_rng(2)
    v = DoubleFloat.from_float64(rng.standard_normal(100_001) + 1e3)
    out = jax.jit(quax.quaxify(jnp.sum))(v)
    ref = np.sum(v.to_float64().astype(np.longdouble))
    assert abs(float(out.to_float64()) - float(ref)) / abs(float(ref)) < TOL

    a = DoubleFloat.from_float64(rng.standard_normal((8, 33)))
    b = DoubleFloat.from_float64(rng.standard_normal((33, 5)))
    out = jax.jit(quax.quaxify(jnp.matmul))(a, b)
    ref = a.to_float64() @ b.to_float64()
    assert np.max(np.abs(out.to_float64() - ref)) < 1e-12


def test_structural(xy):
    x, _, x64, _ = xy
    f = quax.quaxify(
        lambda x: jnp.where(x > 1.0, x, -x).reshape(10, 100).T[::2].sum(axis=0)
    )
    ref = np.where(x64 > 1, x64, -x64).reshape(10, 100).T[::2].sum(axis=0)
    assert _relerr(jax.jit(f)(x), ref) < TOL


def test_grad_in_float_float(xy):
    x, _, x64, _ = xy
    g = jax.jit(quax.quaxify(jax.grad(lambda x: jnp.sum(x * x * x))))(x)
    assert isinstance(g, DoubleFloat)
    assert _relerr(g, 3 * x64**2) < TOL


def test_vmap(xy):
    x, y, x64, y64 = xy
    out = jax.vmap(quax.quaxify(lambda a, b: a * b))(x, y)
    assert _relerr(out, x64 * y64) < TOL


def test_unsupported_primitive_raises(xy):
    x, *_ = xy
    with pytest.raises(RuntimeError, match="refusing to round"):
        quax.quaxify(jnp.exp)(x)
