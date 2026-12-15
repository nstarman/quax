"""The scan and while caches must tell apart leaf types behind one `aval()`.

A `Value` can report the same `aval()` for different leaf dtypes (a
double-word integer of int16 words and one of int32 words can both report
int32). A library function's jaxpr is keyed by that aval, so it is shared; the
quaxified loop body traced for one leaf dtype must not be reused for another.
"""

from typing import Any

import jax
import jax.numpy as jnp

import quax
from quax._primitives import _scan_quax_cache


# Each key part is tested alone: one operand's leaf dtype varies and the rest
# stay fixed. The rules below bake the leaf itemsize into the traced body, so a
# stale body gives a wrong value instead of an error.
class Sized(quax.ArrayValue):
    """Reports float32 whatever its leaf dtype."""

    array: Any

    def aval(self):
        return jax.core.ShapedArray(self.array.shape, jnp.float32)

    def materialise(self):
        return self.array.astype(jnp.float32)


@quax.register(jax.lax.add_p)
def add_sized_sized(x: Sized, y: Sized, **_: Any) -> Sized:
    return Sized(x.array + jnp.asarray(y.array.dtype.itemsize, x.array.dtype))


@quax.register(jax.lax.lt_p)
def lt_sized_sized(x: Sized, y: Sized, **_: Any):
    return x.array < y.array.dtype.itemsize + 5


def _sized(dtype, shape=()):
    return Sized(jnp.zeros(shape, dtype))


F32 = jnp.float32
DTYPES = (jnp.float16, jnp.float32, jnp.float16)


@jax.jit
def _scan_consts(c, k):
    return jax.lax.scan(lambda c, _: (c + k, None), c, None, length=3)[0]


# A module-level function, not a lambda: the scan jaxpr is cached on it, and a
# fresh one per call would make the length test below prove nothing.
def _xs_body(c, x):
    return c + x, None


@jax.jit
def _scan_xs(c, xs):
    return jax.lax.scan(_xs_body, c, xs)[0]


@jax.jit
def _while_body_consts(c, kb, kc):
    return jax.lax.while_loop(lambda c: c < kc, lambda c: c + kb, c)


def _run(fn, *args):
    return jax.jit(quax.quaxify(fn))(*args).array


# Each test loops over the dtypes itself: a stale body shows only when a later
# call differs from an earlier one, so the calls must share one test.
def test_scan_consts_part_of_key():
    for dtype in DTYPES:
        out = _run(_scan_consts, _sized(F32), _sized(dtype))
        assert out == 3 * jnp.dtype(dtype).itemsize


def test_scan_carry_part_of_key():
    for dtype in DTYPES:
        out = _run(_scan_consts, _sized(dtype), _sized(F32))
        assert out.dtype == dtype
        assert out == 3 * 4


def test_scan_xs_part_of_key():
    for dtype in DTYPES:
        out = _run(_scan_xs, _sized(F32), _sized(dtype, (3,)))
        assert out == 3 * jnp.dtype(dtype).itemsize


def test_scan_xs_key_ignores_scan_length():
    _run(_scan_xs, _sized(F32), _sized(F32, (3,)))
    # A set, not a count: the cache is global and can shrink.
    seen = set(_scan_quax_cache)
    for length in (5, 7):
        _run(_scan_xs, _sized(F32), _sized(F32, (length,)))
    assert set(_scan_quax_cache) <= seen


def test_while_body_consts_part_of_key():
    # Step by the body const's itemsize until c >= 9.
    for dtype in DTYPES:
        out = _run(_while_body_consts, _sized(F32), _sized(dtype), _sized(F32))
        assert out == {jnp.float16: 10, jnp.float32: 12}[dtype]


def test_while_cond_consts_part_of_key():
    # Step by 4 until c >= the cond const's itemsize + 5.
    for dtype in DTYPES:
        out = _run(_while_body_consts, _sized(F32), _sized(F32), _sized(dtype))
        assert out == {jnp.float16: 8, jnp.float32: 12}[dtype]


def test_while_carry_part_of_key():
    for dtype in DTYPES:
        out = _run(_while_body_consts, _sized(dtype), _sized(F32), _sized(F32))
        assert out.dtype == dtype
        assert out == 12
