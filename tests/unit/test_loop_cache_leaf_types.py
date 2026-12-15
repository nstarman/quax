"""The scan and while caches must tell apart leaf types behind one `aval()`.

A `Value` can report the same `aval()` for different leaf dtypes (a
double-word integer of int16 words and one of int32 words can both report
int32). A library function's jaxpr is keyed by that aval, so it is shared; the
quaxified loop body traced for one leaf dtype must not be reused for another.
"""

from typing import Any

import jax
import jax.numpy as jnp
import pytest

import quax


class Wide(quax.ArrayValue):
    """Reports float32 whatever its leaf dtype."""

    array: Any

    def aval(self):
        return jax.core.ShapedArray(self.array.shape, jnp.float32)

    def materialise(self):
        return self.array.astype(jnp.float32)


@quax.register(jax.lax.mul_p)
def mul_wide_wide(x: Wide, y: Wide, **_: Any) -> Wide:
    return Wide(x.array * y.array)


@quax.register(jax.lax.add_p)
def add_wide_wide(x: Wide, y: Wide, **_: Any) -> Wide:
    return Wide(x.array + y.array)


@jax.jit
def _scan(x):
    return jax.lax.scan(lambda c, _: (c * x + x, None), x, None, length=3)[0]


@jax.jit
def _while(x):
    def body(c):
        return c * x + x

    return jax.lax.fori_loop(0, 3, lambda _, c: body(c), x)


@pytest.mark.parametrize("fn", [_scan, _while], ids=["scan", "while"])
def test_loop_body_retraced_per_leaf_dtype(fn):
    for dtype in (jnp.float16, jnp.float32, jnp.float16):
        x = Wide(jnp.full((3,), 2, dtype))
        out = jax.jit(quax.quaxify(fn))(x)
        assert out.array.dtype == dtype
        # ((2*2+2)*2+2)*2+2 = 30
        assert jnp.all(out.array == 30)


# Each key part must be tested alone: vary one operand's leaf dtype and keep the
# rest fixed. The rules below bake the leaf itemsize into the traced body, so a
# stale body gives a wrong value instead of an error.
class Sized(Wide):
    """A `Wide` whose rules read the other operand's leaf itemsize."""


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
ITEMSIZE = {jnp.float16: 2, jnp.float32: 4}


@jax.jit
def _scan_consts(c, k):
    return jax.lax.scan(lambda c, _: (c + k, None), c, None, length=3)[0]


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


@pytest.mark.parametrize("dtype", DTYPES)
def test_scan_consts_part_of_key(dtype):
    out = _run(_scan_consts, _sized(F32), _sized(dtype))
    assert out == 3 * ITEMSIZE[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_scan_carry_part_of_key(dtype):
    out = _run(_scan_consts, _sized(dtype), _sized(F32))
    assert out.dtype == dtype
    assert out == 3 * 4


@pytest.mark.parametrize("dtype", DTYPES)
def test_scan_xs_part_of_key(dtype):
    out = _run(_scan_xs, _sized(F32), _sized(dtype, (3,)))
    assert out == 3 * ITEMSIZE[dtype]


def test_scan_xs_key_ignores_scan_length():
    _run(_scan_xs, _sized(F32), _sized(F32, (3,)))
    n = len(quax._primitives._scan_quax_cache)  # noqa: SLF001
    for length in (5, 7, 3):
        _run(_scan_xs, _sized(F32), _sized(F32, (length,)))
    assert len(quax._primitives._scan_quax_cache) == n  # noqa: SLF001


@pytest.mark.parametrize("dtype", DTYPES)
def test_while_body_consts_part_of_key(dtype):
    # Step ITEMSIZE[dtype] until c >= 9.
    out = _run(_while_body_consts, _sized(F32), _sized(dtype), _sized(F32))
    assert out == {jnp.float16: 10, jnp.float32: 12}[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_while_cond_consts_part_of_key(dtype):
    # Step 4 until c >= itemsize + 5.
    out = _run(_while_body_consts, _sized(F32), _sized(F32), _sized(dtype))
    assert out == {jnp.float16: 8, jnp.float32: 12}[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_while_carry_part_of_key(dtype):
    out = _run(_while_body_consts, _sized(dtype), _sized(F32), _sized(F32))
    assert out.dtype == dtype
    assert out == 12
