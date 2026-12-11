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
