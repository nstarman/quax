"""Compensated "double-float32" (float-float) arrays.

A `DoubleFloat` stores each element as an unevaluated sum ``hi + lo`` of two
float32 numbers, with ``|lo| <= ulp(hi) / 2``. Together they carry ~48 bits of
significand (about 14 decimal digits), at the cost of roughly 10-20 float32
flops per operation. The exponent range is float32's: this extends precision,
not range.

The arithmetic uses the classic error-free transformations (Knuth's TwoSum,
Dekker's TwoProduct by splitting) and the "accurate" double-word algorithms of
Joldes, Muller & Popescu (2017), "Tight and rigorous error bounds for basic
building blocks of double-word arithmetic", ACM TOMS 44(2).
"""

__all__ = ("DoubleFloat",)

from typing import Any

import jax
import jax.core
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
from jax._src.ad_util import add_jaxvals_p  # `add_any`; no public alias
from jaxtyping import Array, ArrayLike

import quax


F32 = jnp.float32

# --------------------------------------------------------------------------- #
# Error-free transformations on plain float32 arrays.
#
# These rely on IEEE round-to-nearest float32 semantics, and on the compiler
# neither reassociating the expressions nor contracting ``a * b + c`` into a
# fused multiply-add. XLA does not reassociate, but its fused CPU kernels *do*
# contract (it emits LLVM IR with the "contract" fast-math flag; observed on
# XLA:CPU x86, JAX 0.10.2: ``x * x`` lost ~7 digits under `jit`, and
# `optimization_barrier`, `reduce_precision` and int32 bitcast round-trips are
# all optimised away). `_rounded` inserts a data-dependent select, which LLVM
# cannot fold, between a rounded product and anything that subtracts it back.
# This is a pragmatic workaround, not a guarantee: re-check on each backend.


def _rounded(x: Array) -> Array:
    """Return `x`, forcing it to be rounded to float32 before further use."""
    return jnp.where(jnp.isnan(x), jnp.float32(jnp.nan), x)


def two_sum(a: Array, b: Array) -> tuple[Array, Array]:
    """``s + e == a + b`` exactly, with ``s = fl(a + b)``. (Knuth.)"""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def fast_two_sum(a: Array, b: Array) -> tuple[Array, Array]:
    """As `two_sum`, but requires ``|a| >= |b|``. (Dekker.)"""
    s = a + b
    e = b - (s - a)
    return s, e


_SPLITTER = F32(4097.0)  # 2**ceil(24 / 2) + 1


def _split(a: Array) -> tuple[Array, Array]:
    t = _rounded(_SPLITTER * a)
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a: Array, b: Array) -> tuple[Array, Array]:
    """``p + e == a * b`` exactly, with ``p = fl(a * b)``. (Dekker; no FMA.)"""
    p = _rounded(a * b)
    ah, al = _split(a)
    bh, bl = _split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


# --------------------------------------------------------------------------- #
# The array type.


class DoubleFloat(quax.ArrayValue):
    """An array of float-float numbers ``hi + lo`` (both float32).

    Reports itself to JAX as a float32 array of the same shape, so `jnp` code
    accepts it unchanged. `materialise` deliberately raises: any primitive
    without a rule here would otherwise silently round to float32. Call
    `to_float32` / `to_float64` to leave the type on purpose.
    """

    hi: Array
    lo: Array

    def __init__(self, hi: ArrayLike, lo: ArrayLike | None = None):
        hi = jnp.asarray(hi, F32)
        lo = jnp.zeros_like(hi) if lo is None else jnp.asarray(lo, F32)
        self.hi, self.lo = jnp.broadcast_arrays(hi, lo)

    @classmethod
    def from_float64(cls, x: Any) -> "DoubleFloat":
        """Split a float64 numpy array (host side) into ``hi + lo``."""
        x = np.asarray(x, np.float64)
        hi = x.astype(np.float32)
        lo = (x - hi.astype(np.float64)).astype(np.float32)
        return cls(hi, lo)

    def aval(self) -> jax.core.ShapedArray:
        return jax.core.ShapedArray(jnp.shape(self.hi), F32)

    def materialise(self) -> Array:
        raise RuntimeError(
            "No quax rule for this primitive on DoubleFloat; refusing to round "
            "silently to float32. Register a rule, or call `.to_float32()`."
        )

    def to_float32(self) -> Array:
        return self.hi + self.lo

    def to_float64(self) -> Any:
        """Exact value as float64 (numpy on host, or jnp if x64 is enabled)."""
        if jax.config.jax_enable_x64:
            return self.hi.astype(jnp.float64) + self.lo.astype(jnp.float64)
        return np.asarray(self.hi, np.float64) + np.asarray(self.lo, np.float64)


def _df(x: ArrayLike | DoubleFloat) -> DoubleFloat:
    return x if isinstance(x, DoubleFloat) else DoubleFloat(x)


def _renorm(s: Array, e: Array) -> DoubleFloat:
    return DoubleFloat(*fast_two_sum(s, e))


# --------------------------------------------------------------------------- #
# Arithmetic (Joldes-Muller-Popescu "accurate" algorithms).


def _add(x: DoubleFloat, y: DoubleFloat) -> DoubleFloat:
    # AccurateDWPlusDW: relative error <= 3u^2 (u = 2^-24).
    s, e = two_sum(x.hi, y.hi)
    t, f = two_sum(x.lo, y.lo)
    e = e + t
    s, e = fast_two_sum(s, e)
    e = e + f
    return _renorm(s, e)


def _neg(x: DoubleFloat) -> DoubleFloat:
    return DoubleFloat(-x.hi, -x.lo)


def _mul(x: DoubleFloat, y: DoubleFloat) -> DoubleFloat:
    # DWTimesDW (no FMA variant): relative error <= ~5u^2.
    p, e = two_prod(x.hi, y.hi)
    e = e + (x.hi * y.lo + x.lo * y.hi)
    return _renorm(p, e)


def _div(x: DoubleFloat, y: DoubleFloat) -> DoubleFloat:
    # Long division with one correction step.
    q1 = x.hi / y.hi
    r = _add(x, _neg(_mul(DoubleFloat(q1), y)))
    q2 = r.hi / y.hi
    r = _add(r, _neg(_mul(DoubleFloat(q2), y)))
    q3 = r.hi / y.hi
    s, e = fast_two_sum(q1, q2)
    return _add(DoubleFloat(s, e), DoubleFloat(q3))


def _sqrt(x: DoubleFloat) -> DoubleFloat:
    # One Newton step from the float32 root: q + (x - q^2) / (2q).
    q = jnp.sqrt(x.hi)
    p, e = two_prod(q, q)
    r = _add(x, _neg(DoubleFloat(p, e)))
    corr = jnp.where(q == 0, F32(0), r.hi / (F32(2) * q))
    return _renorm(q, corr)


def _binary(prim, fn):
    # `**kw` absorbs params such as `out_dtype`, which newer JAX adds to mul_p.
    @quax.register(prim)
    def _(x: DoubleFloat, y: DoubleFloat, **kw: Any) -> DoubleFloat:
        return fn(x, y)

    @quax.register(prim)
    def _(x: DoubleFloat, y: ArrayLike, **kw: Any) -> DoubleFloat:
        return fn(x, _df(y))

    @quax.register(prim)
    def _(x: ArrayLike, y: DoubleFloat, **kw: Any) -> DoubleFloat:
        return fn(_df(x), y)


_binary(lax.add_p, _add)
_binary(lax.sub_p, lambda x, y: _add(x, _neg(y)))
_binary(lax.mul_p, _mul)
_binary(lax.div_p, _div)
# Cotangent accumulation in reverse-mode AD, so `quaxify(jax.grad(f))` keeps
# its tangents in float-float too.
_binary(add_jaxvals_p, _add)


@quax.register(lax.neg_p)
def _(x: DoubleFloat) -> DoubleFloat:
    return _neg(x)


@quax.register(lax.sqrt_p)
def _(x: DoubleFloat, **kw: Any) -> DoubleFloat:
    return _sqrt(x)


@quax.register(lax.abs_p)
def _(x: DoubleFloat) -> DoubleFloat:
    sign = jnp.where(x.hi < 0, F32(-1), F32(1))
    return DoubleFloat(sign * x.hi, sign * x.lo)


@quax.register(lax.integer_pow_p)
def _(x: DoubleFloat, *, y: int) -> DoubleFloat:
    if y < 0:
        return _div(DoubleFloat(F32(1)), _ipow(x, -y))
    return _ipow(x, y)


def _ipow(x: DoubleFloat, n: int) -> DoubleFloat:
    out = DoubleFloat(jnp.ones_like(x.hi))
    base = x
    while n:
        if n & 1:
            out = _mul(out, base)
        base = _mul(base, base)
        n >>= 1
    return out


# Comparisons: compare (hi, lo) lexicographically. Valid because the pair is
# normalised, so hi alone decides unless the his are equal.
def _cmp(prim):
    def fn(x: DoubleFloat, y: DoubleFloat) -> Array:
        return jnp.where(x.hi == y.hi, prim.bind(x.lo, y.lo), prim.bind(x.hi, y.hi))

    @quax.register(prim)
    def _(x: DoubleFloat, y: DoubleFloat) -> Array:
        return fn(x, y)

    @quax.register(prim)
    def _(x: DoubleFloat, y: ArrayLike) -> Array:
        return fn(x, _df(y))

    @quax.register(prim)
    def _(x: ArrayLike, y: DoubleFloat) -> Array:
        return fn(_df(x), y)


for _p in (lax.lt_p, lax.le_p, lax.gt_p, lax.ge_p, lax.eq_p, lax.ne_p):
    _cmp(_p)


# --------------------------------------------------------------------------- #
# Reductions and contractions.


def _pairwise_sum(x: DoubleFloat, axis: int) -> DoubleFloat:
    """Tree-reduce along `axis` with compensated adds: log2(n) vector steps."""
    hi = jnp.moveaxis(x.hi, axis, 0)
    lo = jnp.moveaxis(x.lo, axis, 0)
    if hi.shape[0] == 0:
        return DoubleFloat(jnp.zeros(hi.shape[1:], F32))
    while hi.shape[0] > 1:
        n = hi.shape[0]
        if n % 2:
            pad = [(0, 1)] + [(0, 0)] * (hi.ndim - 1)
            hi, lo = jnp.pad(hi, pad), jnp.pad(lo, pad)
        a = DoubleFloat(hi[0::2], lo[0::2])
        b = DoubleFloat(hi[1::2], lo[1::2])
        c = _add(a, b)
        hi, lo = c.hi, c.lo
    return DoubleFloat(hi[0], lo[0])


@quax.register(lax.reduce_sum_p)
def _(x: DoubleFloat, *, axes: tuple[int, ...], **kw: Any) -> DoubleFloat:
    for ax in sorted(axes, reverse=True):
        x = _pairwise_sum(x, ax)
    return x


def _dot(lhs: DoubleFloat, rhs: DoubleFloat, dimension_numbers) -> DoubleFloat:
    """Exact products, then compensated pairwise sum over contracting dims.

    Materialises the broadcast product, i.e. O(batch * M * N * K) memory. Fine
    for a demo; a real kernel would block over K (see the docs page).
    """
    (lc, rc), (lb, rb) = dimension_numbers
    lfree = [d for d in range(lhs.ndim) if d not in lc and d not in lb]
    rfree = [d for d in range(rhs.ndim) if d not in rc and d not in rb]

    # Arrange as (batch..., lfree..., rfree..., contract...).
    def arrange(a, batch, free, contract, left):
        perm = [*batch, *free, *contract]
        a = jnp.transpose(a, perm)
        nb, nf = len(batch), len(free)
        other = len(rfree) if left else len(lfree)
        shape = list(a.shape)
        new = shape[:nb]
        if left:
            new += shape[nb : nb + nf] + [1] * other
        else:
            new += [1] * other + shape[nb : nb + nf]
        new += shape[nb + nf :]
        return a.reshape(new)

    lh = arrange(lhs.hi, lb, lfree, lc, True)
    ll = arrange(lhs.lo, lb, lfree, lc, True)
    rh = arrange(rhs.hi, rb, rfree, rc, False)
    rl = arrange(rhs.lo, rb, rfree, rc, False)
    prod = _mul(DoubleFloat(lh, ll), DoubleFloat(rh, rl))
    nc = len(lc)
    flat = prod.hi.shape[: prod.ndim - nc] + (-1,)
    prod = DoubleFloat(prod.hi.reshape(flat), prod.lo.reshape(flat))
    return _pairwise_sum(prod, prod.ndim - 1)


@quax.register(lax.dot_general_p)
def _(lhs: DoubleFloat, rhs: DoubleFloat, *, dimension_numbers, **kw) -> DoubleFloat:
    return _dot(lhs, rhs, dimension_numbers)


@quax.register(lax.dot_general_p)
def _(lhs: DoubleFloat, rhs: ArrayLike, *, dimension_numbers, **kw) -> DoubleFloat:
    return _dot(lhs, _df(rhs), dimension_numbers)


@quax.register(lax.dot_general_p)
def _(lhs: ArrayLike, rhs: DoubleFloat, *, dimension_numbers, **kw) -> DoubleFloat:
    return _dot(_df(lhs), rhs, dimension_numbers)


# --------------------------------------------------------------------------- #
# Structural primitives: apply the same op to both components.


def _structural(prim):
    @quax.register(prim)
    def _(x: DoubleFloat, **params: Any) -> DoubleFloat:
        return DoubleFloat(prim.bind(x.hi, **params), prim.bind(x.lo, **params))


for _p in (
    lax.broadcast_in_dim_p,
    lax.reshape_p,
    lax.transpose_p,
    lax.squeeze_p,
    lax.slice_p,
    lax.rev_p,
):
    _structural(_p)


@quax.register(lax.convert_element_type_p)
def _(x: DoubleFloat, *, new_dtype, **kw: Any) -> DoubleFloat | Array:
    if new_dtype == F32:
        return x  # stay a DoubleFloat (jnp inserts no-op casts freely)
    if new_dtype == jnp.float64:
        return x.to_float64()
    return lax.convert_element_type(x.to_float32(), new_dtype)


@quax.register(lax.select_n_p)
def _(which: ArrayLike, *cases: DoubleFloat | ArrayLike) -> DoubleFloat:
    cs = [_df(c) for c in cases]
    return DoubleFloat(
        lax.select_n(which, *[c.hi for c in cs]),
        lax.select_n(which, *[c.lo for c in cs]),
    )


@quax.register(lax.concatenate_p)
def _(*xs: DoubleFloat | ArrayLike, dimension: int) -> DoubleFloat:
    ds = [_df(x) for x in xs]
    return DoubleFloat(
        lax.concatenate([d.hi for d in ds], dimension),
        lax.concatenate([d.lo for d in ds], dimension),
    )
