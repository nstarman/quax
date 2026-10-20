"""Test with :class:`MyArray` inputs."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, final, Self, TypeGuard

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, ArrayLike, Bool
from packaging.version import Version

import quax
from quax._compat import JAX_GE_0_10_1, JAX_GE_0_11_0, JAX_VERSION, typeof


@final
class DenseArray(quax.ArrayValue):
    """A :class:`quax.ArrayValue` that materialises freely.

    :class:`MyArray` refuses to materialise, so it cannot exercise any path
    that falls back to it. This one can, and behaves like most real
    ``ArrayValue`` types in that respect.
    """

    array: jax.Array = eqx.field(converter=jnp.asarray)

    def materialise(self) -> jax.Array:
        """Convert to a JAX array."""
        return self.array

    def aval(self) -> jax.core.ShapedArray:
        """Return the ShapedArray."""
        return typeof(self.array)


@final
class MyArray(quax.ArrayValue):
    """A :class:`quax.ArrayValue` that is dense.

    This is different from :class:`quax.MyArray` only in that
    `quax` will not attempt to convert it to a JAX array.
    """

    batch_leaves = True  # one array of the aval's shape, plus static data

    array: jax.Array = eqx.field(converter=jnp.asarray)

    def materialise(self) -> jax.Array:
        """Convert to a JAX array."""
        raise NotImplementedError

    def aval(self) -> jax.core.ShapedArray:
        """Return the ShapedArray."""
        return typeof(self.array)

    def astype(self, dtype: Any) -> Self:
        """Cast to type."""
        return replace(self, array=self.array.astype(dtype))

    def __getitem__(self, key: Any) -> Self:
        """Get item."""
        return MyArray(self.array[key])

    @property
    def size(self) -> int:
        """Get the size."""
        return self.array.size

    def __len__(self) -> int:
        """Get the length."""
        return self.array.shape[0] if self.array.ndim > 0 else 0

    def __lt__(self, other: Any) -> Bool[Array, "..."]:
        """Less than operator."""
        return self.array < other

    def __le__(self, other: Any) -> Bool[Array, "..."]:
        """Less than or equal operator."""
        return self.array <= other

    def __ge__(self, other: Any) -> Bool[Array, "..."]:
        """Greater than or equal operator."""
        return self.array >= other

    def __gt__(self, other: Any) -> Bool[Array, "..."]:
        """Greater than operator."""
        return self.array > other

    def __rmul__(self, other: Any) -> Self:
        """Multiplication operator."""
        return replace(self, array=other * self.array)

    def __add__(self, other: Any) -> Self:
        """Addition operator."""
        return quax.quaxify(jnp.add)(self, other)

    def sum(self, **kw: Any) -> Self:
        """Sum the array."""
        return MyArray(self.array.sum(**kw))


def is_myarray(x: Any, /) -> TypeGuard[MyArray]:
    """Check if the object is a MyArray."""
    return isinstance(x, MyArray)


def unwrap(x: MyArray | ArrayLike) -> jax.Array:
    """Unwrap the array."""
    return x.array if is_myarray(x) else x


# ==============================================================================


@quax.register(lax.abs_p)
def abs_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.abs(x.array))


# ==============================================================================


@quax.register(lax.acos_p)
def acos_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.acos(x.array))


# ==============================================================================


@quax.register(lax.acosh_p)
def acosh_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.acosh(x.array))


# ==============================================================================


@quax.register(lax.add_p)
def add_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.add(x.array, unwrap(y)))


@quax.register(lax.add_p)
def add_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.add(x, y.array))


# ==============================================================================


@quax.register(lax.after_all_p)
def after_all_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.all_gather_p)
def all_gather_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.all_to_all_p)
def all_to_all_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.and_p)
def and_p(x1: MyArray, x2: MyArray | ArrayLike, /) -> MyArray:
    return MyArray(lax.and_p.bind(x1.array, unwrap(x2)))


@quax.register(lax.and_p)
def and_p_am(x1: ArrayLike, x2: MyArray, /) -> MyArray:
    return MyArray(lax.and_p.bind(x1, x2.array))


# ==============================================================================


@quax.register(lax.approx_top_k_p)
def approx_top_k_p(x: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(t) for t in lax.approx_top_k_p.bind(x.array, **kw)]


# ==============================================================================


@quax.register(lax.argmax_p)
def argmax_p(operand: MyArray, *, axes: Any, index_dtype: Any) -> MyArray:
    return replace(operand, array=lax.argmax(operand.array, axes[0], index_dtype))


# ==============================================================================


@quax.register(lax.argmin_p)
def argmin_p(operand: MyArray, *, axes: Any, index_dtype: Any) -> MyArray:
    return replace(operand, array=lax.argmin(operand.array, axes[0], index_dtype))


# ==============================================================================


@quax.register(lax.asin_p)
def asin_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.asin(x.array))


# ==============================================================================


@quax.register(lax.asinh_p)
def asinh_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.asinh(x.array))


# ==============================================================================


@quax.register(lax.atan2_p)
def atan2_p_m(x: MyArray, y: MyArray) -> MyArray:
    return MyArray(lax.atan2(x.array, y.array))


@quax.register(lax.atan2_p)
def atan2_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.atan2(x, y.array))


# ==============================================================================


@quax.register(lax.atan_p)
def atan_p(x: MyArray) -> MyArray:
    return MyArray(lax.atan(x.array))


# ==============================================================================


@quax.register(lax.atanh_p)
def atanh_p(x: MyArray) -> MyArray:
    return MyArray(lax.atanh(x.array))


# ==============================================================================


@quax.register(lax.axis_index_p)
def axis_index_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.bessel_i0e_p)
def bessel_i0e_p(x: MyArray, /) -> MyArray:
    return replace(x, array=lax.bessel_i0e(x.array))


# ==============================================================================


@quax.register(lax.bessel_i1e_p)
def bessel_i1e_p(x: MyArray, /) -> MyArray:
    return replace(x, array=lax.bessel_i1e(x.array))


# ==============================================================================


@quax.register(lax.bitcast_convert_type_p)
def bitcast_convert_type_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.bitcast_convert_type_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.broadcast_in_dim_p)
def broadcast_in_dim_p(operand: MyArray, **kw: Any) -> MyArray:
    return replace(operand, array=lax.broadcast_in_dim_p.bind(operand.array, **kw))


# ==============================================================================


@quax.register(lax.cbrt_p)
def cbrt_p(x: MyArray, /, **kw: Any) -> MyArray:
    return MyArray(lax.cbrt(x.array, **kw))


# ==============================================================================


@quax.register(lax.ceil_p)
def ceil_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.ceil(x.array))


# ==============================================================================


@quax.register(lax.clamp_p)
def clamp_p_ama(min: ArrayLike, x: MyArray, max: ArrayLike) -> MyArray:
    return replace(x, array=lax.clamp_p.bind(min, x.array, max))


@quax.register(lax.clamp_p)
def clamp_p_m(min: MyArray, x: MyArray, max: MyArray) -> MyArray:
    return replace(x, array=lax.clamp_p.bind(min.array, x.array, max.array))


# ==============================================================================


@quax.register(lax.clz_p)
def clz_p(x: MyArray, /) -> MyArray:
    """Count leading zeros."""
    return replace(x, array=lax.clz_p.bind(x.array))


# ==============================================================================


@quax.register(lax.complex_p)
def complex_p(x: MyArray, y: MyArray) -> MyArray:
    return MyArray(lax.complex(x.array, y.array))


# ==============================================================================


@quax.register(lax.concatenate_p)
def concatenate_p_m(
    operand0: MyArray, *operands: MyArray | ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(
        lax.concatenate([operand0.array] + [unwrap(op) for op in operands], **kw)
    )


@quax.register(lax.concatenate_p)
def concatenate_p_am(
    operand0: ArrayLike, operand1: MyArray, *operands: MyArray | ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(
        lax.concatenate_p.bind(
            operand0, operand1.array, *[unwrap(op) for op in operands], **kw
        )
    )


# ==============================================================================


@quax.register(lax.cond_p)  # TODO: implement
def cond_p(index, consts) -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.conj_p)
def conj_p(x: MyArray, **kw: Any) -> MyArray:
    return replace(x, array=lax.conj_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.conv_general_dilated_p)
def conv_general_dilated_p(
    arg0: MyArray, arg1: MyArray | ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(lax.conv_general_dilated_p.bind(arg0.array, unwrap(arg1), **kw))


# ==============================================================================


@quax.register(lax.convert_element_type_p)
def convert_element_type_myarray(operand: MyArray, **kw: Any) -> MyArray:
    return replace(operand, array=lax.convert_element_type_p.bind(operand.array, **kw))


# ==============================================================================


@quax.register(lax.copy_p)
def copy_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.copy_p.bind(x.array))


# ==============================================================================


@quax.register(lax.cos_p)
def cos_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.cos(x.array, **kw))


# ==============================================================================


@quax.register(lax.cosh_p)
def cosh_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.cosh(x.array))


# ==============================================================================


@quax.register(lax.create_token_p)
def create_token_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.cumlogsumexp_p)
def cumlogsumexp_p(operand: MyArray, *, axis: Any, reverse: Any) -> MyArray:
    # TODO: double check units make sense here.
    return replace(
        operand,
        array=lax.cumlogsumexp(operand.array, axis=axis, reverse=reverse),
    )


# ==============================================================================


@quax.register(lax.cummax_p)
def cummax_p(operand: MyArray, *, axis: Any, reverse: Any) -> MyArray:
    return replace(operand, array=lax.cummax(operand.array, axis=axis, reverse=reverse))


# ==============================================================================


@quax.register(lax.cummin_p)
def cummin_p(operand: MyArray, *, axis: Any, reverse: Any) -> MyArray:
    return replace(operand, array=lax.cummin(operand.array, axis=axis, reverse=reverse))


# ==============================================================================


@quax.register(lax.cumprod_p)
def cumprod_p(operand: MyArray, *, axis: Any, reverse: Any) -> MyArray:
    return replace(
        operand,
        array=lax.cumprod(operand.array, axis=axis, reverse=reverse),
    )


# ==============================================================================


@quax.register(lax.cumsum_p)
def cumsum_p(operand: MyArray, *, axis: Any, reverse: Any) -> MyArray:
    return replace(operand, array=lax.cumsum(operand.array, axis=axis, reverse=reverse))


# ==============================================================================


@quax.register(lax.device_put_p)
def device_put_p(x: MyArray, **kw: Any) -> MyArray:
    return replace(x, array=jax.device_put(x.array, **kw))


# ==============================================================================


@quax.register(lax.digamma_p)
def digamma_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.digamma(x.array))


# ==============================================================================


@quax.register(lax.div_p)
def div_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.div(x.array, unwrap(y)))


# ==============================================================================


@quax.register(lax.dot_general_p)  # TODO: implement
def dot_general_p(lhs: MyArray, rhs: MyArray, **kw: Any) -> MyArray:
    return MyArray(lax.dot_general_p.bind(lhs.array, rhs.array, **kw))


# ==============================================================================


@quax.register(lax.dynamic_slice_p)
def dynamic_slice_p(operand: MyArray, *args: MyArray | ArrayLike, **kw: Any) -> MyArray:
    return MyArray(
        lax.dynamic_slice_p.bind(operand.array, *[unwrap(a) for a in args], **kw)
    )


# ==============================================================================


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_my_array_my_array_array_like_array_like(
    arg0: MyArray, arg1: MyArray, arg2: ArrayLike, arg3: ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(
        lax.dynamic_update_slice_p.bind(arg0.array, arg1.array, arg2, arg3, **kw)
    )


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_array_like_my_array_array_like_array_like(
    arg0: ArrayLike, arg1: MyArray, arg2: ArrayLike, arg3: ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(lax.dynamic_update_slice_p.bind(arg0, arg1.array, arg2, arg3, **kw))


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_array_like_my_array_array_like(
    arg0: ArrayLike, arg1: MyArray, arg2: ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(lax.dynamic_update_slice_p.bind(arg0, arg1.array, arg2, **kw))


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_my_array_my_array_my_array(
    arg0: MyArray, arg1: MyArray, arg2: MyArray, **kw: Any
) -> MyArray:
    return MyArray(
        lax.dynamic_update_slice_p.bind(arg0.array, arg1.array, arg2.array, **kw)
    )


# ==============================================================================


@quax.register(lax.eq_p)
def eq_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.eq(x.array, unwrap(y)))


# ==============================================================================


@quax.register(lax.eq_to_p)
def eq_to_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.erf_inv_p)
def erf_inv_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.erf_inv(x.array))


# ==============================================================================


@quax.register(lax.erf_p)
def erf_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.erf(x.array))


# ==============================================================================


@quax.register(lax.erfc_p)
def erfc_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.erfc_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.exp2_p)
def exp2_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.exp2(x.array, **kw))


# ==============================================================================


@quax.register(lax.exp_p)
def exp_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.exp(x.array, **kw))


# ==============================================================================


@quax.register(lax.expm1_p)
def expm1_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.expm1(x.array, **kw))


# ==============================================================================


@quax.register(lax.fft_p)
def fft_p(x: MyArray, *, fft_type: Any, fft_lengths: Any) -> MyArray:
    return replace(x, array=lax.fft(x.array, fft_type, fft_lengths))


# ==============================================================================


@quax.register(lax.floor_p)
def floor_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.floor(x.array))


# ==============================================================================


@quax.register(lax.gather_p)
def gather_p(
    operand: MyArray, start_indices: MyArray | ArrayLike, **kw: Any
) -> MyArray:
    return MyArray(lax.gather(operand.array, unwrap(start_indices), **kw))


# ==============================================================================


@quax.register(lax.ge_p)
def ge_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.ge(x.array, unwrap(y)))


@quax.register(lax.ge_p)
def ge_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.ge(x, y.array))


# ==============================================================================


@quax.register(lax.gt_p)
def gt_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.gt(x.array, unwrap(y)))


# ==============================================================================


@quax.register(lax.igamma_grad_a_p)
def igamma_grad_a_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.igamma_p)
def igamma_p(a: int | float, x: MyArray) -> MyArray:
    return replace(x, array=lax.igamma_p.bind(a, x.array))


# ==============================================================================


@quax.register(lax.igammac_p)
def igammac_p(a: int | float, x: MyArray) -> MyArray:
    return replace(x, array=lax.igammac_p.bind(a, x.array))


# ==============================================================================


@quax.register(lax.imag_p)
def imag_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.imag(x.array))


# ==============================================================================


@quax.register(lax.integer_pow_p)
def integer_pow_p(x: MyArray, *, y: Any) -> MyArray:
    return replace(x, array=lax.integer_pow(x.array, y))


# ==============================================================================


# @quax.register(lax.iota_p)
# def iota_p(dtype: MyArray) -> MyArray:
#     raise NotImplementedError


# ==============================================================================


@quax.register(lax.is_finite_p)
def is_finite_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.is_finite(x.array))


# ==============================================================================


@quax.register(lax.le_p)
def le_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.le(x.array, unwrap(y)))


# ==============================================================================


@quax.register(lax.le_to_p)
def le_to_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.lgamma_p)
def lgamma_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.lgamma(x.array))


# ==============================================================================


@quax.register(lax.linear_solve_p)
def linear_solve_p(
    arg0: MyArray, *args: MyArray | ArrayLike, **kw: Any
) -> list[MyArray]:
    return [
        MyArray(x)
        for x in lax.linear_solve_p.bind(arg0.array, *(unwrap(a) for a in args), **kw)
    ]


# ==============================================================================


@quax.register(lax.log1p_p)
def log1p_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.log1p(x.array, **kw))


# ==============================================================================


if JAX_VERSION >= Version("0.11.2"):
    # `jnp.log2` lowered to `log_p` / `div_p` before JAX 0.11.2, which gave it
    # its own `log2_p` primitive.

    @quax.register(lax.log2_p)
    def log2_p(x: MyArray, /, **kw: Any) -> MyArray:
        return replace(x, array=lax.log2(x.array, **kw))


# ==============================================================================


@quax.register(lax.log_p)
def log_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.log(x.array, **kw))


# ==============================================================================


@quax.register(lax.logistic_p)
def logistic_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.logistic(x.array, **kw))


# ==============================================================================


@quax.register(lax.lt_p)
def lt_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.lt(x.array, unwrap(y)))


@quax.register(lax.lt_p)
def lt_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.lt(x, y.array))


# ==============================================================================


@quax.register(lax.lt_to_p)
def lt_to_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.max_p)
def max_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.max(x.array, unwrap(y)))


@quax.register(lax.max_p)
def max_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.max(x, y.array))


# ==============================================================================


@quax.register(lax.min_p)
def min_p_m(x: MyArray, y: MyArray) -> MyArray:
    return MyArray(lax.min_p.bind(x.array, y.array))


@quax.register(lax.min_p)
def min_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.min_p.bind(x, y.array))


# ==============================================================================
# Multiplication


@quax.register(lax.mul_p)
def mul_p_m(x: MyArray, y: MyArray | ArrayLike, /, **kw: Any) -> MyArray:
    return MyArray(lax.mul_p.bind(x.array, unwrap(y), **kw))


@quax.register(lax.mul_p)
def mul_p_am(x: ArrayLike, y: MyArray, /, **kw: Any) -> MyArray:
    return MyArray(lax.mul_p.bind(x, y.array, **kw))


# ==============================================================================


@quax.register(lax.ne_p)
def ne_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.ne(x.array, unwrap(y)))


@quax.register(lax.ne_p)
def ne_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.ne(x, y.array))


# ==============================================================================


@quax.register(lax.neg_p)
def neg_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.neg(x.array))


# ==============================================================================


@quax.register(lax.nextafter_p)
def nextafter_p(arg0: MyArray, arg1: MyArray) -> MyArray:
    return MyArray(lax.nextafter_p.bind(arg0.array, arg1.array))


# ==============================================================================


@quax.register(lax.not_p)
def not_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.bitwise_not(x.array))


# ==============================================================================


@quax.register(lax.or_p)
def or_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return replace(x, array=lax.bitwise_or(x.array, unwrap(y)))


@quax.register(lax.or_p)
def or_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return replace(y, array=lax.bitwise_or(x, y.array))


# ==============================================================================


@quax.register(lax.pad_p)
def pad_p(x: MyArray, v: ArrayLike, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.pad_p.bind(x.array, v, **kw))


# ==============================================================================


@quax.register(lax.pmax_p)
def pmax_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.pmin_p)
def pmin_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.polygamma_p)
def polygamma_p(a: float | int, x: MyArray) -> MyArray:
    return replace(x, array=lax.polygamma_p.bind(a, x.array))


# ==============================================================================


if JAX_VERSION >= Version("0.12.0"):
    # `jnp.sinc` (among others) lowers to `polynomial_p` from JAX 0.12.0.

    @quax.register(lax.polynomial_p)
    def polynomial_p(x: MyArray, /, *coeffs: ArrayLike, **kw: Any) -> MyArray:
        return replace(x, array=lax.polynomial_p.bind(x.array, *coeffs, **kw))


# ==============================================================================


@quax.register(lax.population_count_p)
def population_count_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.population_count_p.bind(x.array))


# ==============================================================================


@quax.register(lax.pow_p)
def pow_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(array=lax.pow(x.array, unwrap(y)))


@quax.register(lax.pow_p)
def pow_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(array=lax.pow(x, y.array))


# ==============================================================================


@quax.register(lax.ppermute_p)
def ppermute_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.psum_p)
def psum_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.real_p)
def real_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.real(x.array))


# ==============================================================================


@quax.register(lax.reduce_and_p)
def reduce_and_p(
    operand: MyArray,
    *,
    axes: Sequence[int],
) -> Any:
    return lax.reduce_and_p.bind(operand.array, axes=tuple(axes))


# ==============================================================================


@quax.register(lax.reduce_max_p)
def reduce_max_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.reduce_max_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.reduce_min_p)
def reduce_min_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.reduce_min_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.reduce_or_p)
def reduce_or_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.reduce_or_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.reduce_p)
def reduce_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.reduce_precision_p)
def reduce_precision_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.reduce_prod_p)
def reduce_prod_p(x: MyArray, /, **kw) -> MyArray:
    return replace(x, array=lax.reduce_prod_p.bind(x.array, **kw))


# ==============================================================================

if JAX_VERSION >= Version("0.8.0"):

    @quax.register(lax.reduce_sum_p)
    def reduce_sum_p(
        x: MyArray, *, axes: tuple[int, ...], out_sharding: Any = None
    ) -> MyArray:
        array = lax.reduce_sum_p.bind(x.array, axes=axes, out_sharding=out_sharding)
        return replace(x, array=array)

else:

    @quax.register(lax.reduce_sum_p)
    def reduce_sum_p(
        x: MyArray, *, axes: tuple[int, ...], out_sharding: Any = None
    ) -> MyArray:
        array = lax.reduce_sum_p.bind(x.array, axes=axes)
        return replace(x, array=array)


# ==============================================================================


@quax.register(lax.reduce_window_max_p)
def reduce_window_max_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.reduce_window_min_p)
def reduce_window_min_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.reduce_window_p)
def reduce_window_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.reduce_window_sum_p)
def reduce_window_sum_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.reduce_xor_p)
def reduce_xor_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.regularized_incomplete_beta_p)
def regularized_incomplete_beta_p(
    a: float, x: MyArray, y: MyArray, /, **kw: Any
) -> MyArray:
    return replace(
        x, array=lax.regularized_incomplete_beta_p.bind(a, x.array, y.array, **kw)
    )


# ==============================================================================


@quax.register(lax.rem_p)
def rem_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.rem(x.array, unwrap(y)))


@quax.register(lax.rem_p)
def rem_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.rem(x, y.array))


# ==============================================================================


@quax.register(lax.reshape_p)
def reshape_p(operand: MyArray, **kw: Any) -> MyArray:
    return replace(operand, array=lax.reshape_p.bind(operand.array, **kw))


# ==============================================================================


@quax.register(lax.rev_p)
def rev_p(operand: MyArray, *, dimensions: Any) -> MyArray:
    return replace(operand, array=lax.rev(operand.array, dimensions))


# ==============================================================================


@quax.register(lax.rng_bit_generator_p)
def rng_bit_generator_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.rng_uniform_p)
def rng_uniform_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.round_p)
def round_p(x: MyArray, *, rounding_method: Any) -> MyArray:
    return replace(x, array=lax.round(x.array, rounding_method))


# ==============================================================================


@quax.register(lax.rsqrt_p)
def rsqrt_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.rsqrt_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.scan_p)
def scan_p_m(arg0: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.scan_p.bind(arg0.array, **kw)]


@quax.register(lax.scan_p)
def scan_array_like_int_my_array_bool(
    a0: ArrayLike, a1: int, a2: MyArray, a3: bool, /, **kw: Any
) -> list[MyArray]:
    return [MyArray(x) for x in lax.scan_p.bind(a0, a1, a2.array, a3, **kw)]


@quax.register(lax.scan_p)
def scan_array_like_array_like_int_my_array_bool(
    a0: ArrayLike, a1: ArrayLike, a2: int, a3: MyArray, a4: bool, /, **kw: Any
) -> list[MyArray]:
    return [MyArray(x) for x in lax.scan_p.bind(a0, a1, a2, a3.array, a4, **kw)]


@quax.register(lax.scan_p)
def scan_my_array_my_array_array_like_array_like(
    a0: MyArray, a1: MyArray, a2: ArrayLike, a3: ArrayLike, /, **kw: Any
) -> list[MyArray]:
    return [MyArray(x) for x in lax.scan_p.bind(a0.array, a1.array, a2, a3, **kw)]


# ==============================================================================


@quax.register(lax.scatter_add_p)
def scatter_add_p_m(
    operand: MyArray,
    scatter_indices: MyArray | ArrayLike,
    updates: MyArray | ArrayLike,
    **kw: Any,
) -> MyArray:
    return MyArray(
        lax.scatter_add_p.bind(
            operand.array, unwrap(scatter_indices), unwrap(updates), **kw
        ),
    )


@quax.register(lax.scatter_add_p)
def scatter_add_p_ama(
    operand: ArrayLike,
    scatter_indices: MyArray,
    updates: ArrayLike,
    **kw: Any,
) -> MyArray:
    return MyArray(
        lax.scatter_add_p.bind(operand, scatter_indices.array, updates, **kw),
    )


# ==============================================================================


@quax.register(lax.scatter_max_p)
def scatter_max_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.scatter_min_p)
def scatter_min_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.scatter_mul_p)
def scatter_mul_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.scatter_p)
def scatter_array_like_my_array_array_like(
    arg0: ArrayLike, arg1: MyArray, arg2: ArrayLike, /, **kw: Any
) -> MyArray:
    return MyArray(lax.scatter_p.bind(arg0, arg1.array, arg2, **kw))


@quax.register(lax.scatter_p)
def scatter_array_like_array_like_my_array(
    arg0: ArrayLike, arg1: ArrayLike, arg2: MyArray, /, **kw: Any
) -> MyArray:
    return MyArray(lax.scatter_p.bind(arg0, arg1, arg2.array, **kw))


@quax.register(lax.scatter_p)
def scatter_my_array_array_like_array_like(
    arg0: MyArray, arg1: ArrayLike, arg2: ArrayLike, /, **kw: Any
) -> MyArray:
    return MyArray(lax.scatter_p.bind(arg0.array, arg1, arg2, **kw))


@quax.register(lax.scatter_p)
def scatter_my_array_my_array_array_like(
    arg0: MyArray, arg1: MyArray, arg2: ArrayLike, /, **kw: Any
) -> MyArray:
    return MyArray(lax.scatter_p.bind(arg0.array, arg1.array, arg2, **kw))


@quax.register(lax.scatter_p)
def scatter_array_like_my_array_my_array(
    arg0: ArrayLike, arg1: MyArray, arg2: MyArray, /, **kw: Any
) -> MyArray:
    return MyArray(lax.scatter_p.bind(arg0, arg1.array, arg2.array, **kw))


@quax.register(lax.scatter_p)
def scatter_my_array_array_like_my_array(
    arg0: MyArray, arg1: ArrayLike, arg2: MyArray, /, **kw: Any
) -> MyArray:
    return MyArray(lax.scatter_p.bind(arg0.array, arg1, arg2.array, **kw))


# ==============================================================================


@quax.register(lax.select_and_gather_add_p)
def select_and_gather_add_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.select_and_scatter_add_p)
def select_and_scatter_add_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.select_and_scatter_p)
def select_and_scatter_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.select_n_p)
def select_n_p_m(which: MyArray | ArrayLike, *cases: MyArray) -> MyArray:
    return MyArray(lax.select_n(unwrap(which), *[c.array for c in cases]))


@quax.register(lax.select_n_p)
def select_n_array_like_array_like_my_array(
    which: ArrayLike, case0: ArrayLike, case1: MyArray
) -> MyArray:
    return MyArray(lax.select_n(which, case0, case1.array))


@quax.register(lax.select_n_p)
def select_n_array_like_my_array_array_like(
    which: ArrayLike, case0: MyArray, case1: ArrayLike
) -> MyArray:
    return MyArray(lax.select_n(which, case0.array, case1))


@quax.register(lax.select_n_p)
def select_n_my_array_my_array_array_like(
    which: MyArray, case0: MyArray, case1: ArrayLike
) -> MyArray:
    return MyArray(lax.select_n(which.array, case0.array, case1))


@quax.register(lax.select_n_p)
def select_n_my_array_array_like_array_like(
    which: MyArray, case0: ArrayLike, case1: ArrayLike
) -> MyArray:
    return MyArray(lax.select_n(which.array, case0, case1))


@quax.register(lax.select_n_p)
def select_n_my_array_array_like_my_array(
    which: MyArray, case0: ArrayLike, case1: MyArray
) -> MyArray:
    return MyArray(lax.select_n(which.array, case0, case1.array))


# ==============================================================================


@quax.register(lax.sharding_constraint_p)
def sharding_constraint_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.shift_left_p)
def shift_left_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.shift_left_p.bind(x.array, unwrap(y)))


# ==============================================================================


@quax.register(lax.shift_right_arithmetic_p)
def shift_right_arithmetic_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.shift_right_arithmetic_p.bind(x.array, unwrap(y)))


# ==============================================================================


@quax.register(lax.shift_right_logical_p)
def shift_right_logical_p(x: MyArray, y: ArrayLike) -> MyArray:
    return MyArray(lax.shift_right_logical_p.bind(x.array, y))


# ==============================================================================


@quax.register(lax.sign_p)
def sign_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.sign(x.array))


# ==============================================================================


@quax.register(lax.sin_p)
def sin_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.sin(x.array, **kw))


# ==============================================================================


@quax.register(lax.sinh_p)
def sinh_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.sinh(x.array))


# ==============================================================================


@quax.register(lax.slice_p)
def slice_p(
    operand: MyArray,
    *,
    start_indices: Any,
    limit_indices: Any,
    strides: Any,
) -> MyArray:
    return replace(
        operand,
        array=lax.slice_p.bind(
            operand.array,
            start_indices=start_indices,
            limit_indices=limit_indices,
            strides=strides,
        ),
    )


# ==============================================================================


@quax.register(lax.split_p)
def split_p(x: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.split_p.bind(x.array, **kw)]


# ==============================================================================


@quax.register(lax.sort_p)
def sort_p_m(*args: MyArray, **kw: Any) -> list[MyArray]:
    args = [arg.array for arg in args]
    return [MyArray(x) for x in lax.sort_p.bind(*args, **kw)]


@quax.register(lax.sort_p)
def sort_p_ma(arg0: MyArray, arg1: ArrayLike, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.sort_p.bind(arg0.array, arg1, **kw)]


@quax.register(lax.sort_p)
def sort_p_mma(
    arg0: MyArray, arg1: MyArray, arg2: ArrayLike, /, **kw: Any
) -> list[MyArray]:
    return [MyArray(x) for x in lax.sort_p.bind(arg0.array, arg1.array, arg2, **kw)]


# ==============================================================================


@quax.register(lax.square_p)
def square(x: MyArray) -> MyArray:
    return replace(x, array=lax.square_p.bind(x.array))


# ==============================================================================


@quax.register(lax.sqrt_p)
def sqrt_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.sqrt_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.squeeze_p)
def squeeze_p(x: MyArray, **kw: Any) -> MyArray:
    return replace(x, array=lax.squeeze_p.bind(x.array, **kw))


# ==============================================================================

if JAX_GE_0_10_1:

    @quax.register(lax.stack_p)
    def stack_p(*xs: MyArray, **kw: Any) -> MyArray:
        return MyArray(lax.stack_p.bind(*[x.array for x in xs], **kw))


# ==============================================================================


@quax.register(lax.stop_gradient_p)
def stop_gradient_p(x: MyArray) -> MyArray:
    return replace(x, array=lax.stop_gradient_p.bind(x.array))


# ==============================================================================
# Subtraction


@quax.register(lax.sub_p)
def sub_p_m(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.sub_p.bind(x.array, unwrap(y)))


@quax.register(lax.sub_p)
def sub_p_am(x: ArrayLike, y: MyArray) -> MyArray:
    return MyArray(lax.sub_p.bind(x, y.array))


# ==============================================================================


@quax.register(lax.tan_p)
def tan_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.tan_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.tanh_p)
def tanh_p(x: MyArray, /, **kw: Any) -> MyArray:
    return replace(x, array=lax.tanh_p.bind(x.array, **kw))


# ==============================================================================

if JAX_VERSION >= Version("0.9.0"):

    @quax.register(lax.tile_p)
    def tile_p(x: MyArray, /, **kw: Any) -> MyArray:
        return replace(x, array=lax.tile_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.top_k_p)
def top_k_p(operand: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.top_k(operand.array, **kw)]


# ==============================================================================


@quax.register(lax.transpose_p)
def transpose_p(operand: MyArray, /, **kw: Any) -> MyArray:
    return replace(operand, array=lax.transpose_p.bind(operand.array, **kw))


# ==============================================================================

if JAX_GE_0_11_0:

    @quax.register(lax.unstack_p)
    def unstack_p(x: MyArray, /, **kw: Any) -> list[MyArray]:
        return [MyArray(y) for y in lax.unstack_p.bind(x.array, **kw)]


# ==============================================================================


@quax.register(lax.while_p)
def while_p() -> MyArray:
    raise NotImplementedError


# ==============================================================================


@quax.register(lax.xor_p)
def xor_p(x: MyArray, y: MyArray | ArrayLike) -> MyArray:
    return MyArray(lax.xor_p.bind(x.array, y.array if isinstance(y, MyArray) else y))


# ==============================================================================


@quax.register(lax.zeta_p)
def zeta_p(x: MyArray, q: ArrayLike) -> MyArray:
    return replace(x, array=lax.zeta_p.bind(x.array, q))


# ==============================================================================


@quax.register(lax.linalg.cholesky_p)
def cholesky_p(x: MyArray, **kw: Any) -> MyArray:
    return replace(x, array=lax.linalg.cholesky_p.bind(x.array, **kw))


# ==============================================================================


@quax.register(lax.linalg.eig_p)
def eig_p(x: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.linalg.eig_p.bind(x.array, **kw)]


# ==============================================================================


@quax.register(lax.linalg.eigh_p)
def eigh_p(x: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.linalg.eigh_p.bind(x.array, **kw)]


# ==============================================================================


@quax.register(lax.linalg.hessenberg_p)
def hessenberg_p(x: MyArray, /) -> MyArray:
    return [MyArray(x) for x in lax.linalg.hessenberg_p.bind(x.array)]


# ==============================================================================


@quax.register(lax.linalg.lu_p)
def lu(x: MyArray, /) -> MyArray:
    return [MyArray(x) for x in lax.linalg.lu_p.bind(x.array)]


# ==============================================================================


@quax.register(lax.linalg.householder_product_p)
def householder_product_p(a: MyArray, taus: MyArray, /) -> MyArray:
    return MyArray(lax.linalg.householder_product_p.bind(a.array, taus.array))


# ==============================================================================


@quax.register(lax.linalg.triangular_solve_p)
def triangular_solve_p(arg0: MyArray, arg1: MyArray, /, **kw: Any) -> MyArray:
    return MyArray(lax.linalg.triangular_solve_p.bind(arg0.array, arg1.array, **kw))


# ==============================================================================


@quax.register(lax.linalg.qr_p)
def qr_p(arg: MyArray, /, **kw: Any) -> MyArray:
    return [MyArray(x) for x in lax.linalg.qr_p.bind(arg.array, **kw)]


# ==============================================================================


@quax.register(lax.linalg.schur_p)
def schur_p(arg: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.linalg.schur_p.bind(arg.array, **kw)]


# ==============================================================================


@quax.register(lax.linalg.svd_p)
def svd_p(arg: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.linalg.svd_p.bind(arg.array, **kw)]


# ==============================================================================


@quax.register(lax.linalg.tridiagonal_p)
def tridiagonal_p(arg: MyArray, /, **kw: Any) -> list[MyArray]:
    return [MyArray(x) for x in lax.linalg.tridiagonal_p.bind(arg.array, **kw)]
