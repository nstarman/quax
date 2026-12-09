"""`quax.register`: union expansion, parameter filtering, and unwrapped rules."""

from typing import Any

import equinox as eqx
import jax
import jax.extend.core as jexc
import jax.lax as lax
import jax.numpy as jnp
import pytest
from jaxtyping import ArrayLike

import quax
from quax._compat import typeof


class Boxed(quax.ArrayValue):
    """A value of this test module's own, so its rules collide with nobody's."""

    array: jax.Array = eqx.field(converter=jnp.asarray)

    def materialise(self) -> jax.Array:
        return self.array

    def aval(self) -> jax.core.ShapedArray:
        return typeof(self.array)


def _signatures(primitive: jexc.Primitive) -> set[tuple[Any, ...]]:
    return {
        tuple(m.signature.types)
        for m in quax._dispatch._rules[primitive].methods
        if Boxed in m.signature.types
    }


def _fresh(name: str, *, multiple_results: bool = False) -> jexc.Primitive:
    primitive = jexc.Primitive(name)
    primitive.multiple_results = multiple_results
    return primitive


def test_a_mixed_union_is_expanded_without_the_all_array_case():
    primitive = _fresh("test_expand")

    @quax.register(primitive)
    def expand_boxed(x: Boxed | ArrayLike, y: Boxed | ArrayLike) -> Any:
        return x

    sigs = _signatures(primitive)
    assert len(sigs) == 3
    assert not any(all(t is not Boxed for t in sig) for sig in sigs)


def test_an_unmixed_rule_is_registered_once():
    primitive = _fresh("test_plain")

    @quax.register(primitive)
    def plain_boxed(x: Boxed, y: ArrayLike) -> Any:
        return x

    assert len(quax._dispatch._rules[primitive].methods) == 1


def test_a_rule_receives_only_the_params_it_names():
    """`mul_p` passes `out_dtype` (on newer JAX); a rule need not accept it."""
    seen: list[dict[str, Any]] = []

    @quax.register(lax.mul_p)
    def mul_boxed_boxed(x: Boxed, y: Boxed) -> Boxed:
        seen.append({})
        return Boxed(x.array * y.array)

    out = quax.quaxify(lambda a, b: a * b)(Boxed(2.0), Boxed(3.0))
    assert float(out.array) == 6.0
    assert seen


def test_a_rule_with_kwargs_receives_every_param():
    primitive = _fresh("test_kwargs")
    got: dict[str, Any] = {}

    @quax.register(primitive)
    def kwargs_boxed(x: Boxed, **params: Any) -> Any:
        got.update(params)
        return x

    (method,) = quax._dispatch._rules[primitive].methods
    method.implementation(Boxed(1.0), a=1, b=2)
    assert got == {"a": 1, "b": 2}


def test_a_named_keyword_param_is_forwarded_and_others_dropped():
    primitive = _fresh("test_named")
    got: dict[str, Any] = {}

    @quax.register(primitive)
    def named_boxed(x: Boxed, *, a: int) -> Any:
        got["a"] = a
        return x

    (method,) = quax._dispatch._rules[primitive].methods
    method.implementation(Boxed(1.0), a=1, b=2)
    assert got == {"a": 1}


class _Unwrapping(Boxed):
    """`unwrap=` hooks without hijax: the 'leaf' is the plain array."""

    @classmethod
    def unwrap_operands(cls, args: tuple[Any, ...], /) -> list[Any]:
        return [a.array if isinstance(a, cls) else a for a in args]

    @classmethod
    def wrap_result(cls, args: tuple[Any, ...], out: Any, /) -> Any:
        return cls(out)


def test_unwrap_passes_inner_values_and_wraps_the_result():
    primitive = _fresh("test_unwrap")
    quax.register(primitive, unwrap=_Unwrapping)(lambda x, y: x + y)

    methods = quax._dispatch._rules[primitive].methods
    assert len(methods) == 3  # (U, U), (U, array), (array, U)
    method = next(
        m for m in methods if tuple(m.signature.types) == (_Unwrapping, _Unwrapping)
    )
    out = method.implementation(_Unwrapping(1.0), _Unwrapping(2.0))
    assert isinstance(out, _Unwrapping)
    assert float(out.array) == 3.0


def test_unwrap_arity_ignores_defaulted_positionals():
    """`hi.sum(q, axes=None)` is unary; it used to register binary rules."""
    primitive = _fresh("test_default")
    quax.register(primitive, unwrap=_Unwrapping)(lambda q, axes=None: q)

    (method,) = quax._dispatch._rules[primitive].methods
    assert tuple(method.signature.types) == (_Unwrapping,)


def test_unwrap_refuses_star_args():
    with pytest.raises(TypeError, match=r"takes `\*args`"):
        quax.register(_fresh("test_star"), unwrap=_Unwrapping)(lambda *a: a[0])


def test_unwrap_needs_the_hooks():
    with pytest.raises(TypeError, match="unwrap_operands"):
        quax.register(_fresh("test_nohooks"), unwrap=Boxed)(lambda x: x)
