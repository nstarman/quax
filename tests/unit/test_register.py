"""`quax.register(..., unwrap=...)`: unwrapped rules and their params."""

import functools
from typing import Any

import equinox as eqx
import jax
import jax.extend.core as jexc
import jax.numpy as jnp
import pytest
from jax._src.ad_checkpoint import remat_p
from jaxtyping import ArrayLike

import quax
from quax._compat import typeof
from quax._dispatch import _bind_dense_directly, _bind_when_dense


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


def test_an_unmixed_rule_is_registered_once():
    primitive = _fresh("test_plain")

    @quax.register(primitive)
    def plain_boxed(x: Boxed, y: ArrayLike) -> Any:
        return x

    assert len(quax._dispatch._rules[primitive].methods) == 1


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


def test_partials_and_callable_objects_can_be_unwrapped():
    def scaled(x, *, k):
        return x * k

    class Callable_:
        def __call__(self, x):
            return x

    quax.register(_fresh("test_partial"), unwrap=_Unwrapping)(
        functools.partial(scaled, k=2)
    )
    quax.register(_fresh("test_callable"), unwrap=_Unwrapping)(Callable_())


def test_a_positional_only_param_is_not_silently_dropped():
    """`fn(q, axes=None, /)` must not sum every axis when given `axes=`."""
    primitive = _fresh("test_posonly")
    quax.register(primitive, unwrap=_Unwrapping)(lambda q, axes=None, /: q)

    (method,) = quax._dispatch._rules[primitive].methods
    with pytest.raises(TypeError, match="does not accept"):
        method.implementation(_Unwrapping(1.0), axes=(0,))
    # A param left at None is still dropped.
    method.implementation(_Unwrapping(1.0), out_sharding=None)


def test_unwrap_ignores_annotations():
    """Operand types come from `unwrap`, not from annotations on the leaf function."""
    primitive = _fresh("test_ignore_ann")

    def leafy(x: jax.Array) -> Any:
        return x

    quax.register(primitive, unwrap=_Unwrapping)(leafy)
    assert len(quax._dispatch._rules[primitive].methods) == 1


def test_an_unnamed_none_param_is_dropped():
    primitive = _fresh("test_none_dropped")

    quax.register(primitive, unwrap=_Unwrapping)(lambda x: x)

    (method,) = quax._dispatch._rules[primitive].methods
    out = method.implementation(_Unwrapping(1.0), out_dtype=None, out_sharding=None)
    assert isinstance(out, _Unwrapping)


def test_an_unnamed_param_with_a_value_is_an_error():
    """Dropping `axes=(0,)` would silently sum every axis."""
    primitive = _fresh("test_value_kept")

    quax.register(primitive, unwrap=_Unwrapping)(lambda x: x)

    (method,) = quax._dispatch._rules[primitive].methods
    with pytest.raises(TypeError, match=r"does not accept .*'axes'"):
        method.implementation(_Unwrapping(1.0), axes=(0,))


def test_generated_unwrap_rules_are_named_after_the_primitive():
    primitive = _fresh("test_named_prim")
    quax.register(primitive, unwrap=_Unwrapping)(
        functools.partial(lambda x, *, k: x, k=2)
    )
    (method,) = quax._dispatch._rules[primitive].methods
    assert method.implementation.__name__ == "test_named_prim__unwrapping"


def test_an_operand_name_is_never_a_param():
    primitive = _fresh("test_operand_name")
    got: list[Any] = []
    quax.register(primitive, unwrap=_Unwrapping)(lambda q, y, *, k=None: got.append(k))
    method = next(
        m
        for m in quax._dispatch._rules[primitive].methods
        if tuple(m.signature.types) == (_Unwrapping, _Unwrapping)
    )
    with pytest.raises(TypeError, match=r"does not accept .*'q'"):
        method.implementation(_Unwrapping(1.0), _Unwrapping(2.0), q=3)


def test_unwrap_of_a_builtin_names_the_fix():
    with pytest.raises(TypeError, match="lambda that names them"):
        quax.register(_fresh("test_builtin"), unwrap=_Unwrapping)(max)


# ---------------------------------------------------------------------------
# Redefinition
# ---------------------------------------------------------------------------
# Plum keeps one rule per signature and reports a replacement when it resolves
# its pending registrations: at the first dispatch, or here on `.methods`.

_OVERWRITES = "overwrites the earlier definition"


def test_replacing_a_rule_warns():
    primitive = _fresh("test_replace")

    @quax.register(primitive)
    def first_boxed(x: Boxed) -> Any:
        return "first"

    @quax.register(primitive)
    def second_boxed(x: Boxed) -> Any:
        return "second"

    with pytest.warns(Warning, match=_OVERWRITES):
        (method,) = quax._dispatch._rules[primitive].methods
    assert method.implementation is second_boxed


def test_a_different_precedence_is_not_a_replacement(recwarn):
    primitive = _fresh("test_precedence")

    @quax.register(primitive)
    def low_boxed(x: Boxed) -> Any:
        return x

    @quax.register(primitive, precedence=1)
    def high_boxed(x: Boxed) -> Any:
        return x

    assert len(quax._dispatch._rules[primitive].methods) == 2
    assert not recwarn.list


def test_replacing_an_unwrapped_rule_warns():
    primitive = _fresh("test_replace_unwrap")

    def first(x, y):
        return x + y

    def second(x, y):
        return x * y

    quax.register(primitive, unwrap=_Unwrapping)(first)
    quax.register(primitive, unwrap=_Unwrapping)(second)
    with pytest.warns(Warning, match=_OVERWRITES):
        quax._dispatch._rules[primitive].methods


def test_registering_a_rule_takes_a_primitive_off_the_dense_fast_path():
    """A user's rule may match plain operands, so it must be dispatched to."""
    prim = jexc.Primitive("dense_fast_path_probe")
    _bind_when_dense.add(prim)

    @quax.register(prim)
    def _(x: quax.ArrayValue) -> quax.ArrayValue:  # pragma: no cover
        return x

    assert prim not in _bind_when_dense


def test_quaxs_own_rules_keep_their_primitives_on_the_dense_fast_path():
    assert remat_p in _bind_when_dense


def test_quaxs_own_rules_do_not_put_back_a_primitive_a_user_has_a_rule_for():
    """Quax adds a primitive to the fast path only when its rules are the only ones."""
    prim = jexc.Primitive("dense_fast_path_probe_2")

    @quax.register(prim)
    def users(x: quax.ArrayValue) -> quax.ArrayValue:  # pragma: no cover
        return x

    def quaxs_own(x: ArrayLike) -> Any:  # pragma: no cover
        return x

    quax.register(prim)(quaxs_own)
    _bind_dense_directly(prim, quaxs_own)
    assert prim not in _bind_when_dense

    other = jexc.Primitive("dense_fast_path_probe_3")
    quax.register(other)(quaxs_own)
    _bind_dense_directly(other, quaxs_own)
    assert other in _bind_when_dense


def test_a_forward_reference_rule_keeps_a_primitive_off_the_fast_path():
    """Checking the rules must not resolve a forward reference not defined yet."""
    prim = jexc.Primitive("dense_fast_path_probe_4")

    @quax.register(prim)
    def _(x: "_NotDefinedYet") -> Any:  # type: ignore[name-defined]  # noqa: F821  # pragma: no cover
        return x

    _bind_dense_directly(prim)  # does not raise

    assert prim not in _bind_when_dense
