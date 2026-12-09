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


def test_a_forward_reference_annotation_still_dispatches(tmp_path, monkeypatch):
    """A rule may name a class defined later in its own module."""
    module = tmp_path / "fwd_rules_mod.py"
    module.write_text(
        "import equinox as eqx, jax, jax.numpy as jnp, quax\n"
        "from jax import lax\n"
        "@quax.register(lax.neg_p)\n"
        "def neg_later(x: 'Later') -> 'Later':\n"
        "    return Later(-x.array)\n"
        "class Later(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import fwd_rules_mod  # type: ignore[import-not-found]

    out = quax.quaxify(lambda a: -a)(fwd_rules_mod.Later(1.0))
    assert isinstance(out, fwd_rules_mod.Later)
    assert float(out.array) == -1.0


def test_unwrap_with_no_matching_operand_is_an_error():
    """It used to register nothing, so the error came only at dispatch."""

    def jax_array_rule(x: jax.Array) -> Any:
        return x

    with pytest.raises(TypeError, match="no operand"):
        quax.register(_fresh("test_nomatch2"), unwrap=_Unwrapping)(jax_array_rule)


def test_generic_leaf_types_are_not_claimed():
    from quax._dispatch import _leaf_owners, _register_leaf_type

    for leaf in (Any, object, int, jax.Array, Boxed):
        _register_leaf_type(leaf, _Unwrapping)
        assert leaf not in _leaf_owners


def test_two_unrelated_classes_make_inference_ambiguous():
    from quax._dispatch import _leaf_owners, _register_leaf_type

    class Leaf:
        pass

    class Sub(_Unwrapping):
        pass

    _register_leaf_type(Leaf, _Unwrapping)
    _register_leaf_type(Leaf, Sub)  # a subclass re-declaring keeps the base
    assert _leaf_owners[Leaf] == [_Unwrapping]

    class Unrelated:
        pass

    # Declaring is allowed (a downstream class may reuse a leaf type)...
    _register_leaf_type(Leaf, Unrelated)

    # ...but inferring `unwrap=` from it is ambiguous.
    def ambiguous(q: Leaf) -> Any:
        return q

    with pytest.raises(TypeError, match="all declare"):
        quax.register(_fresh("test_ambiguous"))(ambiguous)
    # An explicit `unwrap=` still works.
    quax.register(_fresh("test_explicit"), unwrap=_Unwrapping)(ambiguous)
    del _leaf_owners[Leaf]


def test_a_union_copy_does_not_replace_a_specific_rule():
    primitive = _fresh("test_specific")

    @quax.register(primitive)
    def specific_boxed_boxed(x: Boxed, y: Boxed) -> str:
        return "specific"

    @quax.register(primitive)
    def general_boxed(x: Boxed | ArrayLike, y: Boxed) -> str:
        return "general"

    method, _ = quax._dispatch._rules[primitive].resolve_method(
        (Boxed(1.0), Boxed(2.0))
    )
    assert method(Boxed(1.0), Boxed(2.0)) == "specific"


def test_a_redeclared_class_replaces_its_old_self():
    """A module reload defines the class again under the same name."""
    from quax._dispatch import _leaf_owners, _register_leaf_type

    class Leaf:
        pass

    def make() -> type:
        class Owner(_Unwrapping):
            pass

        return Owner

    first, second = make(), make()
    _register_leaf_type(Leaf, first)
    _register_leaf_type(Leaf, second)
    assert _leaf_owners[Leaf] == [second]
    del _leaf_owners[Leaf]


def test_partials_and_callable_objects_can_be_unwrapped():
    import functools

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
    with pytest.raises(TypeError, match="positional-only"):
        method.implementation(_Unwrapping(1.0), axes=(0,))
    # Other params are still dropped.
    method.implementation(_Unwrapping(1.0), out_sharding=None)


def test_a_rule_on_a_leaf_type_before_it_is_declared_warns():
    from quax._dispatch import _leaf_owners, _register_leaf_type

    class Leaf:
        pass

    def early(q: Leaf) -> Any:
        return q

    quax.register(_fresh("test_early"))(early)
    with pytest.warns(UserWarning, match="never match"):
        _register_leaf_type(Leaf, _Unwrapping)
    del _leaf_owners[Leaf]


def test_a_forward_reference_rule_still_gets_only_named_params(tmp_path, monkeypatch):
    module = tmp_path / "fwd_params_mod.py"
    module.write_text(
        "import equinox as eqx, jax, jax.numpy as jnp, quax\n"
        "from jax import lax\n"
        "@quax.register(lax.mul_p)\n"
        "def mul_later(x: 'Later2', y: 'Later2') -> 'Later2':\n"
        "    return Later2(x.array * y.array)\n"
        "class Later2(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import fwd_params_mod  # type: ignore[import-not-found]

    later = fwd_params_mod.Later2
    out = quax.quaxify(lambda a, b: a * b)(later(2.0), later(3.0))
    assert float(out.array) == 6.0
