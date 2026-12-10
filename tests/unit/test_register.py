"""`quax.register`: parameter filtering and unwrapped rules."""

import sys
from typing import Any

import equinox as eqx
import jax
import jax.extend.core as jexc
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


def test_an_unmixed_rule_is_registered_once():
    primitive = _fresh("test_plain")

    @quax.register(primitive)
    def plain_boxed(x: Boxed, y: ArrayLike) -> Any:
        return x

    assert len(quax._dispatch._rules[primitive].methods) == 1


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
    method.implementation(Boxed(1.0), a=1, b=None)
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
    with pytest.raises(TypeError, match="does not accept"):
        method.implementation(_Unwrapping(1.0), axes=(0,))
    # A param left at None is still dropped.
    method.implementation(_Unwrapping(1.0), out_sharding=None)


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


def test_a_union_rule_is_registered_as_written():
    """No expansion: one method, and a more specific rule still wins."""
    primitive = _fresh("test_union")

    @quax.register(primitive)
    def specific_boxed_boxed(x: Boxed, y: Boxed) -> str:
        return "specific"

    @quax.register(primitive)
    def general_boxed(x: Boxed | ArrayLike, y: Boxed | ArrayLike) -> str:
        return "general"

    function = quax._dispatch._rules[primitive]
    assert len(function.methods) == 2
    method, _ = function.resolve_method((Boxed(1.0), Boxed(2.0)))
    assert method(Boxed(1.0), Boxed(2.0)) == "specific"


def test_a_rule_with_an_optional_operand_still_matches_both_arities():
    primitive = _fresh("test_optional")

    @quax.register(primitive)
    def optional_boxed(x: Boxed, y: Boxed | ArrayLike = 0) -> str:
        return "ok"

    function = quax._dispatch._rules[primitive]
    for args in [(Boxed(1.0),), (Boxed(1.0), Boxed(2.0))]:
        method, _ = function.resolve_method(args)
        assert method(*args) == "ok"


def test_unwrap_ignores_annotations():
    """Operand types come from `unwrap`, not from annotations on the leaf function."""
    primitive = _fresh("test_ignore_ann")

    def leafy(x: jax.Array) -> Any:
        return x

    quax.register(primitive, unwrap=_Unwrapping)(leafy)
    assert len(quax._dispatch._rules[primitive].methods) == 1


def test_an_unnamed_none_param_is_dropped():
    primitive = _fresh("test_none_dropped")

    @quax.register(primitive)
    def none_boxed(x: Boxed) -> Any:
        return x

    (method,) = quax._dispatch._rules[primitive].methods
    out = method.implementation(Boxed(1.0), out_dtype=None, out_sharding=None)
    assert isinstance(out, Boxed)


def test_an_unnamed_param_with_a_value_is_an_error():
    """Dropping `axes=(0,)` would silently sum every axis."""
    primitive = _fresh("test_value_kept")

    @quax.register(primitive)
    def value_boxed(x: Boxed) -> Any:
        return x

    (method,) = quax._dispatch._rules[primitive].methods
    with pytest.raises(TypeError, match=r"does not accept .*'axes'"):
        method.implementation(Boxed(1.0), axes=(0,))


def test_a_callable_object_rule_is_not_mutated():
    class Rule:
        scale: "int"

        def __call__(self, x: Boxed, *, k: int = 1) -> Any:
            return x

    before = dict(Rule.__annotations__)
    primitive = _fresh("test_callable_value")
    quax.register(primitive)(Rule())
    function = quax._dispatch._rules[primitive]
    repr(function.methods)
    assert Rule.__annotations__ == before
    method, _ = function.resolve_method((Boxed(1.0),))
    assert isinstance(method(Boxed(1.0), out_dtype=None), Boxed)


def test_generated_unwrap_rules_are_named_after_the_primitive():
    import functools

    primitive = _fresh("test_named_prim")
    quax.register(primitive, unwrap=_Unwrapping)(
        functools.partial(lambda x, *, k: x, k=2)
    )
    (method,) = quax._dispatch._rules[primitive].methods
    assert method.implementation.__name__ == "test_named_prim__unwrapping"


def test_a_partial_rule_in_a_future_annotations_module(tmp_path, monkeypatch):
    module = tmp_path / "partial_mod.py"
    module.write_text(
        "from __future__ import annotations\n"
        "import functools\n"
        "import equinox as eqx, jax, jax.numpy as jnp, quax\n"
        "from jax import lax\n"
        "class P(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
        "def impl(tag: str, x: P, y: P) -> P:\n"
        "    return P(x.array - y.array)\n"
        "quax.register(lax.sub_p)(functools.partial(impl, 't'))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import partial_mod  # type: ignore[import-not-found]

    out = quax.quaxify(lambda a, b: a - b)(partial_mod.P(3.0), partial_mod.P(1.0))
    assert float(out.array) == 2.0


def test_a_bound_method_rule_in_a_future_annotations_module(tmp_path, monkeypatch):
    module = tmp_path / "method_mod.py"
    module.write_text(
        "from __future__ import annotations\n"
        "import equinox as eqx, jax, jax.numpy as jnp, quax\n"
        "from jax import lax\n"
        "class B(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
        "class Rules:\n"
        "    def neg(self, x: B) -> B:\n"
        "        return B(-x.array)\n"
        "    @classmethod\n"
        "    def abs(cls, x: B) -> B:\n"
        "        return B(jnp.abs(x.array))\n"
        "quax.register(lax.neg_p)(Rules().neg)\n"
        "quax.register(lax.abs_p)(Rules.abs)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import method_mod  # type: ignore[import-not-found]

    b = method_mod.B(1.0)
    assert float(quax.quaxify(lambda a: -a)(b).array) == -1.0
    assert float(quax.quaxify(abs)(b).array) == 1.0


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


def test_an_unquoted_forward_reference_rule(tmp_path, monkeypatch):
    """On Python 3.14 (PEP 649) reading such annotations early would raise."""
    module = tmp_path / "unquoted_mod.py"
    module.write_text(
        "import equinox as eqx, jax, jax.numpy as jnp, quax, sys\n"
        "from jax import lax\n"
        "if sys.version_info >= (3, 14):\n"
        "    @quax.register(lax.mul_p)\n"
        "    def mul_later(x: Later3, y: Later3) -> Later3:\n"
        "        return Later3(x.array * y.array)\n"
        "else:\n"
        "    @quax.register(lax.mul_p)\n"
        "    def mul_later(x: 'Later3', y: 'Later3') -> 'Later3':\n"
        "        return Later3(x.array * y.array)\n"
        "class Later3(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import unquoted_mod  # type: ignore[import-not-found]

    later = unquoted_mod.Later3
    # Also gets only the params it names: `mul_p` may pass `out_dtype=None`.
    out = quax.quaxify(lambda a, b: a * b)(later(2.0), later(3.0))
    assert float(out.array) == 6.0


def test_a_jit_wrapped_rule_is_filtered():
    primitive = _fresh("test_jitted")

    @quax.register(primitive)
    @jax.jit
    def jitted_boxed(x: Boxed) -> Any:
        return x

    (method,) = quax._dispatch._rules[primitive].methods
    out = method.implementation(Boxed(1.0), out_dtype=None)
    assert isinstance(out, Boxed)


@pytest.mark.skipif(
    __import__("sys").version_info < (3, 14), reason="PEP 649 lazy annotations"
)
def test_an_annotation_that_raises_attributeerror_until_later(tmp_path, monkeypatch):
    module = tmp_path / "attr_mod.py"
    module.write_text(
        "import sys, equinox as eqx, jax, jax.numpy as jnp, quax\n"
        "from jax import lax\n"
        "ns = sys.modules[__name__]\n"
        "@quax.register(lax.neg_p)\n"
        "def neg_later(x: ns.Later4) -> ns.Later4:\n"
        "    return Later4(-x.array)\n"
        "class Later4(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import attr_mod  # type: ignore[import-not-found]

    out = quax.quaxify(lambda a: -a)(attr_mod.Later4(1.0))
    assert float(out.array) == -1.0


def test_a_defaulted_positional_param_still_receives_a_primitive_param():
    """As on main: `def rule(x, axes=None)` gets `axes` by keyword."""
    primitive = _fresh("test_pok_default")
    got: dict[str, Any] = {}

    @quax.register(primitive)
    def pok_boxed(x: Boxed, axes: Any = None) -> Any:
        got["axes"] = axes
        return x

    function = quax._dispatch._rules[primitive]
    method, _ = function.resolve_method((Boxed(1.0),))
    method(Boxed(1.0), axes=(0,), out_sharding=None)
    assert got == {"axes": (0,)}


def test_partial_of_jit_wrapped_rule_is_filtered(recwarn):
    """`partial(jax.jit(rule))` is unwrapped like a bare `jax.jit(rule)`."""
    import functools
    import warnings

    import jax
    import jax.numpy as jnp
    from jax import lax

    import quax

    class Z(quax.ArrayValue):
        x: jax.Array

        def aval(self):
            return jax.core.ShapedArray(self.x.shape, self.x.dtype)

        def materialise(self):
            return self.x

    def r(x: Z, *, axes):
        return Z(jnp.sum(x.x, axis=axes))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quax.register(lax.reduce_sum_p)(
            functools.partial(jax.jit(r, static_argnames="axes"))
        )
    out = quax.quaxify(lambda a: a.sum())(Z(jnp.arange(3.0)))
    assert isinstance(out, Z)
    assert out.x == 3.0


def test_jit_of_partial_and_annotated_partial_rules_are_filtered():
    """`jax.jit(partial(rule))` is filtered, and keeps `Annotated` hints."""
    import functools
    import warnings
    from typing import Annotated

    import jax
    import jax.numpy as jnp
    from jax import lax

    import quax
    from quax._dispatch import _filtering

    class Z3(quax.ArrayValue):
        x: jax.Array

        def aval(self):
            return jax.core.ShapedArray(self.x.shape, self.x.dtype)

        def materialise(self):
            return self.x

    def r(x: Z3, *, axes, k=None):
        return Z3(jnp.sum(x.x, axis=axes))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quax.register(lax.reduce_sum_p)(
            jax.jit(functools.partial(r, k=1), static_argnames="axes")
        )
    out = quax.quaxify(lambda a: a.sum())(Z3(jnp.arange(3.0)))
    assert isinstance(out, Z3)
    assert out.x == 3.0

    Tagged = Annotated[Z3, "tag"]

    def s(x: Tagged, *, k=None):
        return x

    wrapped = _filtering(functools.partial(s, k=1), lambda p: p)
    assert wrapped.__annotations__["x"] == Tagged


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649 lazy annotations")
def test_mixed_quoted_and_unquoted_forward_references(tmp_path, monkeypatch):
    """Python 3.14: an unquoted and a quoted forward reference in one rule."""
    module = tmp_path / "fwd_mixed_mod.py"
    module.write_text(
        "import equinox as eqx, jax, jax.numpy as jnp, quax\n"
        "from jax import lax\n"
        "@quax.register(lax.mul_p)\n"
        "def mul_mixed(x: Mixed, y: 'Mixed') -> 'Mixed':\n"
        "    return Mixed(x.array * y.array)\n"
        "class Mixed(quax.ArrayValue):\n"
        "    array: jax.Array = eqx.field(converter=jnp.asarray)\n"
        "    def materialise(self): return self.array\n"
        "    def aval(self):\n"
        "        return jax.core.ShapedArray(self.array.shape, self.array.dtype)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import fwd_mixed_mod  # type: ignore[import-not-found]

    out = quax.quaxify(lambda a: a * a)(fwd_mixed_mod.Mixed(3.0))
    assert isinstance(out, fwd_mixed_mod.Mixed)
    assert float(out.array) == 9.0
