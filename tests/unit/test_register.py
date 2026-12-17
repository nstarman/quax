"""`quax.register(..., unwrap=...)`: unwrapped rules and their params."""

import warnings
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
    import functools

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


def test_replacing_a_rule_warns_at_the_registration():
    """Plum keeps one rule per signature; the replacement used to be silent."""
    primitive = _fresh("test_replace")

    @quax.register(primitive)
    def first_boxed(x: Boxed) -> Any:
        return "first"

    with pytest.warns(
        UserWarning, match=r"second_boxed.* replaces .*first_boxed"
    ) as rec:

        @quax.register(primitive)
        def second_boxed(x: Boxed) -> Any:
            return "second"

    assert rec[0].filename == __file__  # points at the user's registration
    (method,) = quax._dispatch._rules[primitive].methods
    assert method.implementation is second_boxed


def test_registering_the_same_function_again_is_quiet(recwarn):
    """Re-running a notebook cell, say, should not warn."""
    primitive = _fresh("test_same_again")

    def again_boxed(x: Boxed) -> Any:
        return x

    quax.register(primitive)(again_boxed)
    quax.register(primitive)(again_boxed)

    assert not recwarn.list


def test_a_different_precedence_is_not_a_replacement(recwarn):
    primitive = _fresh("test_precedence")

    @quax.register(primitive)
    def low_boxed(x: Boxed) -> Any:
        return x

    @quax.register(primitive, precedence=1)
    def high_boxed(x: Boxed) -> Any:
        return x

    assert not recwarn.list
    assert len(quax._dispatch._rules[primitive].methods) == 2


def test_replacing_an_unwrapped_rule_warns():
    """`unwrap=` generates its methods, so it is reported against the user's rule."""
    primitive = _fresh("test_replace_unwrap")

    def first(x, y):
        return x + y

    def second(x, y):
        return x * y

    quax.register(primitive, unwrap=_Unwrapping)(first)
    with pytest.warns(UserWarning, match=r"second.* replaces .*first"):
        quax.register(primitive, unwrap=_Unwrapping)(second)


def test_re_running_a_module_level_definition_is_quiet(recwarn):
    """A re-run notebook cell makes a new function from the same definition."""
    primitive = _fresh("test_rerun")
    source = "def rerun_boxed(x: Boxed) -> Any:\n    return x\n"
    for _ in range(2):
        namespace = {"__name__": "notebook_cell", "Boxed": Boxed, "Any": Any}
        exec(source, namespace)  # noqa: S102
        quax.register(primitive)(namespace["rerun_boxed"])

    assert not recwarn.list


def test_replacing_one_lambda_with_another_warns():
    """Every lambda is called `<lambda>`, so a name match proves nothing."""
    primitive = _fresh("test_lambdas")
    quax.register(primitive, unwrap=_Unwrapping)(lambda x, y: x + y)
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive, unwrap=_Unwrapping)(lambda x, y: x * y)


def test_closures_over_different_values_warn():
    primitive = _fresh("test_closures")

    def make(k):
        def scaled_boxed(x: Boxed) -> Any:
            return k

        return scaled_boxed

    quax.register(primitive)(make(1))
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(make(2))


def test_an_unwrap_replacement_warns_once():
    primitive = _fresh("test_warn_once")
    quax.register(primitive, unwrap=_Unwrapping)(lambda x, y: x + y)
    with pytest.warns(UserWarning, match="replaces") as rec:
        quax.register(primitive, unwrap=_Unwrapping)(lambda x, y: x * y)
    assert len([w for w in rec if "replaces" in str(w.message)]) == 1


def test_re_registering_a_self_referencing_closure_warns():
    primitive = _fresh("test_self_ref")

    def make():
        def self_ref_boxed(x: Boxed) -> Any:
            return self_ref_boxed

        return self_ref_boxed

    quax.register(primitive)(make())
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(make())


def test_defaults_that_differ_warn():
    primitive = _fresh("test_defaults")

    def make(k):
        def default_boxed(x: Boxed, k=k) -> Any:
            return k

        return default_boxed

    quax.register(primitive)(make(1))
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(make(2))


def test_a_replacement_raised_as_an_error_leaves_the_record_consistent():
    primitive = _fresh("test_as_error")

    def first_err(x: Boxed) -> Any:
        return 1

    def second_err(x: Boxed) -> Any:
        return 2

    quax.register(primitive)(first_err)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning):
            quax.register(primitive)(second_err)
    # plum now holds `second_err`, and so does Quax's record.
    with pytest.warns(UserWarning, match=r"first_err.* replaces .*second_err"):
        quax.register(primitive)(first_err)


def test_bound_methods_of_different_instances_warn():
    primitive = _fresh("test_bound")

    class Rules:
        def rule(self, x: Boxed) -> Any:
            return self

    quax.register(primitive)(Rules().rule)
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(Rules().rule)


def test_closures_over_helpers_over_different_values_warn():
    primitive = _fresh("test_nested_closures")

    def make(k):
        def helper(x):
            return x * k

        def nested_boxed(x: Boxed) -> Any:
            return helper(x)

        return nested_boxed

    quax.register(primitive)(make(1))
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(make(2))


def test_replacing_the_short_signature_of_a_defaulted_rule_warns():
    primitive = _fresh("test_defaulted_sig")

    def two_boxed(x: Boxed, y: Boxed | None = None) -> Any:
        return 2

    def one_boxed(x: Boxed) -> Any:
        return 1

    quax.register(primitive)(two_boxed)
    with pytest.warns(UserWarning, match=r"one_boxed.* replaces .*two_boxed"):
        quax.register(primitive)(one_boxed)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (lambda x, y: x * 2, lambda x, y: x * 2.0),
        (lambda q, *, axes, **kw: (q, axes), lambda q, *, axis, **kw: (q, axis)),
    ],
)
def test_lambdas_differing_in_a_constant_type_or_a_name_warn(first, second):
    primitive = _fresh("test_const_type")
    quax.register(primitive, unwrap=_Unwrapping)(first)
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive, unwrap=_Unwrapping)(second)


def test_a_rule_with_a_forward_reference_registers_quietly(recwarn):
    """Its signature cannot be known yet, so it is not checked, nor refused."""
    primitive = _fresh("test_forward_ref")

    def fwd_boxed(x: "NotYetDefined") -> Any:  # noqa: F821
        return 1

    quax.register(primitive)(fwd_boxed)
    quax.register(primitive)(fwd_boxed)

    assert not recwarn.list


def test_closures_over_arrays_of_different_shapes_warn():
    primitive = _fresh("test_shapes")

    def make(c):
        def shaped_boxed(x: Boxed) -> Any:
            return c

        return shaped_boxed

    quax.register(primitive)(make(jnp.array(2.0)))
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(make(jnp.array([2.0])))


def test_replacing_the_short_form_of_a_rule_with_varargs_warns():
    """Plum's shortened signatures for defaults drop the varargs."""
    primitive = _fresh("test_varargs_default")

    def with_rest(x: Boxed, y: int = 1, *rest: int) -> Any:
        return 1

    def without(x: Boxed) -> Any:
        return 2

    quax.register(primitive)(with_rest)
    with pytest.warns(UserWarning, match=r"without.* replaces .*with_rest"):
        quax.register(primitive)(without)


def test_two_definitions_under_one_name_warn():
    """`def _` twice in one module: same name, different definitions."""
    primitive = _fresh("test_same_name")
    namespace = {"__name__": "rules_module", "Boxed": Boxed, "Any": Any}
    rules = []
    for source in (
        "def _(x: Boxed) -> Any:\n    return 1\n",
        "\n\n\ndef _(x: Boxed) -> Any:\n    return 2\n",  # further down
    ):
        exec(compile(source, "rules_module.py", "exec"), namespace)  # noqa: S102
        rules.append(namespace["_"])

    quax.register(primitive)(rules[0])
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(rules[1])


@pytest.mark.filterwarnings("ignore:Could not resolve the type hint")
def test_a_rule_with_an_unhashable_annotation_registers():
    from typing import Annotated

    primitive = _fresh("test_unhashable")

    def annotated_boxed(x: Annotated[Boxed, {"a": 1}]) -> Any:
        return 1

    quax.register(primitive)(annotated_boxed)

    assert len(quax._dispatch._rules[primitive].methods) == 1


def test_re_running_a_decorated_module_level_rule_is_quiet(recwarn):
    primitive = _fresh("test_decorated_rerun")
    source = (
        "import functools\n"
        "def deco(f):\n"
        "    @functools.wraps(f)\n"
        "    def wrapper(*a, **k):\n"
        "        return f(*a, **k)\n"
        "    return wrapper\n"
        "@deco\n"
        "def decorated_rule(x: Boxed) -> Any:\n"
        "    return 1\n"
    )
    for _ in range(2):
        namespace = {"__name__": "notebook_cell", "Boxed": Boxed, "Any": Any}
        exec(compile(source, "<cell>", "exec"), namespace)  # noqa: S102
        quax.register(primitive)(namespace["decorated_rule"])

    assert not recwarn.list


def test_two_cells_defining_one_name_warn():
    """Jupyter names a cell's file by its contents, so two cells differ there."""
    primitive = _fresh("test_two_cells")
    rules = []
    for i, body in enumerate(("1", "2")):
        namespace = {"__name__": "__main__", "Boxed": Boxed, "Any": Any}
        source = f"def _(x: Boxed) -> Any:\n    return {body}\n"
        exec(compile(source, f"<ipython-input-{i}>", "exec"), namespace)  # noqa: S102
        rules.append(namespace["_"])

    quax.register(primitive)(rules[0])
    with pytest.warns(UserWarning, match="replaces"):
        quax.register(primitive)(rules[1])


def test_registering_a_rule_takes_a_primitive_off_the_dense_fast_path():
    """A user's rule may match plain operands, so it must be dispatched to."""
    from quax._dispatch import _bind_when_dense

    prim = jexc.Primitive("dense_fast_path_probe")
    _bind_when_dense.add(prim)

    @quax.register(prim)
    def _(x: quax.ArrayValue) -> quax.ArrayValue:  # pragma: no cover
        return x

    assert prim not in _bind_when_dense


def test_quaxs_own_rules_keep_their_primitives_on_the_dense_fast_path():
    from jax._src.ad_checkpoint import remat_p

    from quax._dispatch import _bind_when_dense

    assert remat_p in _bind_when_dense


def test_quaxs_own_rules_do_not_put_back_a_primitive_a_user_has_a_rule_for():
    """Quax adds a primitive to the fast path only when its rules are the only ones."""
    from quax._dispatch import _bind_dense_directly, _bind_when_dense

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
    from quax._dispatch import _bind_dense_directly, _bind_when_dense

    prim = jexc.Primitive("dense_fast_path_probe_4")

    @quax.register(prim)
    def _(x: "_NotDefinedYet") -> Any:  # type: ignore[name-defined]  # noqa: F821  # pragma: no cover
        return x

    _bind_dense_directly(prim)  # does not raise

    assert prim not in _bind_when_dense
