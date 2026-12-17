"""`jax.checkpoint` *inside* `quaxify`: the `remat_p` rule."""

import jax
import jax.numpy as jnp
import pytest

import quax
from quax.examples.lora import LoraArray
from quax.examples.unitful import meters, Unitful
from quax.examples.zero import Zero


def _remat_eqns(jaxpr):
    return [e for e in jaxpr.eqns if e.primitive.name.startswith("remat")]


def test_a_value_flows_through_checkpoint():
    """This used to materialise the value, which `Unitful` refuses to do."""
    f = quax.quaxify(jax.checkpoint(lambda a: a * a))
    x = Unitful(jnp.arange(3.0), meters)

    out = f(x)

    assert isinstance(out, Unitful)
    assert out.units == {meters: 2}
    assert jnp.array_equal(out.array, jnp.arange(3.0) ** 2)


def test_the_body_is_still_checkpointed():
    """The rule re-checkpoints the quaxified body rather than inlining it."""
    f = quax.quaxify(jax.checkpoint(lambda a: a * a))
    jaxpr = jax.make_jaxpr(f)(Unitful(jnp.arange(3.0), meters))

    (eqn,) = _remat_eqns(jaxpr)
    assert eqn.params["prevent_cse"]


@pytest.mark.parametrize("prevent_cse", [True, False])
def test_params_are_kept(prevent_cse):
    policy = jax.checkpoint_policies.nothing_saveable
    f = quax.quaxify(
        jax.checkpoint(lambda a: a * a, prevent_cse=prevent_cse, policy=policy)
    )
    jaxpr = jax.make_jaxpr(f)(Unitful(jnp.arange(3.0), meters))

    (eqn,) = _remat_eqns(jaxpr)
    assert eqn.params["prevent_cse"] == prevent_cse
    assert eqn.params["policy"] is policy


def test_checkpoint_under_jit_and_grad():
    lora = LoraArray(jnp.ones((3, 3)), rank=1, key=jax.random.key(0))
    body = lambda w, v: jnp.sum(w @ v)  # noqa: E731

    expected = jax.grad(quax.quaxify(body), argnums=1)(lora, jnp.ones(3))
    f = quax.quaxify(jax.checkpoint(body))
    got = jax.jit(jax.grad(f, argnums=1))(lora, jnp.ones(3))

    assert jnp.allclose(got, expected)


def test_grad_inside_quaxify_of_checkpoint():
    f = quax.quaxify(jax.grad(jax.checkpoint(lambda z, v: jnp.sum(z + v)), argnums=1))
    out = f(Zero((3,), jnp.float32), jnp.ones(3))
    assert jnp.array_equal(out, jnp.ones(3))


def test_a_per_argument_prevent_cse_is_kept_per_array():
    """`(False, True)` stays per argument, repeated for each array of a Value."""
    lora = LoraArray(jnp.ones((3, 3)), rank=1, key=jax.random.key(0))
    n_lora = len(jax.tree.leaves(lora))
    f = quax.quaxify(jax.checkpoint(lambda w, v: w @ v, prevent_cse=(False, True)))

    (eqn,) = _remat_eqns(jax.make_jaxpr(f)(lora, jnp.ones(3)))

    flags = eqn.params["prevent_cse"]
    assert flags[-1] is True  # `v`
    assert set(flags[-1 - n_lora : -1]) == {False}  # every array of `w`


def test_differentiated_is_passed_through():
    """`grad` inside `quaxify` re-binds the backward remat as differentiated."""
    lora = LoraArray(jnp.ones((3, 3)), rank=1, key=jax.random.key(0))
    body = jax.checkpoint(lambda v, w: jnp.sum(jnp.sin(w @ v) * v))
    f = quax.quaxify(jax.grad(body))
    jaxpr = jax.make_jaxpr(f)(jnp.ones(3), lora)

    flags = {e.params["differentiated"] for e in _remat_eqns(jaxpr)}
    assert True in flags


def test_the_cache_key_includes_a_hi_types_lo_types():
    """A hi type may not compare its lo types; the traced body depends on them."""
    hijax = pytest.importorskip("quax.examples.hijax")
    from quax._primitives import _remat_key_type

    q = hijax.wrap(jnp.ones(3), ())
    ty = jax.typeof(q)

    assert _remat_key_type(q) == (ty, tuple(ty.lo_ty()))


def test_checkpoint_of_plain_arrays_is_bound_as_is():
    """The rule's own all-plain branch, which `quaxify`'s fast path usually skips."""
    from quax._primitives import remat_quax

    (eqn,) = _remat_eqns(
        jax.make_jaxpr(jax.checkpoint(lambda a, b: a * b))(jnp.ones(3), jnp.ones(3))
    )
    jaxpr = jax.make_jaxpr(lambda a, b: remat_quax(a, b, **eqn.params))(
        jnp.ones(3), jnp.ones(3)
    )

    (new,) = _remat_eqns(jaxpr)
    assert new.params["jaxpr"] is eqn.params["jaxpr"]  # bound as is, not retraced


def test_a_rule_registered_later_is_used_by_a_checkpointed_body():
    """The quaxified body is cached; registering a rule must empty that cache."""
    import equinox as eqx
    import jax.extend.core as jexc

    class Tagged(quax.ArrayValue):
        array: jax.Array
        tag: int = eqx.field(static=True)

        def aval(self):
            return jax.core.ShapedArray(self.array.shape, self.array.dtype)

        def materialise(self):
            return self.array

    prim = jexc.Primitive("test_remat_later")
    prim.def_abstract_eval(lambda x: x)
    prim.def_impl(lambda x: x)
    f = quax.quaxify(jax.checkpoint(lambda a: prim.bind(a)))
    x = Tagged(jnp.ones(3), 1)

    first = f(x)
    quax.register(prim)(lambda a: Tagged(a.array, 2))
    second = f(x)

    assert not isinstance(first, Tagged)
    assert isinstance(second, Tagged)
    assert second.tag == 2


def test_a_scan_body_reused_with_a_value_of_another_rank():
    """The quaxified body is cached; a LoraArray's rank changes its arrays' shapes."""

    def body(w, x):
        return w, w @ x

    def run(w):
        return jax.lax.scan(body, w, jnp.ones((2, 4)))[1]

    for rank in (1, 2):
        w = LoraArray(jnp.ones((4, 4)), rank=rank, key=jax.random.key(0))
        out = quax.quaxify(run)(w)
        assert out.shape == (2, 4)


def test_a_while_loop_body_reused_with_a_value_of_another_rank():
    def run(w):
        return jax.lax.while_loop(
            lambda c: c[1] < 2, lambda c: (c[0], c[1] + 1), (w, 0)
        )

    for rank in (1, 2):
        w = LoraArray(jnp.ones((4, 4)), rank=rank, key=jax.random.key(0))
        out, n = quax.quaxify(run)(w)
        assert n == 2


def test_the_rule_takes_a_hijax_argument_beside_a_value():
    """A concrete hijax value is neither an `ArrayLike` nor a `quax.Value`."""
    hijax = pytest.importorskip(
        "quax.examples.hijax", reason="jax.experimental.hijax is unavailable"
    )
    from jax._src.ad_checkpoint import remat_p

    from quax._dispatch import _rules

    args = (Unitful(jnp.ones(3), meters), hijax.wrap(jnp.arange(3.0), meters))

    _rules[remat_p].resolve_method(args)  # does not raise
