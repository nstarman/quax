"""`quax.examples.hijax`: a Quax value whose leaf carries a hijax type.

The point of the example is what a pure-Quax type cannot do -- put the units in
the JAX type, so they appear in jaxprs and so a cotangent can carry *inverse*
units -- so that is what these tests pin down. They also serve as the canary for
`jax.experimental.hijax`, which is experimental and renames things: when JAX
moves, these fail before anything ships.
"""

from typing import Final

import jax
import jax.numpy as jnp
import pytest
from packaging.version import Version

import quax
from quax._compat import JAX_VERSION
from quax._primitives import _scan_quax_cache


hijax = pytest.importorskip(
    "quax.examples.hijax",
    reason="jax.experimental.hijax is unavailable",
    exc_type=ImportError,
)

from quax.examples.hijax import MAPPED, Unitful, UnitfulArray  # noqa: E402
from quax.examples.unitful import kilograms, meters, seconds  # noqa: E402


PER_METER = ((meters, -1),)
METERS = ((meters, 1),)
JOULES = ((kilograms, 1), (meters, 2), (seconds, -2))


def kinetic_energy(mass, velocity):
    """Unmodified array code: nothing here mentions units or hijax."""
    return 0.5 * mass * velocity**2


@pytest.fixture
def length():
    return Unitful(jnp.array([1.0, 2.0, 3.0]), meters)


# Consuming a hijax value under `jit` reports a leaked tracer that is not one.
# A JAX regression, reproducible with one `HiPrim` and no Quax at all: 0.10.1
# and earlier are fine, 0.10.2 and 0.11.0 report it, and 0.11.1 onwards are fine
# again. Bracketed by running the same repro against each release.
_FALSE_LEAK_REPORT: Final = Version("0.10.2") <= JAX_VERSION < Version("0.11.1")


@pytest.fixture
def no_tracer_leak_check():
    """Turn off `JAX_CHECK_TRACER_LEAKS`, but only where JAX gets it wrong.

    The suite otherwise runs with the check on (see `[tool.pytest_env]`), and on
    a JAX without the regression this fixture does nothing -- so if the false
    report ever comes back on a fixed version, these tests say so rather than
    staying quiet.
    """
    if not _FALSE_LEAK_REPORT:
        yield
        return
    key = "jax_check_tracer_leaks"
    previous = jax.config.values[key]
    jax.config.update(key, False)
    yield
    jax.config.update(key, previous)


def _sum_of_squares(value):
    """A dimensionless scalar built from a `Unitful`, for differentiating."""
    return quax.quaxify(lambda a: jnp.sum(a * a))(value).array


def test_units_propagate_through_unmodified_code():
    mass = Unitful(jnp.asarray(2.0), kilograms)
    velocity = Unitful(jnp.asarray(3.0), {meters: 1, seconds: -1})

    out = quax.quaxify(kinetic_energy)(mass, velocity)

    assert isinstance(out, Unitful)
    assert out.units == JOULES
    assert jnp.array_equal(out.array, jnp.asarray(9.0))


def test_units_appear_in_the_jaxpr():
    """The headline difference from a pytree type: the units are in the type."""
    mass = Unitful(jnp.asarray(2.0), kilograms)
    velocity = Unitful(jnp.asarray(3.0), {meters: 1, seconds: -1})

    jaxpr = jax.jit(quax.quaxify(kinetic_energy)).trace(mass, velocity).jaxpr

    assert "u[]{kg m^2 s^-2}" in str(jaxpr)


def test_jit_agrees_with_eager(no_tracer_leak_check):
    mass = Unitful(jnp.asarray(2.0), kilograms)
    velocity = Unitful(jnp.asarray(3.0), {meters: 1, seconds: -1})

    out = jax.jit(quax.quaxify(kinetic_energy))(mass, velocity)

    assert out.units == JOULES
    assert jnp.array_equal(out.array, jnp.asarray(9.0))


def test_cotangent_units_are_inverted(length):
    """d(dimensionless)/d(length) is measured per metre, and says so.

    This is the one thing `quax.examples.unitful` cannot do: there a cotangent
    reuses the primal's pytree structure, static metadata included, so it comes
    back in metres. Here the units live in the leaf's *type*, which hijax lets
    `to_ct_aval` change.
    """
    grad = jax.grad(_sum_of_squares)(length)

    assert isinstance(grad, Unitful)
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, jnp.array([2.0, 4.0, 6.0]))


def test_jit_of_grad_keeps_the_inverted_units(no_tracer_leak_check, length):
    grad = jax.jit(jax.grad(_sum_of_squares))(length)

    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, jnp.array([2.0, 4.0, 6.0]))


def test_tangent_units_match_the_primal(length):
    """A perturbation of a length is a length, unlike a cotangent."""
    tangent_in = Unitful(jnp.ones(3), meters)

    primal, tangent = jax.jvp(quax.quaxify(lambda a: a * a), (length,), (tangent_in,))

    assert primal.units == ((meters, 2),)
    assert tangent.units == ((meters, 2),)
    assert jnp.allclose(tangent.array, jnp.array([2.0, 4.0, 6.0]))


def test_vmap_over_a_unitful_needs_a_mapping_spec():
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    out = jax.vmap(
        quax.quaxify(lambda a: a * a), in_axes=MAPPED, out_axes=MAPPED, axis_size=3
    )(xs)

    assert out.units == ((meters, 2),)
    assert jnp.allclose(out.array, jnp.arange(6.0).reshape(3, 2) ** 2)


def test_vmap_inside_quaxify_needs_no_spec():
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    out = quax.quaxify(jax.vmap(lambda a: a * a))(xs)

    assert out.units == ((meters, 2),)
    assert jnp.allclose(out.array, jnp.arange(6.0).reshape(3, 2) ** 2)


def test_vmap_of_grad():
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    grad = jax.vmap(
        jax.grad(_sum_of_squares), in_axes=MAPPED, out_axes=MAPPED, axis_size=3
    )(xs)

    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 2 * jnp.arange(6.0).reshape(3, 2))


def test_scan_carries_a_unitful(no_tracer_leak_check, length):
    """`scan` asks the type for its leading axis rather than taking a spec."""

    def body(carry, _):
        return quax.quaxify(lambda a, b: a + b)(carry, length), None

    carry, _ = jax.lax.scan(body, length, None, length=3)

    assert carry.units == METERS
    assert jnp.allclose(carry.array, jnp.array([4.0, 8.0, 12.0]))


def test_scan_over_a_unitful_inside_quaxify(no_tracer_leak_check):
    """Scanning *over* a hijax value: each step must still see the hijax type.

    Inside `quaxify`, `scan` re-traces its body per step slice. Slicing a hijax
    input as a plain `ShapeDtypeStruct` would drop the units, and the body's
    hijax primitives would then have no rule to run.
    """
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)
    zero = Unitful(jnp.zeros(2), meters)

    def cumsum(init, xs):
        def body(c, x):
            c = c + x
            return c, c

        return jax.lax.scan(body, init, xs)[1]

    out = quax.quaxify(cumsum)(zero, xs)

    assert out.units == METERS
    assert jnp.allclose(out.array, jnp.cumsum(jnp.arange(6.0).reshape(3, 2), axis=0))


def test_scan_xs_key_holds_the_units(no_tracer_leak_check):
    """The hijax type of one step of `xs` is part of the scan cache key.

    A `Unitful` reports one `aval()` for every unit, so a jitted scan shares its
    outer jaxpr across units. With a plain carry, only the per-step type of `xs`
    tells the calls apart.
    """

    @jax.jit
    def f(c, xs):
        return jax.lax.scan(lambda c, x: (c + 1.0, x * 2.0), c, xs)[1]

    before = set(_scan_quax_cache)

    def run(units):
        xs = Unitful(jnp.arange(6.0).reshape(3, 2), units)
        out = quax.quaxify(f)(jnp.zeros(()), xs)
        assert out.units == ((units, 1),)

    run(meters)
    run(seconds)
    keys = set(_scan_quax_cache) - before
    assert len(keys) == 2  # one per unit
    run(meters)
    # The second meters call reuses its entry.
    assert set(_scan_quax_cache) - before <= keys


def test_scan_under_jit_and_grad(no_tracer_leak_check, length):
    """`jit` and `grad` read `mat`/`vma` off the carry's type on JAX < 0.11.1."""

    def f(v):
        def body(carry, _):
            return quax.quaxify(lambda a: a + a)(carry), None

        return jax.lax.scan(body, v, None, length=3)[0]

    out = jax.jit(f)(length)
    assert out.units == METERS
    assert jnp.allclose(out.array, 8 * length.array)

    grad = jax.grad(lambda v: f(v).array.sum())(length)
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 8.0)


@pytest.mark.parametrize(
    "fn",
    [
        lambda a: a * 2.0,
        lambda a: 2.0 * a,
        lambda a: 0.5 * a**2,
        lambda a: a + a,
    ],
    ids=["mul-scalar", "scalar-mul", "kinetic", "add-self"],
)
def test_vmap_of_array_valued_examples_combined_with_scalars(fn):
    """A batched per-example scalar or unbatched scalar meets a per-example array."""
    x = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    out = jax.vmap(quax.quaxify(fn), in_axes=MAPPED, out_axes=MAPPED, axis_size=3)(x)

    expected = jax.vmap(fn)(x.array)
    assert out.array.shape == (3, 2)
    assert jnp.allclose(out.array, expected)


def test_vmap_of_a_batched_scalar_times_an_unbatched_vector():
    scalars = Unitful(jnp.array([1.0, 2.0, 3.0]), meters)
    vec = jnp.array([10.0, 20.0])

    out = jax.vmap(
        quax.quaxify(lambda s, v: s * v),
        in_axes=(MAPPED, None),
        out_axes=MAPPED,
        axis_size=3,
    )(scalars, vec)

    assert jnp.allclose(out.array, scalars.array[:, None] * vec)


def test_the_gradient_of_a_zeroth_power_is_zero_at_zero():
    """`x**0` is constant: its derivative is 0, not `0 * inf`."""
    zero = Unitful(jnp.zeros(3), meters)

    grad = jax.grad(lambda v: quax.quaxify(lambda a: jnp.sum(a**0))(v).array)(zero)

    assert jnp.array_equal(grad.array, jnp.zeros(3))


def test_adding_mismatched_units_is_a_trace_time_error(length):
    seconds_value = Unitful(jnp.array([1.0, 2.0, 3.0]), seconds)

    with pytest.raises(TypeError, match="units differ"):
        quax.quaxify(lambda a, b: a + b)(length, seconds_value)


def test_an_unregistered_primitive_refuses_to_materialise(length):
    """No rule for `sin`, and `materialise` refuses, so units cannot leak away."""
    with pytest.raises(ValueError, match="Refusing to materialise"):
        quax.quaxify(jnp.sin)(length)


def test_the_refusal_names_the_primitive(length):
    with pytest.raises(ValueError, match="Refusing to materialise .* in `sin`"):
        quax.quaxify(jnp.sin)(length)


def test_the_unitful_array_is_the_single_pytree_leaf(length):
    """A `Unitful` is a pytree; the hijax value inside it is not."""
    leaves = jax.tree.leaves(length)

    assert len(leaves) == 1
    assert isinstance(leaves[0], UnitfulArray)
    assert jax.tree.leaves(leaves[0]) == [leaves[0]]


def test_units_are_dropped_only_on_request(length):
    assert length.units == METERS
    assert jnp.array_equal(length.array, jnp.array([1.0, 2.0, 3.0]))
    assert jax.typeof(length.leaf).units == METERS


def test_dimensionless_units_are_canonical():
    """`m / m` is dimensionless, not `m^0`, so the types compare equal."""
    per_meter = Unitful(jnp.asarray(2.0), {meters: -1})
    length = Unitful(jnp.asarray(3.0), meters)

    out = quax.quaxify(lambda a, b: a * b)(per_meter, length)

    assert out.units == ()


def _energy(a, b):
    x, y = Unitful(a, meters), Unitful(b, meters)
    return quax.quaxify(lambda u, v: jnp.sum(u * v + u**2))(x, y).array


def test_linearize_matches_jvp():
    a, b = jnp.arange(3.0), jnp.arange(3.0) + 1
    out, f_lin = jax.linearize(_energy, a, b)
    out_jvp, tangent = jax.jvp(_energy, (a, b), (a, b))
    assert jnp.allclose(out, out_jvp)
    assert jnp.allclose(f_lin(a, b), tangent)


def test_grad_through_checkpoint_matches_grad(no_tracer_leak_check):
    """`checkpoint` linearizes and then transposes, so it needs both rules."""
    a, b = jnp.arange(3.0), jnp.arange(3.0) + 1
    expected = jax.grad(_energy, (0, 1))(a, b)
    got = jax.grad(jax.checkpoint(_energy), (0, 1))(a, b)
    for e, g in zip(expected, got, strict=True):
        assert jnp.allclose(e, g)
