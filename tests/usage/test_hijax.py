"""`quax.examples.hijax`: a Quax value whose leaf carries a hijax type.

The point of the example is what a pure-Quax type cannot do -- put the units in
the JAX type, so they appear in jaxprs and so a cotangent can carry *inverse*
units -- so that is what these tests pin down. They also serve as the canary for
`jax.experimental.hijax`, which is experimental and renames things: when JAX
moves, these fail before anything ships.
"""

from types import SimpleNamespace
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import io_callback
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from packaging.version import Version

import quax
from quax._compat import JAX_VERSION
from quax._primitives import _scan_quax_cache
from quax.examples.lora import LoraArray


hijax = pytest.importorskip(
    "quax.examples.hijax",
    reason="jax.experimental.hijax is unavailable",
    exc_type=ImportError,
)

from quax.examples.hijax import (  # noqa: E402
    MAPPED,
    Unitful,
    UnitfulArray,
    UnitfulArrayPspec,
    UnitfulArrayTy,
    unwrap,
)
from quax.examples.unitful import kilograms, meters, seconds  # noqa: E402
from quax.experimental.hijax import add_any_hivalue_hivalue  # noqa: E402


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


# ---------------------------------------------------------------------------
# Lifted limitations
# ---------------------------------------------------------------------------


def test_grad_inside_quaxify_runs(length):
    """`add_any` on two cotangents goes through the type's `vspace_add`.

    The cotangent has the primal's units: inside `quaxify`, `grad` seeds the
    output with a plain `1.0` because it sees a plain array type.
    """
    out = quax.quaxify(jax.grad(lambda a: jnp.sum(a * a)))(length)

    assert out.units == METERS
    assert jnp.array_equal(out.array, 2 * length.array)


def test_vjp_inside_quaxify_with_a_typed_cotangent(length):
    """Seeding `vjp` with the output's cotangent type gives the inverse units."""
    seed = Unitful(jnp.asarray(1.0), {meters: -2})

    out = quax.quaxify(lambda a, c: jax.vjp(lambda v: jnp.sum(v * v), a)[1](c)[0])(
        length, seed
    )

    assert out.units == PER_METER


def test_checkpoint_inside_quaxify_keeps_the_type(no_tracer_leak_check, length):
    f = quax.quaxify(jax.checkpoint(lambda a: a * a))
    for g in (f, jax.jit(f)):
        assert jax.typeof(g(length).leaf).units == ((meters, 2),)


def test_grad_of_checkpoint_inside_quaxify(no_tracer_leak_check, length):
    body = quax.quaxify(jax.checkpoint(lambda a: jnp.sum(a * a)))

    grad = jax.grad(lambda v: body(v).array)(length)

    assert grad.units == PER_METER
    assert jnp.array_equal(grad.array, 2 * length.array)


def test_vmap_of_checkpoint_inside_quaxify(no_tracer_leak_check, length):
    """The workaround for JAX's `remat` batching rule: put `vmap` inside."""
    out = quax.quaxify(jax.vmap(jax.checkpoint(lambda a: a * a)))(length)
    assert out.units == ((meters, 2),)


@pytest.mark.skipif(
    JAX_VERSION < Version("0.12.2"),
    reason="before 0.12.2, JAX cannot vmap a checkpoint on hijax (jax#43350)",
)
@pytest.mark.parametrize("jit", [False, True])
def test_vmap_of_checkpoint(no_tracer_leak_check, jit):
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)
    f = jax.vmap(
        jax.checkpoint(quax.quaxify(lambda a: a * a)),
        in_axes=MAPPED,
        out_axes=MAPPED,
        axis_size=3,
    )

    out = (jax.jit(f) if jit else f)(xs)
    grad = jax.grad(lambda v: quax.quaxify(jnp.sum)(f(v)).array)(xs)

    assert out.units == ((meters, 2),)
    assert jnp.array_equal(out.array, xs.array**2)
    assert grad.units == PER_METER
    assert jnp.array_equal(grad.array, 2 * xs.array)


@pytest.mark.parametrize("jit", [False, True])
def test_tree_map_arithmetic_on_the_leaf(no_tracer_leak_check, length, jit):
    def scale(tree):
        return jax.tree.map(lambda z: 0.5 * z - z * 2 + (-z), tree)

    out = (jax.jit(scale) if jit else scale)(length)

    assert isinstance(out, Unitful)
    assert out.units == METERS
    assert jnp.allclose(out.array, -2.5 * length.array)


def test_tree_map_arithmetic_still_checks_units(length):
    """An SGD step on a length with a per-length gradient is a unit error."""
    grad = jax.grad(_sum_of_squares)(length)
    with pytest.raises(TypeError, match="units differ"):
        jax.tree.map(lambda p, g: p - 0.1 * g, length, grad)


def test_shard_map_under_jit(no_tracer_leak_check):
    mesh = jax.make_mesh((len(jax.devices()),), ("i",))
    spec = UnitfulArrayPspec(P("i"))
    n = 2 * len(jax.devices())
    x = Unitful(
        jax.device_put(jnp.arange(float(n)), NamedSharding(mesh, P("i"))), meters
    )
    square = jax.jit(
        jax.shard_map(
            quax.quaxify(lambda a: a * a), mesh=mesh, in_specs=spec, out_specs=spec
        )
    )

    out = square(x)
    assert out.units == ((meters, 2),)
    assert out.leaf.array.sharding.spec == P("i")

    with jax.set_mesh(mesh):
        grad = jax.grad(lambda v: quax.quaxify(jnp.sum)(square(v)).array)(x)
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 2 * x.array)


@pytest.mark.parametrize(
    ("dtype", "op"),
    [
        (jnp.float16, lambda q: 0.1 * q),
        (jnp.float16, lambda q: q * 2.0 - q),
        (jnp.int8, lambda q: -q),
    ],
)
def test_a_python_scalar_keeps_the_array_dtype(no_tracer_leak_check, dtype, op):
    """A weakly typed scalar adopts the array's dtype, in the type as in the value."""
    q = hijax.wrap(jnp.ones(3, dtype), meters)

    out = jax.jit(op)(q)

    assert jax.typeof(out).dtype == dtype
    assert hijax.unwrap(out).dtype == dtype


def test_a_product_inside_shard_map_varies_like_either_operand(no_tracer_leak_check):
    """Operand order must not decide whether JAX checks replication."""
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",))
    x = hijax.wrap(
        jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i"))), meters
    )
    y = hijax.wrap(jax.device_put(jnp.ones(2), NamedSharding(mesh, P())), meters)
    specs = (UnitfulArrayPspec(P()), UnitfulArrayPspec(P("i")))
    for body in (
        lambda y, x: hijax.unwrap(hijax.mul(y, x)),
        lambda y, x: hijax.unwrap(hijax.mul(x, y)),
    ):
        f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=specs, out_specs=P()))
        with pytest.raises(ValueError, match="replication"):
            f(y, x)


def test_grad_of_a_replicated_operand_sums_over_the_shards(no_tracer_leak_check):
    """A replicated operand's cotangent is summed over the devices it meets."""
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",))
    xs = jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i")))
    s = jax.device_put(jnp.full(2, 3.0), NamedSharding(mesh, P()))
    specs = (UnitfulArrayPspec(P()), UnitfulArrayPspec(P("i")))

    def smap(body):
        return jax.jit(jax.shard_map(body, mesh=mesh, in_specs=specs, out_specs=P("i")))

    times = smap(lambda s, x: hijax.unwrap(hijax.mul(s, x)))
    plus = smap(lambda s, x: hijax.unwrap(hijax.add(x, s)))
    with jax.set_mesh(mesh):
        ds_times = jax.grad(
            lambda s: jnp.sum(times(hijax.wrap(s, ()), hijax.wrap(xs, meters)))
        )(s)
        ds_plus = jax.grad(
            lambda s: jnp.sum(plus(hijax.wrap(s, meters), hijax.wrap(xs, meters)))
        )(s)

    assert jnp.allclose(ds_times, jnp.arange(2.0 * n).reshape(n, 2).sum(0))
    assert jnp.allclose(ds_plus, jnp.full(2, float(n)))


def test_grad_inside_quaxify_adds_a_typed_and_a_plain_cotangent(
    no_tracer_leak_check,
):
    """`a` gets one cotangent of its own type (from `a*a`) and one plain one."""
    x = Unitful(jnp.arange(3.0), ())
    c = jnp.ones(3)

    g = quax.quaxify(jax.grad(lambda a: jnp.sum(a * a) + jnp.sum(a * c)))(x)

    assert isinstance(g, Unitful)
    assert jnp.allclose(g.array, 2 * jnp.arange(3.0) + 1)


def test_numpy_defers_to_a_unitful_array():
    out = np.ones(3, np.float32) * hijax.wrap(jnp.ones(3), meters)

    assert isinstance(out, UnitfulArray)
    assert jax.typeof(out).units == ((meters, 1),)


@pytest.mark.parametrize("op", [lambda q: q - 0.5, lambda q: 0.5 - q])
def test_subtracting_a_python_scalar_keeps_the_array_dtype(no_tracer_leak_check, op):
    q = hijax.wrap(jnp.ones(3, jnp.float16), ())

    out = jax.jit(op)(q)
    # The lowered value must have the dtype the type promises, or XLA refuses
    # an op that mixes it with another dtype.
    mixed = jax.jit(lambda q: hijax.unwrap(op(q)) * jnp.ones(3, jnp.float32))(q)

    assert jax.typeof(out).dtype == jnp.float16
    assert hijax.unwrap(out).dtype == jnp.float16
    assert mixed.dtype == jnp.float32


def _mesh_and_values():
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",))
    x = hijax.wrap(
        jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i"))), meters
    )
    y = hijax.wrap(jax.device_put(jnp.arange(2.0), NamedSharding(mesh, P())), meters)
    return mesh, x, y


def test_a_jit_trace_is_not_reused_across_varying_axes(no_tracer_leak_check):
    """A replicated and a varying value of one shape are different types."""
    mesh, x, y = _mesh_and_values()
    square = jax.jit(lambda q: hijax.mul(q, q))
    seen = []

    def body(x, y):
        a, b = square(y), square(x)  # replicated first, then varying
        seen.append((jax.typeof(a).mat.varying, jax.typeof(b).mat.varying))
        return hijax.unwrap(b), hijax.unwrap(a)

    specs = (UnitfulArrayPspec(P("i")), UnitfulArrayPspec(P()))
    jax.jit(jax.shard_map(body, mesh=mesh, in_specs=specs, out_specs=(P("i"), P())))(
        x, y
    )

    assert seen == [(frozenset(), frozenset({"i"}))]


def test_vmap_inside_shard_map_keeps_the_varying_axes(no_tracer_leak_check):
    mesh, x, _ = _mesh_and_values()
    seen = []

    def body(x):
        def row(r):
            seen.append(jax.typeof(r).mat.varying)
            return hijax.mul(r, r)

        return hijax.unwrap(
            jax.vmap(row, in_axes=MAPPED, out_axes=MAPPED, axis_size=2)(x)
        )

    jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=UnitfulArrayPspec(P("i")), out_specs=P("i")
        )
    )(x)

    assert seen == [frozenset({"i"})]


def test_a_hijax_output_is_checked_against_its_out_spec(no_tracer_leak_check):
    """JAX checks only plain `PartitionSpec`s, so the type checks its own."""
    mesh, x, _ = _mesh_and_values()
    f = jax.jit(
        jax.shard_map(
            lambda x: x,
            mesh=mesh,
            in_specs=UnitfulArrayPspec(P("i")),
            out_specs=UnitfulArrayPspec(P()),
        )
    )
    with pytest.raises(ValueError, match="require replication"):
        f(x)


def test_a_plain_partition_spec_works_as_a_spec(no_tracer_leak_check):
    mesh, x, _ = _mesh_and_values()
    f = jax.jit(
        jax.shard_map(
            lambda x: hijax.mul(x, x), mesh=mesh, in_specs=P("i"), out_specs=P("i")
        )
    )

    out = f(x)

    assert jax.typeof(out).units == ((meters, 2),)
    assert jnp.array_equal(hijax.unwrap(out), hijax.unwrap(x) ** 2)


def test_shard_map_infers_in_specs_from_a_unitful_arguments_sharding(
    no_tracer_leak_check,
):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    a = jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i")))
    x = hijax.wrap(a, meters)

    with jax.set_mesh(mesh):
        out = jax.jit(
            jax.shard_map(
                lambda q: hijax.mul(q, q),
                mesh=mesh,
                out_specs=UnitfulArrayPspec(P("i")),
            )
        )(x)

    assert jnp.array_equal(hijax.unwrap(out), a**2)


@pytest.mark.parametrize(
    ("in_spec", "out_spec", "match"),
    [
        (("i",), ("i",), "too long"),  # the output is a scalar
        (("i", None), (), "too long"),
        (("j",), (), "does not have"),
    ],
)
def test_a_bad_unitful_spec_is_refused(in_spec, out_spec, match, no_tracer_leak_check):
    """JAX checks a spec's rank and axis names for a plain `PartitionSpec` only."""
    mesh, x, _ = _mesh_and_values()
    f = jax.jit(
        jax.shard_map(
            lambda q: hijax.sum(hijax.mul(q, q), (0,)) if out_spec == ("i",) else q,
            mesh=mesh,
            in_specs=UnitfulArrayPspec(P(*in_spec)),
            out_specs=UnitfulArrayPspec(P(*out_spec)),
        )
    )

    with pytest.raises(ValueError, match=match):
        f(x)


def test_a_constant_wrapped_inside_shard_map(no_tracer_leak_check):
    """Before JAX 0.12, a scalar literal fed to a hi primitive broke lowering."""
    mesh, x, _ = _mesh_and_values()
    spec = UnitfulArrayPspec(P("i"))
    f = jax.jit(
        jax.shard_map(
            lambda z: hijax.mul(hijax.wrap(jnp.ones(()), ()), z),
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
        )
    )

    assert jnp.array_equal(hijax.unwrap(f(x)), hijax.unwrap(x))


def test_a_quaxified_value_meets_a_varying_plain_array(no_tracer_leak_check):
    """`jnp` casts the replicated `Unitful` to varying with `pvary`."""
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",))
    c = jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i")))
    a = jax.device_put(jnp.ones(2), NamedSharding(mesh, P()))
    f = jax.jit(
        jax.shard_map(
            quax.quaxify(lambda a, c: a * c),
            mesh=mesh,
            in_specs=(UnitfulArrayPspec(P()), P("i")),
            out_specs=UnitfulArrayPspec(P("i")),
        )
    )

    out = f(Unitful(a, meters), c)
    with jax.set_mesh(mesh):
        grad = jax.grad(
            lambda v: quax.quaxify(jnp.sum)(f(Unitful(v, meters), c)).array
        )(a)

    assert out.units == ((meters, 1),)
    assert jnp.allclose(out.array, c)
    assert jnp.allclose(grad, jnp.arange(2.0 * n).reshape(n, 2).sum(0))


def test_a_weakly_typed_array_inside_keeps_the_declared_dtype(no_tracer_leak_check):
    a = hijax.wrap(jnp.asarray(2.0), meters)  # a weak float32
    b = hijax.wrap(jnp.ones(3, jnp.float16), meters)

    out = jax.jit(
        lambda a, b: hijax.unwrap(hijax.mul(a, b)) * jnp.ones(3, jnp.float32)
    )(a, b)

    assert jax.typeof(hijax.mul(a, b)).dtype == jnp.float32
    assert hijax.unwrap(hijax.mul(a, b)).dtype == jnp.float32
    assert out.dtype == jnp.float32


@pytest.mark.parametrize(
    "op",
    [lambda t: t * 0.5, lambda t: 0.5 * t, lambda t: hijax.mul(t, 0.5)],
)
def test_an_integer_array_times_a_python_float_under_jit(no_tracer_leak_check, op):
    q = hijax.wrap(jnp.arange(3), meters)

    out = jax.jit(op)(q)

    assert jax.typeof(out).dtype == hijax.unwrap(out).dtype
    assert jnp.allclose(hijax.unwrap(out), 0.5 * jnp.arange(3))


def test_summing_a_small_integer_type_keeps_it(no_tracer_leak_check):
    q = hijax.wrap(jnp.ones(3, jnp.int8), meters)

    out = hijax.sum(q)

    assert jax.typeof(out).dtype == jnp.int8
    assert hijax.unwrap(out).dtype == jnp.int8
    assert jax.jit(hijax.sum)(q).array.dtype == jnp.int8


def test_a_python_scalars_gradient_keeps_its_own_dtype():
    q = hijax.wrap(jnp.ones(3, jnp.float16), ())

    g = jax.grad(lambda s: hijax.unwrap(hijax.sum(hijax.mul(s, q))))(0.5)

    assert g.dtype == jnp.float32


def test_a_cotangent_spec_swaps_reduced_and_unreduced():
    spec = UnitfulArrayPspec(P("i", reduced={"j"}))

    ct = spec.to_ct_spec()

    assert ct.spec.unreduced == frozenset({"j"})
    assert not ct.spec.reduced


def test_a_type_hashes_the_same_inside_a_mesh():
    ty = UnitfulArrayTy((4,), jnp.float32, ((meters, 1),))
    mesh = jax.make_mesh((len(jax.devices()),), ("i",))
    with jax.set_mesh(mesh):
        assert hash(ty) == hash(ty)
        inside = {ty}
    assert ty in inside


def test_a_varying_value_meets_a_varying_plain_array(no_tracer_leak_check):
    """`jnp` asks to make it vary over axes it already varies over."""
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",))
    a = jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i")))
    f = jax.jit(
        jax.shard_map(
            quax.quaxify(lambda a, c: a * c),
            mesh=mesh,
            in_specs=(UnitfulArrayPspec(P("i")), P("i")),
            out_specs=UnitfulArrayPspec(P("i")),
        )
    )

    out = f(Unitful(a, meters), a)

    assert jnp.allclose(out.array, a * a)


def test_a_zero_has_the_type_it_was_made_from(no_tracer_leak_check):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        q = hijax.wrap(
            jax.device_put(jnp.ones(2 * n), NamedSharding(mesh, P("i"))), meters
        )
        ty = jax.typeof(q)
        assert jax.typeof(ty.vspace_zero()) == ty


def test_jit_grad_of_an_unused_hijax_argument(no_tracer_leak_check):
    q = hijax.wrap(jnp.ones(4), meters)

    g = jax.jit(
        jax.grad(lambda q, r: hijax.unwrap(hijax.sum(hijax.mul(q, q))), argnums=1)
    )(q, q)

    assert jnp.array_equal(hijax.unwrap(g), jnp.zeros(4))


def test_grad_inside_quaxify_through_a_scan_with_units(no_tracer_leak_check):
    """Scan's cotangent accumulator starts as plain zeros; it takes the units."""
    x = Unitful(jnp.arange(3.0), meters)

    def f(x):
        carry, _ = jax.lax.scan(lambda c, _: (c + x, None), x, None, length=2)
        return jnp.sum(carry * x)

    g = quax.quaxify(jax.grad(f))(x)

    assert jnp.allclose(g.array, 6 * jnp.arange(3.0))


def test_an_eager_scan_over_a_sharded_value_outside_a_mesh(no_tracer_leak_check):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",))
    xs = jax.device_put(jnp.ones((3, 2 * n)), NamedSharding(mesh, P(None, "i")))

    out = quax.quaxify(
        lambda xs: jax.lax.scan(lambda c, x: (c, x * x), 0.0, xs, length=3)[1]
    )(Unitful(xs, meters))

    assert out.array.shape == (3, 2 * n)


def test_a_plain_operand_first_keeps_the_unitful_ones_sharding(no_tracer_leak_check):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        a = jax.device_put(jnp.arange(2.0 * n), NamedSharding(mesh, P("i")))
        b = jnp.ones(2 * n)
        g = jax.jit(
            jax.grad(
                lambda a: hijax.unwrap(hijax.sum(hijax.mul(b, hijax.wrap(a, meters))))
            )
        )(a)
    assert jnp.allclose(g, b)


def test_types_differing_only_in_sharding_print_differently():
    n = len(jax.devices())
    if n == 1:
        pytest.skip("needs more than one device")
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        a = jax.device_put(jnp.ones(2 * n), NamedSharding(mesh, P("i")))
        sharded = jax.typeof(hijax.wrap(a, meters))
        plain = jax.typeof(hijax.wrap(jnp.ones(2 * n), meters))
    assert str(sharded) != str(plain)


def test_a_types_hash_does_not_depend_on_how_the_dtype_was_spelled():
    a = UnitfulArrayTy((4,), jnp.float32, ((meters, 1),))
    b = jax.typeof(hijax.wrap(jnp.zeros(4), meters))
    assert a == b
    assert b in {a}


@pytest.mark.skipif(
    JAX_VERSION < Version("0.12.1"),
    reason="before 0.12.1, jax.checkpoint itself drops a type its body makes",
)
def test_checkpoint_keeps_a_hijax_value_the_body_makes(no_tracer_leak_check):
    w = LoraArray(jnp.ones((3, 3)), rank=1, key=jax.random.key(0))
    x = jnp.ones(3)

    def f(w, x):
        return hijax.wrap(x @ w, meters)

    out = quax.quaxify(jax.checkpoint(f))(w, x)

    assert isinstance(out, UnitfulArray)
    assert jax.typeof(out).units == ((meters, 1),)


def test_negating_an_unsigned_array_wraps_around_like_jnp():
    q = hijax.wrap(jnp.ones(3, jnp.uint8), meters)

    assert jnp.array_equal(hijax.unwrap(-q), -jnp.ones(3, jnp.uint8))


def test_nested_shard_map_allows_the_outer_manual_axis(no_tracer_leak_check):
    n = len(jax.devices())
    if n < 4:
        pytest.skip("needs four devices")
    mesh = jax.make_mesh((2, n // 2), ("i", "j"))

    x = hijax.wrap(
        jax.device_put(jnp.arange(4.0 * n).reshape(4, n), NamedSharding(mesh, P("i"))),
        meters,
    )

    def body(x):  # manual over "i" here; the inner one adds "j"
        inner = jax.shard_map(
            lambda x: x,
            in_specs=UnitfulArrayPspec(P()),
            out_specs=UnitfulArrayPspec(P()),  # names no axis; varies over "i"
            axis_names={"j"},
        )
        return inner(x)

    outer = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=UnitfulArrayPspec(P("i")),
            out_specs=UnitfulArrayPspec(P("i")),
            axis_names={"i"},
        )
    )

    assert jnp.array_equal(hijax.unwrap(outer(x)), hijax.unwrap(x))


def test_adding_cotangents_of_a_type_without_vspace_add_falls_back():
    """As for any primitive with no rule: `HiValue.default` refuses, naming it."""
    x = Unitful(jnp.arange(3.0), ())
    original = UnitfulArrayTy.vspace_add
    try:
        del UnitfulArrayTy.vspace_add  # as a type with plain tangents would be
        with pytest.raises(ValueError, match="add_any"):
            add_any_hivalue_hivalue(x, x)
    finally:
        UnitfulArrayTy.vspace_add = original


def test_an_unreduced_output_under_a_replicated_out_spec_is_refused():
    # A stand-in for an array type unreduced over "i", as JAX builds inside a
    # `shard_map` with explicit axes.
    lo = SimpleNamespace(
        mat=SimpleNamespace(vur=frozenset({"i"}), varying=frozenset()),
        sharding=SimpleNamespace(spec=P()),
        str_short=lambda *a, **k: "float32[2]{U:i}",
    )

    ty = UnitfulArrayTy((2,), jnp.float32, ((meters, 1),))
    object.__setattr__(ty, "lo", lo)

    with pytest.raises(ValueError, match="require replication"):
        ty.unshard(None, True, UnitfulArrayPspec(P()))


@pytest.mark.parametrize("y", [0, 2, 3])
def test_grad_of_a_power_across_shard_map(no_tracer_leak_check, y):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("x",))
    a = jax.device_put(jnp.arange(1.0, 2.0 * n + 1), NamedSharding(mesh, P("x")))
    # Summed outside, not with `psum`: JAX's leak checker reports a false leak
    # for `psum` in a `shard_map` under `grad`, plain arrays included.
    power = jax.shard_map(
        lambda t: hijax.unwrap(hijax.int_pow(t, y)),
        mesh=mesh,
        in_specs=UnitfulArrayPspec(P("x")),
        out_specs=P("x"),
    )
    with jax.set_mesh(mesh):
        g = jax.jit(jax.grad(lambda a: jnp.sum(power(hijax.wrap(a, meters)))))(a)

    assert jnp.allclose(
        hijax.unwrap(g) if isinstance(g, UnitfulArray) else g,
        y * a ** (y - 1) if y else jnp.zeros_like(a),
    )


def test_the_derivative_of_a_zeroth_power_is_zero_even_for_an_inf_tangent():
    _, t = jax.jvp(
        lambda a: hijax.unwrap(hijax.int_pow(hijax.wrap(a, meters), 0)),
        (jnp.array([1.0, 2.0]),),
        (jnp.array([jnp.inf, 1.0]),),
    )
    assert jnp.array_equal(t, jnp.zeros(2))


def test_sum_over_a_negative_axis():
    q = hijax.wrap(jnp.ones((2, 3)), meters)

    out = hijax.sum(q, (-1,))

    assert jax.typeof(out).shape == (2,)
    assert jnp.array_equal(hijax.unwrap(out), jnp.full(2, 3.0))


@pytest.mark.parametrize("axis", [2, -3])
def test_sum_over_an_out_of_range_axis_raises(axis):
    q = hijax.wrap(jnp.ones((2, 3)), meters)

    with pytest.raises(ValueError, match="out of bounds"):
        hijax.sum(q, (axis,))


def test_summing_a_bool_array_counts_it():
    mask = jnp.array([True, True, False])
    q = hijax.wrap(mask, meters)

    out = hijax.sum(q)

    assert hijax.unwrap(out) == jnp.sum(mask) == 2
    assert hijax.unwrap(out).dtype == jax.typeof(out).dtype == jnp.sum(mask).dtype


def test_an_operand_with_jax_array_gets_its_own_reflected_method():
    class Wrapper:
        def __jax_array__(self):
            return jnp.ones(3)

        def __rmul__(self, q):
            return "wrapper"

    q = hijax.wrap(jnp.ones(3), meters)

    assert q * Wrapper() == "wrapper"


def test_a_quaxified_value_is_not_taken_for_a_plain_array():
    """`UnitfulArray * Unitful` must not wrap the `Unitful` in a `UnitfulArray`."""
    q = hijax.wrap(jnp.arange(3.0), meters)

    with pytest.raises(TypeError, match="unsupported operand"):
        quax.quaxify(lambda a, b: a * b)(q, Unitful(jnp.arange(3.0), meters))


def test_grad_in_a_mesh_of_a_value_made_outside_it(no_tracer_leak_check):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    q = hijax.wrap(jnp.arange(2.0 * n), meters)

    with jax.set_mesh(mesh):
        g = jax.grad(lambda z: hijax.unwrap(hijax.sum(hijax.mul(z, z))))(q)

    assert jnp.allclose(hijax.unwrap(g), 2 * jnp.arange(2.0 * n))


def test_a_value_made_outside_a_mesh_meets_a_sharded_one(no_tracer_leak_check):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    a = jnp.arange(2.0 * n)
    q = hijax.wrap(a, meters)

    with jax.set_mesh(mesh):
        qs = hijax.wrap(jax.device_put(a, NamedSharding(mesh, P("i"))), meters)
        total = jax.jit(hijax.add)(q, qs)
        product = jax.jit(hijax.mul)(q, qs)

    assert jnp.allclose(hijax.unwrap(total), 2 * a)
    assert jnp.allclose(hijax.unwrap(product), a * a)


@pytest.mark.parametrize("order", ["sharded_first", "sharded_second"])
def test_an_operand_with_no_mesh_meets_a_sharded_one(order, no_tracer_leak_check):
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(AxisType.Explicit,))
    x = jnp.arange(2.0 * n)
    q = hijax.wrap(jax.device_put(x, NamedSharding(mesh, P("i"))), meters)
    plain = jnp.ones(2 * n)
    args = (q, plain) if order == "sharded_first" else (plain, q)

    out = hijax.mul(*args)

    assert jnp.allclose(hijax.unwrap(out), x)
    assert jax.typeof(out).sharding.spec == P("i")


@pytest.mark.parametrize("axis_type", ["Auto", "Explicit"])
def test_a_fresh_value_matches_a_sharded_one_in_cond_and_scan(
    axis_type, no_tracer_leak_check
):
    """As for plain arrays, a value with no mesh matches one on a mesh."""
    n = len(jax.devices())
    mesh = jax.make_mesh((n,), ("i",), axis_types=(getattr(AxisType, axis_type),))
    x = jnp.arange(2.0 * n)
    q = hijax.wrap(jax.device_put(x, NamedSharding(mesh, P("i"))), meters)

    def fresh(_):
        return hijax.wrap(jnp.zeros(x.shape), meters)

    out = jax.lax.cond(True, lambda a: a, fresh, q)
    carry, _ = jax.lax.scan(lambda c, _: (fresh(c), None), q, length=2)

    assert jnp.allclose(hijax.unwrap(out), x)
    assert jnp.allclose(hijax.unwrap(carry), 0.0)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (jnp.array([1.0, 2.0]), jnp.array(1, jnp.uint8), [0.0, 1.0]),
        (0.5, jnp.array([1, 2], jnp.uint8), [-0.5, -1.5]),
        (jnp.array([0.0]), jnp.array(-128, jnp.int8), [128.0]),
    ],
)
def test_subtraction_promotes_before_it_negates(x, y, expected, no_tracer_leak_check):
    """`x - y` is not `x + (-y)`: `-y` wraps around in an integer `y`'s dtype."""

    def unitless(v):
        return hijax.wrap(v, ()) if isinstance(v, jax.Array) and v.ndim else v

    for a, b in [(unitless(x), y), (x, unitless(y))]:
        if not any(isinstance(v, UnitfulArray) for v in (a, b)):
            continue
        out = a - b
        assert jnp.array_equal(hijax.unwrap(out), jnp.array(expected))
        if isinstance(a, UnitfulArray):
            jitted = jax.jit(lambda a, b: a - b)(a, b)
            assert jnp.array_equal(hijax.unwrap(jitted), hijax.unwrap(out))


def test_subtraction_differentiates():
    def f(a, b):
        return hijax.unwrap(hijax.sum(hijax.wrap(a, meters) - hijax.wrap(b, meters)))

    ga, gb = jax.grad(f, argnums=(0, 1))(jnp.ones(3), jnp.ones(3))

    assert jnp.array_equal(ga, jnp.ones(3))
    assert jnp.array_equal(gb, -jnp.ones(3))


def test_subtracting_mismatched_units_says_subtract():
    q = hijax.wrap(jnp.ones(3), meters)

    with pytest.raises(TypeError, match="cannot subtract"):
        q - jnp.ones(3)


def test_a_traced_unitful_array_defers_to_an_operand_jax_cannot_type(
    no_tracer_leak_check,
):
    class Other:
        def __radd__(self, q):
            return "add"

        def __rsub__(self, q):
            return "sub"

        def __rmul__(self, q):
            return "mul"

    q = hijax.wrap(jnp.ones(3), meters)
    seen = []

    @jax.jit
    def f(q):
        seen.extend([q + Other(), q - Other(), q * Other()])
        return q

    f(q)

    assert seen == ["add", "sub", "mul"]


def test_a_unitful_array_built_directly_is_not_weak(no_tracer_leak_check):
    q = UnitfulArray(jnp.asarray(2.0), ((meters, 1),))

    def f(q):
        return hijax.unwrap(q) * jnp.ones(3, jnp.float16)

    assert not jax.typeof(q.array).weak_type
    assert f(q).dtype == jax.jit(f)(q).dtype == jax.typeof(q).dtype


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32, jnp.int8, jnp.uint8])
@pytest.mark.parametrize("scalar", [1j, 0.5, 2])
def test_a_python_scalar_promotes_as_jnp_does(x64, dtype, scalar, no_tracer_leak_check):
    """float32 times `1j` is complex64 in `jnp`, even with x64 enabled."""
    with jax.enable_x64(x64):
        q = hijax.wrap(jnp.ones(2, dtype), ())
        expected = (jnp.ones(2, dtype) * scalar).dtype

        for f in (lambda z: z * scalar, lambda z: scalar * z):
            for out in (f(q), jax.jit(f)(q)):
                assert jax.typeof(out).dtype == expected
                assert hijax.unwrap(out).dtype == expected


def test_an_operand_jax_cannot_type_gets_its_own_reflected_method():
    class Other:
        def __rmul__(self, q):
            return "other"

        def __radd__(self, q):
            return "other"

    q = hijax.wrap(jnp.ones(3), meters)

    assert q * Other() == "other"
    assert q + Other() == "other"


# A hijax type lives in a leaf's aval, not in the pytree, so Quax's pytree
# checks on `cond` branches and loop carries cannot see it change; and the
# primitives' `bind`s do not type-check their jaxprs as `lax.cond`, `lax.scan`
# and `lax.while_loop` do. Unchecked, the result was silently labelled with one
# branch's or the first iteration's units.


def _square(v):
    return v * v


def _double(v):
    return v + v


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("pred", [True, False])
def test_cond_rejects_branches_of_different_hijax_types(
    no_tracer_leak_check, length, jit, pred
):
    f = quax.quaxify(lambda p, a: jax.lax.cond(p, _square, _double, a))
    f = jax.jit(f) if jit else f
    with pytest.raises(TypeError, match="branches returned different hijax types"):
        f(pred, length)


def test_switch_rejects_branches_of_different_hijax_types(no_tracer_leak_check, length):
    f = quax.quaxify(lambda i, a: jax.lax.switch(i, [_double, _double, _square], a))
    with pytest.raises(TypeError, match=r"m\^2\} in branch 2"):
        f(0, length)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_cond_with_branches_of_one_hijax_type(no_tracer_leak_check, length, jit):
    f = quax.quaxify(lambda p, a: jax.lax.cond(p, _double, lambda v: v, a))
    f = jax.jit(f) if jit else f
    out = f(True, length)
    assert out.units == METERS
    assert jnp.allclose(out.array, 2 * length.array)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("n", [1, 2])
def test_scan_rejects_a_carry_that_changes_hijax_type(
    no_tracer_leak_check, length, jit, n
):
    f = quax.quaxify(
        lambda a: jax.lax.scan(lambda c, _: (_square(c), None), a, None, length=n)[0]
    )
    f = jax.jit(f) if jit else f
    with pytest.raises(TypeError, match="`lax.scan` carry changed its hijax type"):
        f(length)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_while_rejects_a_carry_that_changes_hijax_type(
    no_tracer_leak_check, length, jit
):
    def f(a):
        return jax.lax.while_loop(
            lambda c: c[0] < 2, lambda c: (c[0] + 1, _square(c[1])), (0, a)
        )[1]

    f = quax.quaxify(f)
    f = jax.jit(f) if jit else f
    with pytest.raises(
        TypeError, match="`lax.while_loop` carry changed its hijax type"
    ):
        f(length)


class _Lifting(Unitful):
    """A `Unitful` whose plain operands take the units of the others."""

    @classmethod
    def unwrap_operands(cls, args):
        units = next(a.units for a in args if isinstance(a, cls))
        return [a.leaf if isinstance(a, cls) else hijax.wrap(a, units) for a in args]


quax.register(jax.lax.add_p, unwrap=_Lifting)(lambda x, y: hijax.add(x, y))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_plain_carry_is_lifted_as_an_operand_is(no_tracer_leak_check, jit):
    """`quax.lift` of a `HiValue` is `unwrap_operands`, if that lifts plain arrays."""

    def f(a):
        return jax.lax.scan(lambda c, _: (c + a, None), jnp.ones(3), length=2)[0]

    a = _Lifting(jnp.arange(3.0), meters)
    out = quax.quaxify(jax.jit(f) if jit else f)(a)

    assert type(out) is _Lifting
    assert out.units == METERS
    assert jnp.allclose(out.array, 1 + 2 * jnp.arange(3.0))


def test_lift_of_a_hivalue_follows_unwrap_operands():
    lifted = quax.lift(jnp.ones(3), _Lifting(jnp.arange(3.0), meters))

    assert type(lifted) is _Lifting
    assert lifted.units == METERS
    assert jnp.array_equal(lifted.array, jnp.ones(3))
    # `Unitful` leaves a plain operand plain, so there is no conversion.
    assert quax.lift(jnp.ones(3), Unitful(jnp.ones(3), meters)) is NotImplemented


def test_a_rejected_carry_is_not_cached(no_tracer_leak_check, length):
    """The error must recur: a cached body would let the second call through."""
    f = quax.quaxify(
        lambda a: jax.lax.scan(lambda c, _: (_square(c), None), a, None, length=2)[0]
    )
    for _ in range(2):
        with pytest.raises(TypeError, match="carry changed its hijax type"):
            f(length)


# ---------------------------------------------------------------------------
# Primitives that return their operands unchanged
# ---------------------------------------------------------------------------
# JAX has no rule to lower `stop_gradient` or `name` (`checkpoint_name`) on a
# hijax value under `jit` (nor `optimization_barrier` or `copy` before 0.12.1),
# so Quax binds them through the hijax type's own lowering.

_IDENTITIES = {
    "stop_gradient": jax.lax.stop_gradient,
    "optimization_barrier": lambda v: jax.lax.optimization_barrier((v, 2.0))[0],
    "checkpoint_name": lambda v: checkpoint_name(v, "a"),
    "copy": lambda v: jnp.array(v, copy=True),
}


@pytest.mark.parametrize("fn", _IDENTITIES.values(), ids=_IDENTITIES)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_value_preserving_primitive_keeps_the_type(
    no_tracer_leak_check, length, fn, jit
):
    f = quax.quaxify(fn)
    out = (jax.jit(f) if jit else f)(length)

    assert isinstance(out, Unitful)
    assert out.units == METERS
    assert jnp.array_equal(out.array, length.array)


@pytest.mark.parametrize("fn", _IDENTITIES.values(), ids=_IDENTITIES)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_grad_through_a_value_preserving_primitive(
    no_tracer_leak_check, length, fn, jit
):
    """`stop_gradient` drops its factor's contribution; the others keep it."""

    def loss(v):
        return quax.quaxify(lambda a: jnp.sum(fn(a) * a))(v).array

    grad = (jax.jit(jax.grad(loss)) if jit else jax.grad(loss))(length)

    factor = 1.0 if fn is jax.lax.stop_gradient else 2.0
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, factor * length.array)


@pytest.mark.parametrize("fn", _IDENTITIES.values(), ids=_IDENTITIES)
def test_jvp_and_linearize_through_a_value_preserving_primitive(length, fn):
    def loss(v):
        return quax.quaxify(lambda a: jnp.sum(fn(a) * a))(v).array

    factor = 1.0 if fn is jax.lax.stop_gradient else 2.0
    want = factor * jnp.sum(length.array**2)
    _, jvp_out = jax.jvp(loss, (length,), (length,))
    _, lin = jax.linearize(loss, length)

    assert jnp.allclose(jvp_out, want)
    assert jnp.allclose(lin(length), want)


@pytest.mark.parametrize("fn", _IDENTITIES.values(), ids=_IDENTITIES)
def test_vmap_of_a_value_preserving_primitive(fn):
    xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    out = jax.vmap(quax.quaxify(fn), in_axes=MAPPED, out_axes=MAPPED, axis_size=3)(xs)

    assert out.units == METERS
    assert jnp.array_equal(out.array, xs.array)


def test_checkpoint_name_policy_on_a_hijax_value(no_tracer_leak_check, length):
    """A name-based policy runs and gives the right gradient on a hijax value.

    The policy does not see the name of a hijax array (JAX applies it inside
    the lowered bind), so this checks the values only, not what is saved.
    """
    policy = jax.checkpoint_policies.save_only_these_names("sq")

    def body(a):
        return checkpoint_name(a * a, "sq") * a

    def loss(v):
        f = quax.quaxify(jax.checkpoint(body, policy=policy))
        return quax.quaxify(jnp.sum)(f(v)).array

    grad = jax.jit(jax.grad(loss))(length)

    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 3 * length.array**2)


class _HiAndPlain(quax.Value):
    """A `Value` with a hijax leaf beside a plain one and an integer one."""

    hi: Unitful
    plain: jax.Array
    count: jax.Array

    def aval(self):
        return jax.core.ShapedArray(self.plain.shape, self.plain.dtype)

    def materialise(self):
        raise ValueError("refuses")


@pytest.mark.parametrize("fn", _IDENTITIES.values(), ids=_IDENTITIES)
def test_a_value_mixing_hijax_and_plain_arrays(no_tracer_leak_check, length, fn):
    """Only the hijax array goes through its type's lowering."""
    v = _HiAndPlain(length, jnp.ones(3), jnp.arange(3))

    def loss(w):
        out = quax.quaxify(fn)(w)
        return jnp.sum(out.plain) + jnp.sum(out.hi.array)

    t = _HiAndPlain(length, jnp.ones(3), np.zeros(3, jax.dtypes.float0))
    factor = 0.0 if fn is jax.lax.stop_gradient else 1.0
    _, tangent = jax.jvp(loss, (v,), (t,))
    _, lin = jax.linearize(loss, v)
    assert jnp.allclose(tangent, factor * 9.0)
    assert jnp.allclose(lin(t), factor * 9.0)


_ALL = len(jax.devices())


@pytest.mark.parametrize(
    ("name", "body", "out_spec", "expected"),
    [
        (
            "psum",
            lambda a: jax.lax.psum(a, "i"),
            P(),
            lambda x: x.reshape(_ALL, -1).sum(0),
        ),
        (
            "pmax",
            lambda a: jax.lax.pmax(a, "i"),
            P(),
            lambda x: x.reshape(_ALL, -1).max(0),
        ),
        (
            "pmin",
            lambda a: jax.lax.pmin(a, "i"),
            P(),
            lambda x: x.reshape(_ALL, -1).min(0),
        ),
        (
            "ppermute",
            lambda a: jax.lax.ppermute(
                a, "i", [(i, (i + 1) % _ALL) for i in range(_ALL)]
            ),
            P("i"),
            lambda x: jnp.roll(x.reshape(_ALL, -1), 1, axis=0).reshape(-1),
        ),
        (
            "all_gather",
            lambda a: jax.lax.all_gather(a, "i", tiled=True),
            P("i"),
            lambda x: jnp.tile(x, _ALL),
        ),
        (
            "psum_scatter",
            lambda a: jax.lax.psum_scatter(a, "i", tiled=True),
            P("i"),
            lambda x: x.reshape(_ALL, -1).sum(0),
        ),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_a_collective_keeps_the_units(
    no_tracer_leak_check, name, body, out_spec, expected
):
    """`psum` and the other collectives move values of one quantity: same units."""
    mesh = jax.make_mesh((_ALL,), ("i",), axis_types=(AxisType.Auto,))
    arr = jnp.arange(float(2 * _ALL * _ALL))
    f = quax.quaxify(
        lambda v: jax.shard_map(body, mesh=mesh, in_specs=P("i"), out_specs=out_spec)(v)
    )

    out = jax.jit(f)(Unitful(arr, meters))

    assert out.units == METERS
    assert jnp.allclose(out.array, expected(arr))


def test_grad_through_psum(no_tracer_leak_check):
    # The square is outside the `shard_map`: a hijax residual of a product
    # inside a `shard_map` whose result is `psum`med makes JAX 0.12.1 report a
    # leaked tracer under `JAX_CHECK_TRACER_LEAKS`, also without Quax (#328).
    mesh = jax.make_mesh((_ALL,), ("i",), axis_types=(AxisType.Auto,))
    total = quax.quaxify(
        lambda v: jax.shard_map(
            lambda a: jax.lax.psum(a, "i"), mesh=mesh, in_specs=P("i"), out_specs=P()
        )(v)
    )
    x = Unitful(jnp.arange(float(2 * _ALL)), meters)

    def loss(v):
        return quax.quaxify(lambda y: jnp.sum(y * y))(total(v)).array

    grad = jax.jit(jax.grad(loss))(x)

    expected = jnp.tile(2 * x.array.reshape(_ALL, -1).sum(0), _ALL)
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, expected)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    "spec", [UnitfulArrayPspec(P("i")), P("i")], ids=["hijax-spec", "plain-spec"]
)
def test_shard_map_inside_quaxify(no_tracer_leak_check, jit, spec):
    """`quaxify` around the `shard_map`, as well as inside it. JAX's eager
    `shard_map` cannot take a hijax value, so Quax stages it under `jit`. A
    plain spec reaches the `Value`'s plain arrays too, so the mesh is `Auto`."""
    mesh = jax.make_mesh((len(jax.devices()),), ("i",), axis_types=(AxisType.Auto,))
    n = 2 * len(jax.devices())
    x = Unitful(
        jax.device_put(jnp.arange(float(n)), NamedSharding(mesh, P("i"))), meters
    )
    square = quax.quaxify(
        lambda v: jax.shard_map(
            lambda a: a * a, mesh=mesh, in_specs=spec, out_specs=spec
        )(v)
    )
    if jit:
        square = jax.jit(square)

    out = square(x)
    assert out.units == ((meters, 2),)
    assert jnp.allclose(out.array, x.array**2)
    assert out.leaf.array.sharding.spec == P("i")

    with jax.set_mesh(mesh):
        grad = jax.grad(lambda v: quax.quaxify(jnp.sum)(square(v)).array)(x)
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 2 * x.array)


# ---------------------------------------------------------------------------
# `custom_linear_solve` and `custom_vmap`
# ---------------------------------------------------------------------------


def _halve(v):
    return jax.lax.custom_linear_solve(
        lambda t: 2.0 * t, v, lambda mv, r: 0.5 * r, lambda mv, r: 0.5 * r
    )


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_custom_linear_solve(no_tracer_leak_check, length, jit):
    """JAX cannot type a hijax operand of `custom_linear_solve` under `jit`, so
    Quax calls the quaxified solve directly."""
    f = quax.quaxify(_halve)
    out = (jax.jit(f) if jit else f)(length)

    assert out.units == METERS
    assert jnp.allclose(out.array, 0.5 * length.array)


def test_grad_through_custom_linear_solve(no_tracer_leak_check, length):
    def loss(v):
        return quax.quaxify(lambda a: jnp.sum(_halve(a) * a))(v).array

    grad = jax.jit(jax.grad(loss))(length)

    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, length.array)


# `jnp.linalg.solve`: `lu`, `triangular_solve`, `gather` and `dot_general` keep
# track of the units.
_A = jnp.array([[4.0, 1.0], [2.0, 3.0]])
_B = jnp.array([1.0, 2.0])


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("a", "b", "units"),
    [
        (Unitful(_A, meters), _B, PER_METER),
        (_A, Unitful(_B, seconds), ((seconds, 1),)),
        (Unitful(_A, meters), Unitful(_B, seconds), ((meters, -1), (seconds, 1))),
        (
            Unitful(_A, meters),
            Unitful(jnp.eye(2), seconds),
            ((meters, -1), (seconds, 1)),
        ),
    ],
    ids=["a", "b", "both", "matrix-b"],
)
def test_linalg_solve(no_tracer_leak_check, jit, a, b, units):
    f = quax.quaxify(jnp.linalg.solve)
    out = (jax.jit(f) if jit else f)(a, b)

    plain = [x.array if isinstance(x, Unitful) else x for x in (a, b)]
    assert out.units == units
    assert jnp.allclose(out.array, jnp.linalg.solve(*plain))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_grad_of_linalg_solve_reaches_the_matrix(no_tracer_leak_check, jit):
    """JAX stops the gradient of the LU factors that `solve` uses, so the
    matrix's gradient comes from the implicit derivative through `matvec`."""

    def loss(a, b):
        return quax.quaxify(lambda x, y: jnp.sum(jnp.linalg.solve(x, y)))(a, b).array

    grad = jax.grad(loss, argnums=(0, 1))
    grad = jax.jit(grad) if jit else grad
    ga, gb = grad(Unitful(_A, meters), Unitful(_B, seconds))
    ra, rb = jax.grad(lambda a, b: jnp.sum(jnp.linalg.solve(a, b)), argnums=(0, 1))(
        _A, _B
    )

    assert ga.units == PER_METER
    assert gb.units == ((seconds, -1),)
    assert jnp.allclose(ga.array, ra)
    assert jnp.allclose(gb.array, rb)


def test_jvp_of_a_solve_whose_matvec_has_a_hijax_constant(no_tracer_leak_check):
    """`custom_linear_solve`'s implicit derivative, where Quax cannot bind it."""

    def solve(k, k_inv, v):
        return jax.lax.custom_linear_solve(lambda t: k * t, v, lambda mv, r: k_inv * r)

    k = Unitful(jnp.array([2.0, 4.0]), seconds)
    k_inv = Unitful(jnp.array([0.5, 0.25]), {seconds: -1})
    v = Unitful(jnp.array([1.0, 1.0]), meters)
    zero = Unitful(jnp.zeros(2), {seconds: -1})
    _, tangent = jax.jvp(quax.quaxify(solve), (k, k_inv, v), (k, zero, v))

    # x = v / k, so dx = dv / k - v dk / k**2, which is 0 here.
    assert jnp.allclose(tangent.array, 0.0)


def test_vmap_of_linalg_solve(no_tracer_leak_check):
    a = Unitful(jnp.stack([_A, 2 * _A, 3 * _A]), meters)
    b = Unitful(jnp.stack([_B] * 3), seconds)
    out = jax.vmap(
        quax.quaxify(jnp.linalg.solve),
        in_axes=(MAPPED, MAPPED),
        out_axes=MAPPED,
        axis_size=3,
    )(a, b)

    assert out.units == ((meters, -1), (seconds, 1))
    assert jnp.allclose(out.array, jax.vmap(jnp.linalg.solve)(a.array, b.array))


def test_vmap_of_unwrap_under_jit(no_tracer_leak_check):
    """`Unwrap`'s batching rule must give the batched array's type, which under
    a trace is its shape."""
    q = Unitful(jnp.ones((3, 2)), meters).leaf
    out = jax.vmap(jax.jit(lambda u: jnp.sum(unwrap(u))), in_axes=MAPPED, axis_size=3)(
        q
    )

    assert jnp.allclose(out, 2.0)


@jax.custom_batching.custom_vmap
def _cv_square(v):
    return v * v


@_cv_square.def_vmap
def _cv_square_rule(axis_size, in_batched, v):
    return v * v, in_batched[0]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_custom_vmap(no_tracer_leak_check, length, jit):
    f = quax.quaxify(_cv_square)
    out = (jax.jit(f) if jit else f)(length)

    assert out.units == ((meters, 2),)
    assert jnp.allclose(out.array, length.array**2)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_custom_vmap_traces_its_body_once(
    no_tracer_leak_check, length, jit, monkeypatch
):
    """The hi primitive runs the trace taken for its output types, not the body
    again."""
    import quax._primitives as primitives

    calls = []
    original = primitives._Quaxify

    class Counting(original):
        def __call__(self, *args, **kwargs):
            calls.append(None)
            return original.__call__(self, *args, **kwargs)

    # A function of its own, so that no earlier test's `jit` cache has its trace.
    @jax.custom_batching.custom_vmap
    def square(v):
        return v * v

    square.def_vmap(_cv_square_rule)

    monkeypatch.setattr(primitives, "_Quaxify", Counting)
    f = quax.quaxify(square)
    (jax.jit(f) if jit else f)(length)

    assert len(calls) == 1


# Callbacks: JAX cannot hand a hijax value to the host, so Quax passes its plain
# arrays and the callback gets the value built again by `raise_val`.
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("which", ["debug", "pure", "io"])
def test_a_callback_sees_the_hijax_value(no_tracer_leak_check, length, jit, which):
    seen = []
    result = jax.ShapeDtypeStruct((), jnp.float32)

    def host(x):
        seen.append(x)
        return jnp.float32(0.0)

    def body(x):
        if which == "debug":
            jax.debug.callback(host, x)
            return x
        if which == "pure":  # unused, a pure callback would be dropped
            return x, jax.pure_callback(host, result, x)
        return x, io_callback(host, result, x)

    f = quax.quaxify(body)
    (jax.jit(f) if jit else f)(length)
    jax.effects_barrier()

    (one,) = seen
    assert isinstance(one, Unitful)
    assert one.leaf.units == METERS
    assert np.array_equal(one.leaf.array, length.leaf.array)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_debug_print_of_a_hijax_value(no_tracer_leak_check, capfd, length, jit):
    def body(x):
        jax.debug.print("x={}", x)
        return x

    f = quax.quaxify(body)
    (jax.jit(f) if jit else f)(length)
    jax.effects_barrier()

    assert "UnitfulArray(" in capfd.readouterr().out


def test_a_callback_under_grad_and_vmap_of_a_hijax_value(no_tracer_leak_check):
    seen = []

    def body(x):
        jax.debug.callback(lambda a: seen.append(type(a)), x)
        return x * x

    def loss(v):
        return quax.quaxify(jnp.sum)(quax.quaxify(body)(v)).array

    grad = jax.jit(jax.grad(loss))(Unitful(jnp.array([1.0, 2.0]), meters))
    batched = jax.vmap(
        quax.quaxify(body), in_axes=MAPPED, out_axes=MAPPED, axis_size=2
    )(Unitful(jnp.ones((2, 3)), meters))
    jax.effects_barrier()

    assert grad.leaf.units == PER_METER
    assert jnp.allclose(grad.leaf.array, jnp.array([2.0, 4.0]))
    assert batched.leaf.units == ((meters, 2),)
    assert set(seen) == {Unitful}


_CV_CALLS: list[list[bool]] = []


@jax.custom_batching.custom_vmap
def _cv_scale(v, s):
    return v * s


@_cv_scale.def_vmap
def _cv_scale_rule(axis_size, in_batched, v, s):
    _CV_CALLS.append(list(in_batched))
    if not in_batched[0]:
        v = jnp.broadcast_to(v, (axis_size, *v.shape))
    if not in_batched[1]:
        s = jnp.broadcast_to(s, (axis_size, *jnp.shape(s)))
    return v * s, True


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("batched_s", [True, False], ids=["s-batched", "s-not"])
def test_vmap_of_custom_vmap_uses_the_rule(no_tracer_leak_check, jit, batched_s):
    """JAX's batching rule for `custom_vmap` moves an integer batch axis, which a
    hijax value does not have, so Quax batches it itself, with the custom rule."""
    x = Unitful(jnp.arange(6.0).reshape(3, 2), meters)
    s = jnp.arange(6.0).reshape(3, 2) + 1
    fn = jax.vmap(
        quax.quaxify(_cv_scale),
        in_axes=(MAPPED, 0 if batched_s else None),
        out_axes=MAPPED,
        axis_size=3,
    )
    fn = jax.jit(fn) if jit else fn
    _CV_CALLS.clear()

    out = fn(x, s if batched_s else s[0])

    assert _CV_CALLS == [[True, batched_s]]
    assert out.units == ((meters, 1),)
    assert jnp.allclose(out.array, x.array * (s if batched_s else s[0]))


def test_vmap_of_vmap_of_custom_vmap(no_tracer_leak_check):
    x = Unitful(jnp.arange(12.0).reshape(2, 3, 2), meters)
    inner = jax.vmap(
        quax.quaxify(_cv_scale), in_axes=(MAPPED, MAPPED), out_axes=MAPPED, axis_size=3
    )
    out = jax.vmap(inner, in_axes=(MAPPED, MAPPED), out_axes=MAPPED, axis_size=2)(x, x)

    assert out.units == ((meters, 2),)
    assert jnp.allclose(out.array, x.array**2)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_grad_through_custom_vmap(no_tracer_leak_check, length, jit):
    """Reverse mode goes through the body, so it works on a hijax value although
    JAX's own `custom_vmap` has none."""

    def loss(v):
        return quax.quaxify(lambda a: jnp.sum(_cv_scale(a, a)))(v).array

    grad = (jax.jit(jax.grad(loss)) if jit else jax.grad(loss))(length)

    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 2 * length.array)


def test_grad_of_vmap_of_custom_vmap(no_tracer_leak_check):
    x = Unitful(jnp.arange(6.0).reshape(3, 2), meters)

    def loss(v):
        sq = jax.vmap(
            quax.quaxify(_cv_scale),
            in_axes=(MAPPED, MAPPED),
            out_axes=MAPPED,
            axis_size=3,
        )(v, v)
        return jnp.sum(sq.array)

    _CV_CALLS.clear()
    grad = jax.grad(loss)(x)

    assert _CV_CALLS == [[True, True]]
    assert grad.units == PER_METER
    assert jnp.allclose(grad.array, 2 * x.array)


def test_vmap_of_custom_vmap_needs_a_batched_hijax_operand(no_tracer_leak_check):
    """A batched hijax output needs a `MappingSpec`, which Quax takes from a
    batched hijax operand of the same type."""
    y = Unitful(jnp.ones(2), meters)
    fn = jax.vmap(lambda c: quax.quaxify(_cv_scale)(y, c), out_axes=MAPPED)

    with pytest.raises(NotImplementedError, match="MappingSpec"):
        fn(jnp.ones((3, 2)))
