"""`jax.shard_map` *inside* `quaxify`: `_QuaxTrace.process_shard_map`."""

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

import quax
from quax._compat import JAX_GE_0_9_2
from quax.examples.lora import LoraArray
from quax.examples.unitful import meters, Unitful
from quax.examples.zero import Zero


pytestmark = pytest.mark.skipif(
    not JAX_GE_0_9_2, reason="`shard_map` inside `quaxify` needs JAX 0.9.2"
)

N_DEV = len(jax.devices())
N = 2 * N_DEV


@pytest.fixture
def mesh():
    return jax.make_mesh((N_DEV,), ("i",), axis_types=(AxisType.Auto,))


def _shard(mesh, x, spec=P("i")):
    return jax.device_put(x, NamedSharding(mesh, spec))


def _shard_map(mesh, f, in_specs=P("i"), out_specs=P("i")):
    return lambda *a: jax.shard_map(
        f, mesh=mesh, in_specs=in_specs, out_specs=out_specs
    )(*a)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_value_is_split_by_its_spec(mesh, jit):
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)
    f = quax.quaxify(_shard_map(mesh, lambda a: a * a))

    out = (jax.jit(f) if jit else f)(x)

    assert isinstance(out, Unitful)
    assert out.units == {meters: 2}
    assert jnp.array_equal(out.array, jnp.arange(float(N)) ** 2)
    assert out.array.sharding.spec == P("i")


def test_the_body_sees_one_shard(mesh):
    """Inside the body a `Value` has its per-device shape."""
    shapes = []

    def body(a):
        shapes.append(a.shape)
        return a

    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)
    quax.quaxify(_shard_map(mesh, body))(x)

    assert shapes == [(N // N_DEV,)]


def test_plain_arrays_are_unchanged(mesh):
    x = _shard(mesh, jnp.arange(float(N)))
    f = _shard_map(mesh, lambda a: jnp.sin(a) * 2)

    assert jnp.array_equal(quax.quaxify(f)(x), f(x))


def test_a_value_and_a_plain_array_together(mesh):
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)
    y = _shard(mesh, jnp.ones(N))
    f = _shard_map(mesh, lambda a, b: a * b, in_specs=(P("i"), P("i")))

    out = jax.jit(quax.quaxify(f))(x, y)

    assert out.units == {meters: 1}
    assert jnp.array_equal(out.array, jnp.arange(float(N)))


def test_a_collective_on_the_arrays(mesh):
    """`psum` reaches the body's arrays like any other primitive."""
    x = _shard(mesh, jnp.arange(float(N)))
    f = _shard_map(mesh, lambda a: jax.lax.psum(a, "i"), out_specs=P())

    assert jnp.array_equal(jax.jit(quax.quaxify(f))(x), jax.jit(f)(x))


def test_grad_through_shard_map_inside_quaxify(mesh):
    def loss(arr):
        x = Unitful(arr, meters)
        f = quax.quaxify(_shard_map(mesh, lambda a: a * a))
        return jnp.sum(f(x).array)

    arr = _shard(mesh, jnp.arange(float(N)))
    grad = jax.jit(jax.grad(loss))(arr)

    assert jnp.allclose(grad, 2 * jnp.arange(float(N)))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_replicated_lora_array(mesh, getkey, jit):
    lora = LoraArray(jnp.eye(N), rank=1, key=getkey())
    f = quax.quaxify(_shard_map(mesh, lambda w: w @ jnp.ones(N), P(), P()))

    out = (jax.jit(f) if jit else f)(lora)

    want = (lora._w + lora.a @ lora.b) @ jnp.ones(N)
    assert jnp.allclose(out, want)


def test_a_lora_array_cannot_be_split(mesh, getkey):
    """Its factors are not laid out like the array, so one spec cannot split it."""
    lora = LoraArray(jnp.eye(N), rank=1, key=getkey())
    f = quax.quaxify(_shard_map(mesh, lambda w: w @ jnp.ones(N)))

    with pytest.raises(NotImplementedError, match="cannot split an input of type"):
        f(lora)


def test_a_replicated_zero(mesh):
    f = quax.quaxify(_shard_map(mesh, lambda z: z + 1.0, P(), P()))

    assert jnp.array_equal(f(Zero((N,), jnp.float32)), jnp.ones(N))


@pytest.mark.skipif(N_DEV == 1, reason="one device does not split anything")
def test_a_zero_cannot_be_split(mesh):
    """Its shape is a static field, so it cannot shrink to one shard's."""
    f = quax.quaxify(_shard_map(mesh, lambda z: z + 1.0))

    with pytest.raises(NotImplementedError, match="it has no arrays"):
        f(Zero((N,), jnp.float32))


# A `Value` built from a split operand varies over the mesh axis, so JAX must
# mark an invariant operand that meets it (a replicated array, a Python scalar,
# a `scan` carry) as varying too.
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_value_times_a_replicated_array(mesh, jit):
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)
    f = quax.quaxify(_shard_map(mesh, lambda a, b: a * b, (P("i"), P()), P("i")))

    out = (jax.jit(f) if jit else f)(x, jnp.float32(2.0))

    assert out.units == {meters: 1}
    assert jnp.array_equal(out.array, 2 * jnp.arange(float(N)))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_value_times_a_python_scalar(mesh, jit):
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)
    f = quax.quaxify(_shard_map(mesh, lambda a: a * 2.0))

    out = (jax.jit(f) if jit else f)(x)

    assert out.units == {meters: 1}
    assert jnp.array_equal(out.array, 2 * jnp.arange(float(N)))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_scan_over_a_split_value(mesh, jit):
    def body(c, xs):
        return jax.lax.scan(lambda c, xi: (c + c, xi * 2.0), c, xs)[1]

    c = Unitful(jnp.float32(1.0), meters)
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)
    f = quax.quaxify(_shard_map(mesh, body, (P(), P("i")), P("i")))

    out = (jax.jit(f) if jit else f)(c, x)

    assert out.units == {meters: 1}
    assert jnp.array_equal(out.array, 2 * jnp.arange(float(N)))


def test_a_lora_built_in_the_body_cannot_be_split(mesh):
    """A `Value` the body makes is checked like one passed in."""
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)

    def body(_):
        return LoraArray(jnp.ones((2, 4)), rank=2, key=jax.random.key(0))

    with pytest.raises(NotImplementedError, match="an output of type LoraArray"):
        quax.quaxify(_shard_map(mesh, body))(x)

    out = quax.quaxify(_shard_map(mesh, body, out_specs=P()))(x)
    assert out.a.shape == (2, 2)


def test_a_unitful_built_in_the_body_is_split(mesh):
    x = Unitful(_shard(mesh, jnp.arange(float(N))), meters)

    out = quax.quaxify(_shard_map(mesh, lambda _: Unitful(jnp.ones(2), meters)))(x)

    assert out.units == {meters: 1}
    assert out.array.shape == (2 * N_DEV,)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_vmap_of_shard_map_inside_quaxify(mesh, jit):
    x = Unitful(jnp.arange(6.0).reshape(3, 2), meters)
    f = quax.quaxify(jax.vmap(_shard_map(mesh, lambda a: a * a, P(), P())))
    if jit:
        f = jax.jit(f)

    out = f(x)

    assert out.units == {meters: 2}
    assert jnp.array_equal(out.array, jnp.arange(6.0).reshape(3, 2) ** 2)


def test_vmap_of_shard_map_checks_a_value_built_in_the_body(mesh):
    """Under `vmap`, a `Value` the body makes is still checked against its spec."""
    x = Unitful(jnp.arange(3.0 * N).reshape(3, N), meters)

    def body(_):
        return LoraArray(jnp.ones((2, 4)), rank=2, key=jax.random.key(0))

    with pytest.raises(NotImplementedError, match="an output of type LoraArray"):
        quax.quaxify(jax.vmap(_shard_map(mesh, body, P(), P("i"))))(x)
