"""A loop carry's structure must settle.

A `Value`'s metadata lives in its pytree structure rather than its aval, so
JAX's carry-stability check cannot see it. A body that changes it used to pass
that check and have the change dropped, returning a correct array wearing the
wrong units.
"""

import jax
import jax.numpy as jnp
import pytest
from jax import lax
from jaxtyping import ArrayLike

import quax
from quax.examples.unitful import meters, Unitful

from ..unit.myarray import DenseArray


def _while_squares(x):
    return lax.while_loop(
        lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] * c[1]), (0, x)
    )[1]


def _fori_squares(x):
    return lax.fori_loop(0, 3, lambda i, c: c * c, x)


def _scan_squares(x):
    return lax.scan(lambda c, _: (c * c, None), x, None, length=2)[0]


@pytest.mark.parametrize(
    "fn", [_while_squares, _fori_squares, _scan_squares], ids=["while", "fori", "scan"]
)
def test_changing_carry_metadata_raises(fn):
    """Squaring takes the units somewhere new on every iteration."""
    x = Unitful(jnp.asarray([2.0]), meters)

    with pytest.raises(TypeError, match="carry changed structure"):
        quax.quaxify(fn)(x)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: lax.while_loop(
            lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] + c[1]), (0, x)
        )[1],
        lambda x: lax.fori_loop(0, 3, lambda i, c: c + c, x),
        lambda x: lax.scan(lambda c, _: (c + c, None), x, None, length=2)[0],
    ],
    ids=["while", "fori", "scan"],
)
def test_stable_carry_metadata_still_runs(fn):
    """Doubling keeps the units, so the loop is representable."""
    x = Unitful(jnp.asarray([2.0]), meters)

    out = quax.quaxify(fn)(x)

    assert isinstance(out, Unitful)
    assert out.units == {meters: 1}


def test_materialising_carry_is_not_an_error():
    """Losing the wrapper is the documented fallback, not the failure above."""

    # `DenseArray` has no registered rules, so `c + x` materialises it.
    def f(carry, xs):
        return lax.scan(lambda c, x: (c + x, None), carry, xs)[0]

    out = quax.quaxify(jax.jit(f))(DenseArray(jnp.asarray(1.0)), jnp.arange(3.0))

    assert not isinstance(out, quax.ArrayValue)
    assert jnp.allclose(out, 1.0 + 0.0 + 1.0 + 2.0)


def test_materialised_while_carry_is_not_rewrapped():
    """`while_loop` labels its result from the settled body, not the input.

    It used to unflatten with the input treedef, so a materialised carry came
    back as the `Value` it no longer was.
    """

    def loop(x):
        return lax.while_loop(
            lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1] + 1.0), (0, x)
        )[1]

    out = quax.quaxify(jax.jit(loop))(DenseArray(jnp.asarray([1.0])))

    assert not isinstance(out, quax.ArrayValue)
    assert jnp.allclose(out, 4.0)


class _Negated(quax.ArrayValue):
    """Stands for `-x`: its leaf is not the array it materialises to."""

    x: jax.Array

    def aval(self):
        return jax.core.ShapedArray(jnp.shape(self.x), jnp.result_type(self.x))

    def materialise(self):
        return -self.x


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    "fn",
    [
        # From -1 the body runs twice; read as +1 it would not run at all.
        lambda c: lax.while_loop(lambda c: c < 0.0, lambda c: c + 0.5, c),
        # `fori_loop` with static bounds lowers to this `scan`.
        lambda c: lax.scan(lambda c, _: (c + 1.0, None), c, None, length=3)[0],
    ],
    ids=["while", "scan"],
)
def test_materialised_carry_starts_from_the_materialised_value(fn, jit):
    """A carry the body materialises enters the loop materialised.

    The settled body takes the slot as a plain array, so binding the `Value`'s
    own leaves there read `-x` as `x`. A `scan` also fed the plain array back
    into the `Value`'s slot on every iteration after the first.
    """
    x = _Negated(jnp.asarray(1.0))
    f = jax.jit(fn) if jit else fn

    out = quax.quaxify(f)(x)

    assert not isinstance(out, quax.ArrayValue)
    assert jnp.allclose(out, fn(-1.0))


def test_materialised_carry_with_no_arrays():
    """A `Zero` has no arrays to bind, so it must be materialised to one."""
    from quax.examples.zero import Zero

    def f(c):
        return lax.scan(lambda c, x: (c + x, None), c, jnp.arange(3.0))[0]

    out = quax.quaxify(f)(Zero((), jnp.float32))

    assert jnp.allclose(out, 3.0)


# ---------------------------------------------------------------------------
# A carry that starts plain and becomes a `Value`
# ---------------------------------------------------------------------------


class _Sum(quax.ArrayValue):
    """Stands for `a + b`. Two arrays, so a plain carry cannot stand for one."""

    a: jax.Array
    b: jax.Array

    def aval(self):
        return jax.core.ShapedArray(jnp.shape(self.a), jnp.result_type(self.a))

    def materialise(self):
        raise RuntimeError("no rule")


class _Liftable(_Sum):
    pass


@quax.lift.register
def lift_liftable(x: ArrayLike, like: _Liftable):
    return _Liftable(jnp.asarray(x, like.a.dtype), jnp.zeros_like(like.b))


def _register_sum(cls):
    @quax.register(lax.add_p)
    def add_sum_sum(x: cls, y: cls, /, **_):
        return cls(x.a + y.a, x.b + y.b)

    @quax.register(lax.add_p)
    def add_sum_array(x: cls, y: ArrayLike, /, **_):
        return cls(x.a + y, x.b)

    @quax.register(lax.add_p)
    def add_array_sum(x: ArrayLike, y: cls, /, **_):
        return type(y)(x + y.a, y.b)

    @quax.register(lax.convert_element_type_p)
    def convert_element_type_sum(x: cls, /, **_):
        return x  # a weakly typed carry only becomes strongly typed here


_register_sum(_Sum)
_register_sum(_Liftable)


def _add(c, v):
    return c + v, None


def _swap_and_add(ab, v):  # the first slot is a `Value` only once the second is
    a, b = ab
    return (b, a + v), None


_PLAIN_STARTS = {
    "scan": lambda v: lax.scan(lambda c, _: _add(c, v), 0.5, length=4)[0],
    "fori": lambda v: lax.fori_loop(0, 4, lambda _, c: c + v, 0.5),
    "while": lambda v: lax.while_loop(
        lambda s: s[0] < 4, lambda s: (s[0] + 1, s[1] + v), (0, 0.5)
    )[1],
    "nested": lambda v: lax.scan(
        lambda c, _: (lax.scan(lambda d, _: _add(d, v), c, length=2)[0], None),
        0.5,
        length=2,
    )[0],
}


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("fn", _PLAIN_STARTS.values(), ids=_PLAIN_STARTS)
def test_a_plain_carry_is_lifted_to_the_value_it_becomes(fn, jit):
    """One array went in and two came out, so they were read from the wrong ones."""
    v = _Liftable(jnp.asarray(1.0), jnp.asarray(10.0))
    f = quax.quaxify(jax.jit(fn) if jit else fn)

    for _ in range(2):  # the second call reads the cached body
        out = f(v)
        assert type(out) is _Liftable
        assert (out.a, out.b) == (4.5, 40.0)


def test_lifting_one_carry_slot_lifts_another():
    v = _Liftable(jnp.asarray(1.0), jnp.asarray(10.0))

    a, b = quax.quaxify(
        lambda v: lax.scan(lambda c, _: _swap_and_add(c, v), (0.0, 0.5), length=3)[0]
    )(v)

    assert (a.a, a.b, b.a, b.b) == (1.5, 10.0, 2.0, 20.0)


def test_a_carry_slot_that_stays_plain_is_not_lifted():
    v = _Liftable(jnp.asarray(1.0), jnp.asarray(10.0))

    count, total = quax.quaxify(
        lambda v: lax.scan(
            lambda c, _: ((c[0] + 1.0, c[1] + v), None), (0.0, 0.0), length=3
        )[0]
    )(v)

    assert isinstance(count, jax.Array) and count == 3
    assert (total.a, total.b) == (3.0, 30.0)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("fn", _PLAIN_STARTS.values(), ids=_PLAIN_STARTS)
def test_a_plain_carry_that_cannot_be_lifted_raises(fn, jit):
    v = _Sum(jnp.asarray(1.0), jnp.asarray(10.0))

    with pytest.raises(TypeError, match="starts as a plain array .* a `_Sum`"):
        quax.quaxify(jax.jit(fn) if jit else fn)(v)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("fn", _PLAIN_STARTS.values(), ids=_PLAIN_STARTS)
@pytest.mark.parametrize(
    "bad",
    [
        lambda x, like: x,
        lambda x, like: _Sum(jnp.asarray(x, like.a.dtype), like.b),
        lambda x, like: type(like)(jnp.asarray(x, like.a.dtype), jnp.zeros(2)),
        lambda x, like: type(like)(jnp.asarray(x, jnp.int32), like.b),
    ],
    ids=["plain", "class", "shape", "dtype"],
)
def test_a_lift_to_another_type_raises(bad, fn, jit):
    """`bind` does not check a carry, so a `scan` returned a wrong result."""

    class Sub(_Sum):
        pass

    @quax.lift.register
    def lift_sub(x: ArrayLike, like: Sub):
        return bad(x, like)

    v = Sub(jnp.asarray(1.0), jnp.asarray(10.0))
    with pytest.raises(TypeError, match="`quax.lift` was asked for a `Sub`"):
        quax.quaxify(jax.jit(fn) if jit else fn)(v)


def test_lift_without_a_rule_is_not_implemented():
    v = _Sum(jnp.asarray(1.0), jnp.asarray(10.0))

    assert quax.lift(0.5, v) is NotImplemented


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("fn", _PLAIN_STARTS.values(), ids=_PLAIN_STARTS)
def test_registering_a_lift_drops_the_cached_loop_bodies(fn, jit):
    """A cached body records which carry entries to lift, so it goes stale."""

    class Doubled(quax.ArrayValue):  # stands for `x / 2`
        x: jax.Array

        def aval(self):
            return jax.core.ShapedArray(jnp.shape(self.x), jnp.result_type(self.x))

        def materialise(self):
            raise RuntimeError("no rule")

    @quax.register(lax.add_p)
    def add_doubled_doubled(x: Doubled, y: Doubled, /, **_):
        return Doubled(x.x + y.x)

    @quax.register(lax.add_p)
    def add_array_doubled(x: ArrayLike, y: Doubled, /, **_):
        return Doubled(2 * x + y.x)

    @quax.register(lax.convert_element_type_p)
    def convert_element_type_doubled(x: Doubled, /, **_):
        return x

    v = Doubled(jnp.asarray(2.0))
    # One function throughout, so that JAX hands Quax the same cached jaxprs.
    f = quax.quaxify(jax.jit(fn) if jit else fn)
    before = f(v)

    @quax.lift.register
    def lift_doubled(x: ArrayLike, like: Doubled):
        return Doubled(jnp.asarray(2 * x, like.x.dtype))

    assert quax.lift(0.5, v).x == 1.0
    assert f(v).x == 9.0
    # Without a rule, the plain array is read as the `Value`'s own array.
    assert getattr(before, "x", before) != 9.0
