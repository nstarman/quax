"""The Quax layer: an `ArrayValue` whose leaf is a hijax `UnitfulArray`.

The hijax type in [`_unitful_array.py`][] is complete but unfriendly: hijax
types get no operations for free, so `jnp.sum(unitful_array)` is an error and
every unit-aware program has to be written against the primitives by hand.

Quax fixes exactly that, and [`quax.experimental.hijax`][] supplies the
plumbing. `Unitful` is a `HiValue` -- a `quax.ArrayValue`, so a pytree, holding
one `UnitfulArray` as its single leaf -- and `quax.register(..., unwrap=Unitful)`
maps the `lax` primitives that `jnp` emits onto the hijax primitives.
Unmodified array code then runs, while the units, the typed jaxpr, and the
inverted cotangent type all live in the leaf's hijax type.
"""

__all__ = ("MAPPED", "Unitful")

from typing import Any

import jax
import jax.lax as lax
from jax._src import core as jax_core
from jax._src.ad_util import add_jaxvals_p
from jax._src.lax import parallel as lax_parallel

import quax
from quax.experimental.hijax import HiValue

from . import _unitful_array as hi
from ._unitful_array import UnitfulArray, UnitfulArraySpec, Units, UnitsLike


class Unitful(HiValue):
    """An array with physical units, backed by a hijax type.

    Same idea as [`quax.examples.unitful.Unitful`][], different construction:
    the units live in the JAX *type* of the leaf rather than in a static pytree
    field. Two things follow that the pure-Quax version cannot do. The units
    appear in jaxprs, so a traced program is checked and readable. And a
    cotangent carries the inverse units, because the hijax type says so --
    differentiating a dimensionless loss with respect to a length gives a
    per-length gradient, where Quax alone must return the primal's own metadata
    (see [Autodiff](../autodiff.md#metadata-on-a-cotangent-is-the-primals)).

    Refuses to [`quax.Value.materialise`][], so a primitive with no registered
    rule is an error rather than a silent unit loss.

    **Arguments:**

    - `array`: the array to attach units to. An existing
        [`UnitfulArray`][quax.examples.hijax.UnitfulArray] is taken as-is.
    - `units`: either a single `Dimension`, or a dict from `Dimension` to
        integer exponent -- e.g. `{meters: 1, seconds: -2}` for an acceleration.
    """

    def __init__(self, array: Any, units: UnitsLike = (), /) -> None:
        # A hi value is held as-is; anything else is an array to attach units
        # to. The `isinstance` is true for a tracer of a unitful array as well
        # as for a `UnitfulArray` instance, which matters because the dispatch
        # rules construct `Unitful`s under a trace. Do not test
        # `eqx.is_array_like` here: such a tracer forwards `.shape` and
        # `.dtype` from its type, so it passes that check and would be wrapped
        # a second time.
        self.leaf = array if isinstance(array, UnitfulArray) else hi.wrap(array, units)

    @property
    def units(self) -> Units:
        """The units of the wrapped array, as a `Units` tuple."""
        return jax.typeof(self.leaf).units

    @property
    def array(self) -> Any:
        """The wrapped array, with the units dropped.

        Applies the `unwrap` primitive, so this is usable under a trace as well
        as eagerly.
        """
        return hi.unwrap(self.leaf)


MAPPED = UnitfulArraySpec()
"""The `vmap` axis entry for a mapped [`Unitful`][quax.examples.hijax.Unitful].

`vmap` will not guess how a hijax type is batched, so it takes a mapping spec
in place of an axis index, and it cannot infer the axis size from one either:

```python
import jax
import jax.numpy as jnp
import quax
from quax.examples.hijax import MAPPED, Unitful
from quax.examples.unitful import meters

xs = Unitful(jnp.arange(6.0).reshape(3, 2), meters)
out = jax.vmap(
    quax.quaxify(lambda a: a * a), in_axes=MAPPED, out_axes=MAPPED, axis_size=3
)(xs)
```

`axis_size` is only needed when every mapped argument is a `Unitful`; with a
plain array argument as well, `vmap` infers the size from it as usual. Putting
`vmap` inside the `quaxify` instead -- `quax.quaxify(jax.vmap(f))` -- needs
none of this, because `vmap` then sees plain arrays.
"""


# One registration per `lax` primitive that `jnp` emits for the supported
# operations. `unwrap=Unitful` makes each rule receive the hijax leaves and wrap
# a hijax result back up; `quax.register` generates the mixed `Unitful`/array
# operand combinations. All the unit algebra, and every autodiff and batching
# rule, lives in the hijax layer, which is the point: that is where JAX can act
# on it. Each lambda adapts a primitive's keyword parameters to the hijax
# function's positional ones.
quax.register(lax.mul_p, unwrap=Unitful)(hi.mul)
quax.register(lax.add_p, unwrap=Unitful)(hi.add)
quax.register(lax.integer_pow_p, unwrap=Unitful)(lambda q, *, y, **kw: hi.int_pow(q, y))
# `**kw` absorbs the params that do not affect units.
quax.register(lax.reduce_sum_p, unwrap=Unitful)(
    lambda q, *, axes, **kw: hi.sum(q, axes)
)


# Autodiff sums cotangents with `add_any`. One that JAX started as plain zeros
# (a `scan` accumulator, say) is added in the other one's units: the generic
# `HiValue` rule would add it as a dimensionless array, a unit error. Two
# cotangents summed here are for one primal, so in a program whose units are
# consistent they have the same units; a plain one is taken to have them.
def _add_cotangents(x: Any, y: Any, /) -> Any:
    if not isinstance(x, UnitfulArray):
        x = hi.wrap(x, jax.typeof(y).units)
    elif not isinstance(y, UnitfulArray):
        y = hi.wrap(y, jax.typeof(x).units)
    return hi.add(x, y)


quax.register(add_jaxvals_p, unwrap=Unitful)(_add_cotangents)
# `jnp` inserts `pvary` to make a replicated operand vary over the same
# `shard_map` axes as the other operand.
quax.register(jax_core.pvary_p, unwrap=Unitful)(
    lambda q, *, axes: hi.pcast_varying(q, frozenset(axes))
)
quax.register(lax.broadcast_in_dim_p, unwrap=Unitful)(
    # JAX sometimes passes NumPy integers (`jnp.linalg.solve` with a matrix `b`).
    lambda q, *, shape, broadcast_dimensions, sharding=None, **kw: hi.broadcast_in_dim(
        q,
        tuple(map(int, shape)),
        tuple(map(int, broadcast_dimensions)),
        sharding,
    )
)


# `shard_map` collectives move or combine values of one quantity across devices,
# so the units are unchanged and each is bound on the plain array (see
# `hi.collective`). `pmean` is `psum` followed by a division, which this example
# has no rule for.
def _collective_rule(primitive: Any, /) -> Any:
    def rule(q: UnitfulArray, /, **params: Any) -> UnitfulArray:
        return hi.collective(primitive, q, **params)

    return rule


for _collective in (
    lax_parallel.psum_p,
    lax_parallel.psum_invariant_p,
    lax_parallel.pmax_p,
    lax_parallel.pmin_p,
    lax_parallel.ppermute_p,
    lax_parallel.pbroadcast_p,
    lax_parallel.all_gather_p,
    lax_parallel.all_gather_invariant_p,
    lax_parallel.all_to_all_p,
    lax_parallel.reduce_scatter_p,
):
    quax.register(_collective, unwrap=Unitful)(_collective_rule(_collective))


# ---------------------------------------------------------------------------
# Indexing, products and the linear solve (`jnp.linalg.solve`)
# ---------------------------------------------------------------------------
# Each binds the primitive on the plain arrays, between `unwrap` and `wrap`, and
# works out the result's units. JAX's own derivative and batching rules of the
# primitive then apply, through those of `wrap` and `unwrap`.


def _units(x: Any, /) -> Units:
    return jax.typeof(x).units if isinstance(x, UnitfulArray) else ()


def _lo(x: Any, /) -> Any:
    return hi.unwrap(x) if isinstance(x, UnitfulArray) else x


def _keeps_units(primitive: Any, /) -> Any:
    """A rule for a primitive on one array whose result is made of its elements
    (reshaping, slicing): the units are kept."""

    def rule(q: Any, /, **params: Any) -> Any:
        return hi.wrap(primitive.bind(_lo(q), **params), _units(q))

    return rule


for _p in (lax.squeeze_p, lax.reshape_p, lax.transpose_p, lax.rev_p, lax.slice_p):
    quax.register(_p, unwrap=Unitful)(_keeps_units(_p))


def _gather(operand: Any, indices: Any, /, **params: Any) -> Any:
    if isinstance(indices, UnitfulArray):
        msg = "`gather` indices cannot have units."
        raise TypeError(msg)
    return hi.wrap(lax.gather_p.bind(_lo(operand), indices, **params), _units(operand))


quax.register(lax.gather_p, unwrap=Unitful)(_gather)


def _dot_general(x: Any, y: Any, /, **params: Any) -> Any:
    out = lax.dot_general_p.bind(_lo(x), _lo(y), **params)
    return hi.wrap(out, hi.mul_units(_units(x), _units(y)))


quax.register(lax.dot_general_p, unwrap=Unitful)(_dot_general)


def _lu(a: Any, /) -> Any:
    # The packed `lu` holds `L` (unit diagonal, so dimensionless) below the
    # diagonal and `U` (in `a`'s units) on and above it. One array has one unit,
    # so the packed one is given `a`'s; `triangular_solve` with
    # `unit_diagonal=True`, which is how `L` is used, ignores them.
    lu, pivots, permutation = lax.linalg.lu_p.bind(_lo(a))
    return hi.wrap(lu, _units(a)), pivots, permutation


quax.register(lax.linalg.lu_p, unwrap=Unitful)(_lu)


def _triangular_solve(a: Any, b: Any, /, *, unit_diagonal: bool, **params: Any) -> Any:
    # Solves `a x = b` (or `x a = b`): `x` is in `b`'s units over `a`'s. A matrix
    # with a unit diagonal is dimensionless, whatever units it is given.
    out = lax.linalg.triangular_solve_p.bind(
        _lo(a), _lo(b), unit_diagonal=unit_diagonal, **params
    )
    a_units = () if unit_diagonal else _units(a)
    return hi.wrap(out, hi.mul_units(_units(b), hi.inv_units(a_units)))


quax.register(lax.linalg.triangular_solve_p, unwrap=Unitful)(_triangular_solve)
