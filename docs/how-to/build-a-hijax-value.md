# How to build a hijax value from scratch

[Transform metadata under autodiff](transform-metadata-under-autodiff.md) says
*why* you would. This page is a complete, runnable walk-through of *how*, in
small pieces: a `Tagged` array that carries a string `tag` in its **type**, with
one binary operation. Change the type's `to_ct_aval` to get a cotangent type of
your own.

Everything below is experimental: see [what does not work](../reference/hijax-limits.md)
before you commit.

## Who owns what

There are two libraries on this page, and the line between them matters. Almost
all of the work is **JAX's hijax API**: you define a type, its operations and
their derivative rules, and JAX calls them. **Quax adds one thing on top**: it
lets code you did not write (`a + a`, `jnp.*`, a solver) run on your type. If you
never need that, you can stop after step 3 and use no Quax at all.

| | JAX hijax (`jax.experimental.hijax`) | Quax (`quax.experimental.hijax`) |
|---|---|---|
| Defines | a *type* (`HiType`), its *primitives* (`HiPrim`), and the derivative, batching and lowering rules | a *value* that holds one hijax value (`HiValue`) and the map from `lax` primitives to your hijax functions (`quax.register(..., unwrap=...)`) |
| You write | the type, one `HiPrim` per operation | a few lines of constructor, and one `quax.register` call per primitive |
| JAX calls it for | `jit`, `grad`, `jvp`, `vmap`, `scan` | `quaxify`, and so unmodified `jnp`/`lax` code |
| Stable? | No: renamed in most releases | No: follows JAX, and absorbs the renames |

Imports follow the same line. The hijax names that every JAX from 0.10.2 exports
come **from JAX**. Two names moved between releases, so those come **from Quax**,
which resolves them for you:

<!--- skip: start if(not have_hijax, 'hijax needs a newer JAX than quax does') -->
```python
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

# --- JAX: the hijax API, the same on every JAX from 0.10.2 ---------------------
from jax.experimental.hijax import (
    HiType,  # the type of a hijax value
    instantiate_zeros,  # turn a symbolic-zero tangent into a real value
    register_hitype,  # tell JAX which type a Python value has
    ShapedArray,  # a plain array type, for the arrays a hijax type is made of
)

# --- JAX, but renamed between releases: import them through Quax --------------
#   HiPrim:      `VJPHiPrimitive` up to JAX 0.11.1, `HiPrim` from 0.12
#   MappingSpec: reachable only from `jax._src` before JAX 0.11.0
from quax.experimental.hijax import HiPrim, MappingSpec

# --- Quax: the wrapper and the rule registration ------------------------------
import quax
from quax.experimental.hijax import HiValue
```

## Step 1 (JAX): the value

A hijax value is an ordinary frozen dataclass. It must **not** be a pytree: JAX
flattens a pytree into its leaves *before* it looks up hijax types, so a pytree
can never carry one.

```python
@dataclass(frozen=True)
class Tagged:
    array: Any
    tag: str
```

One consequence to keep in mind: under a trace you hold a *tracer* of the hijax
type, not a `Tagged`, so `isinstance(x, Tagged)` is `False` for it. Ask for the
*type* instead, with `isinstance(jax.typeof(x), TaggedTy)`, which is true for a
`Tagged` and for a tracer of one. (`quax.examples.hijax` instead gives its value
class a metaclass that makes `isinstance` itself answer yes for tracers, as
hijax's own `Box` and `Log` do. That is only worth it if you want `isinstance` to
work everywhere; this page does not need it.)

## Step 2 (JAX): the type

The type is what JAX sees in a jaxpr. It is frozen and hashable, because it is
stored in jaxprs, and holds no arrays or tracers: only static facts (shape, dtype,
and here the `tag`).

```python
@dataclass(frozen=True)
class TaggedSpec(MappingSpec):
    """Says which axis of a `Tagged` is mapped, for `vmap` and `scan`."""


@dataclass(frozen=True)
class TaggedTy(HiType):
    shape: tuple
    dtype: Any
    tag: str

    # -- lowering: the plain arrays this type is made of, and how to convert
    def lo_ty(self):
        return [ShapedArray(self.shape, self.dtype)]

    def lower_val(self, v):
        return [v.array]

    def raise_val(self, array):
        return Tagged(array, self.tag)

    # -- autodiff: the tangent and cotangent *types*. They are separate methods,
    # so a cotangent need not have the primal's type. Change `to_ct_aval` to
    # make yours differ, as `quax.examples.hijax` does for units.
    def to_tangent_aval(self):
        return self

    def to_ct_aval(self):
        return self

    def vspace_zero(self):  # needed because the tangent type is itself hijax
        return Tagged(jnp.zeros(self.shape, self.dtype), self.tag)

    def vspace_add(self, x, y):  # ... and so must accumulate
        return add(x, y)

    # -- vmap and scan: how the type loses and gains a leading axis
    def dec_rank(self, size, spec):
        return TaggedTy(self.shape[1:], self.dtype, self.tag)

    def inc_rank(self, size, spec):
        return TaggedTy((size, *self.shape), self.dtype, self.tag)

    def leading_axis_spec(self):
        return TaggedSpec()

    # -- attributes JAX reads off a type. `scan` under `jit`/`grad` needs `mat`
    # (and `vma` on older JAX) from a carry's type; a plain array type of the
    # same shape and dtype is the right answer for both.
    ndim = property(lambda s: len(s.shape))
    mat = property(lambda s: ShapedArray(s.shape, s.dtype).mat)
    vma = property(lambda s: ShapedArray(s.shape, s.dtype).vma)

    # -- how it prints in a jaxpr, e.g. `a:tag[3]{demo}`
    def str_short(self, short_dtypes=False, **kwargs):
        return f"tag[{','.join(map(str, self.shape))}]{{{self.tag}}}"

    __repr__ = str_short


register_hitype(Tagged, lambda v: TaggedTy(v.array.shape, v.array.dtype, v.tag))
```

`register_hitype` is the link between the two classes: given a `Tagged`, JAX now
knows its type is a `TaggedTy`.

## Step 3 (JAX): the primitives

A hijax type gets no operations for free. Each one is a `HiPrim`: its typing rule
(`in_avals`, `out_aval`, `params`), its implementation (`expand`), and one rule
for each transformation you intend to support (`jvp` for forward mode, `vjp_fwd`
and `vjp_bwd_retval` for reverse mode, `batch` for `vmap`). Two are needed just to
cross the boundary between plain arrays and `Tagged`:

```python
class Wrap(HiPrim):
    """`array -> Tagged`. The way to build a `Tagged` under a trace."""

    def __init__(self, a, tag):
        self.in_avals = (a,)
        self.out_aval = TaggedTy(a.shape, a.dtype, tag)
        self.params = {"tag": tag}
        super().__init__()

    def expand(self, x):
        return Tagged(x, self.tag)

    def jvp(self, primals, tangents):
        (x,), (t,) = primals, tangents
        return self(x), self(instantiate_zeros(t))

    def vjp_fwd(self, nzs, x):
        return self(x), None

    def vjp_bwd_retval(self, res, g):
        return (unwrap(instantiate_zeros(g)),)

    def batch(self, axis_data, args, dims):
        (x,), (d,) = args, dims
        return self(jnp.moveaxis(x, d, 0) if d is not None else x), TaggedSpec()


class Unwrap(HiPrim):
    """`Tagged -> array`."""

    def __init__(self, ty):
        self.in_avals = (ty,)
        self.out_aval = ShapedArray(ty.shape, ty.dtype)
        self.params = {}
        super().__init__()

    def expand(self, t):
        return t.array

    def jvp(self, primals, tangents):
        (t,), (tt,) = primals, tangents
        return self(t), self(instantiate_zeros(tt))

    def vjp_fwd(self, nzs, t):
        return self(t), None  # a residual must be a JAX value: keep none

    def vjp_bwd_retval(self, res, g):
        return (wrap(g, self.in_avals[0].tag),)  # read statics off `in_avals`

    def batch(self, axis_data, args, dims):
        (t,), (d,) = args, dims
        return self(t), 0 if d is not None else None
```

Then the operation itself. `add` does not change the type, so its cotangent rule
passes the cotangent to both operands:

```python
class Add(HiPrim):
    def __init__(self, ty):
        self.in_avals = (ty, ty)
        self.out_aval = ty
        self.params = {}
        super().__init__()

    def expand(self, x, y):
        return Tagged(x.array + y.array, self.out_aval.tag)

    def jvp(self, primals, tangents):
        return self(*primals), self(*map(instantiate_zeros, tangents))

    def vjp_fwd(self, nzs, x, y):
        return self(x, y), None

    def vjp_bwd_retval(self, res, g):
        g = instantiate_zeros(g)
        return g, g

    def batch(self, axis_data, args, dims):
        return self(*args), TaggedSpec()
```

Three one-line helpers build a primitive from the argument *types* and apply it
at once. This is the idiom: calling `Tagged(...)` directly under a trace would
hide a tracer inside a container JAX treats as a constant.

```python
def wrap(array, tag):
    return Wrap(jax.typeof(array), tag)(array)


def unwrap(t):
    return Unwrap(jax.typeof(t))(t)


def add(x, y):
    return Add(jax.typeof(x))(x, y)
```

**That is a complete hijax type, and none of it mentions Quax.** It already works
with plain JAX transformations (`jit` too), called through the functions above:

```python
def f(a):
    t = wrap(a, "demo")
    return unwrap(add(t, t)).sum()


print(f(jnp.arange(3.0)))  # 6.0
print(jax.grad(f)(jnp.arange(3.0)))  # [2. 2. 2.]
```

What you do *not* get is `t + t` or `jnp.add(t, t)`: `jnp` functions reject a
hijax type, and every operation you want is a function you write. That is the
gap Quax fills.

## Step 4 (Quax): run existing code on it

Quax's contribution is two things, both small. [`HiValue`][quax.experimental.hijax.HiValue]
is a `quax.Value` that holds one hijax value as its single leaf. Give it a
friendly constructor, and take care not to wrap twice: a hijax tracer already
passes `equinox.is_array_like`, so test for your own hijax *type* instead.
[`quax.register`][] with `unwrap=TaggedArray` then maps a `lax` primitive to the
hijax function that implements it: the rule receives the leaves, and a hijax
result is wrapped back up.

```python
class TaggedArray(HiValue):
    def __init__(self, array, tag=""):
        # Not `isinstance(array, Tagged)`: that is False for a tracer of a `Tagged`.
        is_tagged = isinstance(jax.typeof(array), TaggedTy)
        self.leaf = array if is_tagged else wrap(array, tag)


quax.register(lax.add_p, unwrap=TaggedArray)(add)
```

Now unmodified code runs on it. `quaxify` is Quax; the jaxpr it prints is
JAX's, and shows the type of every variable:

```python
x = TaggedArray(jnp.arange(3.0), "demo")

print(jax.make_jaxpr(quax.quaxify(lambda a: a + a))(x))
# The jaxpr shows `a:tag[3]{demo}`. The text after `=` differs between JAX
# releases, but the type of every variable does not.

y = quax.quaxify(lambda a: a + a)(x)
print(y.leaf)  # Tagged(array=Array([0., 2., 4.], dtype=float32), tag='demo')
```

Only `add_p` has a rule, so any other operation (`a * a`, `jnp.sum(a)`) raises
`Refusing to materialise TaggedArray`. That is deliberate: falling back to a plain
array would silently drop the `tag`. Add a primitive and a `quax.register(..., unwrap=TaggedArray)`
for each operation you need.

Autodiff and `vmap` are JAX's, driven by the rules you wrote in step 3. Put
`grad` *outside* `quaxify`, and give `vmap` the spec:

```python
loss = lambda v: unwrap(quax.quaxify(lambda a: a + a)(v).leaf).sum()
print(jax.grad(loss)(x).leaf)  # Tagged(array=Array([2., 2., 2.], ...), tag='demo')

batched = TaggedArray(jnp.ones((3, 2)), "d")
mapped = jax.vmap(
    quax.quaxify(lambda a: a + a),
    in_axes=TaggedSpec(),
    out_axes=TaggedSpec(),
    axis_size=3,
)
print(mapped(batched).leaf.array.shape)  # (3, 2)
```

<!--- skip: end -->

## Rules that bite

Mostly JAX's:

- A batch rule is called even when nothing is batched, and must return the output
  spec (or `None`).
- An unbatched operand next to a batched one needs a leading axis added by hand.
  A *scalar* operand also has to be broadcast to its peers' per-example shape: see
  `_align_ranks` in `quax.examples.hijax`.
- A residual returned from `vjp_fwd` must be a JAX value. Read statics such as a
  tag from `self.in_avals` instead.

Quax's:

- `quax.register(..., unwrap=)` passes a rule the primitive parameters it names
  (or all of them, with `**kwargs`). An unnamed parameter is dropped only when it
  is `None`; any other value is an error, so name it or take `**kwargs`. Adapt
  with a lambda when the parameters do not line up.
- An unwrapped rule's operands are its positional parameters without defaults,
  so a `*args` function is refused; name the operands in a lambda.
- `grad` inside `quaxify` cannot see your hijax type, only the plain array type
  that `HiValue` reports, so it seeds the output with a dimensionless `1.0` and
  the result has the output's units divided by the primal's (a plain array when
  they cancel), not your cotangent type. Put `grad` outside `quaxify`, or call
  `jax.vjp` inside it with a cotangent of the output's cotangent type.
- To use your type under `jax.shard_map`, implement `shard`, `unshard`, `nospec`
  and a `sharding` property on it, and a `HiPspec` for its specs;
  `UnitfulArrayTy` and `UnitfulArrayPspec` in `quax.examples.hijax` show how.
  Keep the wrapped array's type (its sharding and the mesh axes it varies over)
  in your type and in its equality, since JAX caches traces by type (compare
  it with `jax._src.core.typematch`, as JAX compares plain array types, so a
  value with no mesh still matches one on a mesh); check
  replication in `unshard`, since JAX checks only a plain `PartitionSpec`; and
  register a rule for `pvary` so that `jnp` can mix your value with a varying
  plain array.
