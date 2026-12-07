# Build a hijax value from scratch

[Transform metadata under autodiff](transform-metadata-under-autodiff.md) says
what the pieces are. This page is a complete, runnable skeleton of them, small
enough to read in one sitting: a `Tagged` array that carries a string `tag` in
its *type*, with one binary operation. Copy it and change the type's
`to_ct_aval` to get a cotangent type of your own.

Everything below is experimental: see
[what does not work](../hijax-limits.md) before you commit.

<!--- skip: start if(not have_hijax, 'hijax needs a newer JAX than quax does') -->
```python
from dataclasses import dataclass
from typing import Any

import jax
import jax._src.core as jax_core
import jax.numpy as jnp
from jax import lax

import quax
from quax.experimental.hijax import (
    HiPrim, HiType, HiValue, instantiate_zeros, MappingSpec, register_hitype,
    register_rules, ShapedArray,
)


class _Meta(type):
    """`isinstance(tracer, Tagged)` is true for a tracer of a `Tagged`'s type."""

    def __instancecheck__(cls, obj):
        return super().__instancecheck__(obj) or (
            isinstance(obj, jax_core.Tracer) and isinstance(jax.typeof(obj), TaggedTy)
        )


@dataclass(frozen=True)
class Tagged(metaclass=_Meta):  # a hijax value: NOT a pytree
    array: Any
    tag: str


@dataclass(frozen=True)
class TaggedSpec(MappingSpec):
    pass


@dataclass(frozen=True)
class TaggedTy(HiType):  # frozen and hashable: it lives in jaxprs
    shape: tuple
    dtype: Any
    tag: str

    # `lax.scan` under `jit`/`grad` reads `mat` (and `vma` on older JAX) off a
    # carry's type, and `ndim` is read by a few transformations.
    ndim = property(lambda s: len(s.shape))
    mat = property(lambda s: ShapedArray(s.shape, s.dtype).mat)
    vma = property(lambda s: ShapedArray(s.shape, s.dtype).vma)

    def lo_ty(self): return [ShapedArray(self.shape, self.dtype)]
    def lower_val(self, v): return [v.array]
    def raise_val(self, array): return Tagged(array, self.tag)
    def to_tangent_aval(self): return self
    def to_ct_aval(self): return self  # change this for a different cotangent type
    def vspace_zero(self): return Tagged(jnp.zeros(self.shape, self.dtype), self.tag)
    def vspace_add(self, x, y): return add(x, y)
    def dec_rank(self, size, spec): return TaggedTy(self.shape[1:], self.dtype, self.tag)
    def inc_rank(self, size, spec): return TaggedTy((size, *self.shape), self.dtype, self.tag)
    def leading_axis_spec(self): return TaggedSpec()
    def str_short(self, short_dtypes=False, **kw):
        return f"tag[{','.join(map(str, self.shape))}]{{{self.tag}}}"
    __repr__ = str_short


register_hitype(Tagged, lambda v: TaggedTy(v.array.shape, v.array.dtype, v.tag))


class Wrap(HiPrim):
    """`array -> Tagged`: how to build a `Tagged` under a trace."""
    def __init__(self, a, tag):
        self.in_avals = (a,)
        self.out_aval = TaggedTy(a.shape, a.dtype, tag)
        self.params = {"tag": tag}
        super().__init__()
    def expand(self, x): return Tagged(x, self.tag)
    def jvp(self, primals, tangents):
        (x,), (t,) = primals, tangents
        return self(x), self(instantiate_zeros(t))
    def vjp_fwd(self, nzs, x): return self(x), None
    def vjp_bwd_retval(self, res, g): return (unwrap(instantiate_zeros(g)),)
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
    def expand(self, t): return t.array
    def jvp(self, primals, tangents):
        (t,), (tt,) = primals, tangents
        return self(t), self(instantiate_zeros(tt))
    def vjp_fwd(self, nzs, t): return self(t), None
    def vjp_bwd_retval(self, res, g): return (wrap(g, self.in_avals[0].tag),)
    def batch(self, axis_data, args, dims):
        (t,), (d,) = args, dims
        return self(t), 0 if d is not None else None


class Add(HiPrim):
    def __init__(self, ty):
        self.in_avals = (ty, ty)
        self.out_aval = ty
        self.params = {}
        super().__init__()
    def expand(self, x, y): return Tagged(x.array + y.array, self.out_aval.tag)
    def jvp(self, primals, tangents):
        return self(*primals), self(*map(instantiate_zeros, tangents))
    def vjp_fwd(self, nzs, x, y): return self(x, y), None
    def vjp_bwd_retval(self, res, g):
        g = instantiate_zeros(g)
        return g, g
    def batch(self, axis_data, args, dims):
        return self(*args), TaggedSpec()


def wrap(array, tag): return Wrap(jax.typeof(array), tag)(array)
def unwrap(t): return Unwrap(jax.typeof(t))(t)
def add(x, y): return Add(jax.typeof(x))(x, y)


class TaggedArray(HiValue):
    def __init__(self, array, tag=""):
        self.leaf = array if isinstance(array, Tagged) else wrap(array, tag)


register_rules(TaggedArray, {lax.add_p: add})
```

Then use it. Nothing here is specific to `add`; the same four moves give you any
other operation.

```python
x = TaggedArray(jnp.arange(3.0), "demo")
print(jax.make_jaxpr(quax.quaxify(lambda a: a + a))(x))
# The jaxpr shows `a:tag[3]{demo}`. The text after `=` differs between JAX
# releases, but the type of every variable does not.
y = quax.quaxify(lambda a: a + a)(x)
print(y.leaf)
g = jax.grad(lambda v: unwrap(quax.quaxify(lambda a: a + a)(v).leaf).sum())(x)
print(g.leaf)
print(jax.vmap(quax.quaxify(lambda a: a + a), in_axes=TaggedSpec(), out_axes=TaggedSpec(), axis_size=3)(TaggedArray(jnp.ones((3, 2)), "d")).leaf)
```

<!--- skip: end -->

## What each piece is for

| Piece | Why it exists |
|---|---|
| `Tagged` | The hijax *value*. A frozen dataclass and **not** a pytree: JAX flattens a pytree to its leaves before it consults the type registry, so a pytree can never carry a hijax type. |
| `_Meta` | Under a trace you hold a tracer of `TaggedTy`, not a `Tagged`; this makes `isinstance` answer yes for both. |
| `TaggedTy` | The hijax *type*. Frozen and hashable, because it is stored in jaxprs, and free of arrays and tracers. `lo_ty`/`lower_val`/`raise_val` say which arrays it is made of. `to_tangent_aval`/`to_ct_aval` say what its tangent and cotangent types are; the two may differ. `vspace_zero`/`vspace_add` are needed when the tangent type is itself a hijax type. |
| `TaggedSpec`, `dec_rank`, `inc_rank`, `leading_axis_spec` | What `jax.vmap` and, through it, `jax.lax.scan` need. `scan` asks the type for its leading-axis spec, so a type without these cannot be a carry. |
| `Wrap`, `Unwrap`, `Add` | One `HiPrim` per operation: `in_avals`, `out_aval` and `params` fix the typing rule; `expand` is the implementation; `jvp`, `vjp_fwd` and `vjp_bwd_retval` are forward and reverse mode; `batch` is `vmap`. |
| `wrap`, `unwrap`, `add` | Build a primitive from the argument *types* and apply it at once. This is the idiom: calling `Tagged(...)` under a trace would hide a tracer inside a constant. |
| `TaggedArray` | The `quax.Value`: one `Tagged` leaf, and `register_rules` to route `lax.add_p` to `add`. |

## Rules that bite

- A batch rule is called even when nothing is batched, and must return the
  output spec (or `None`).
- An unbatched operand next to a batched one needs a leading axis added by hand.
  A *scalar* operand also has to be broadcast to its peers' per-example shape:
  see `_align_ranks` in `quax.examples.hijax`.
- `register_rules` forwards a primitive's parameters only to keyword-only
  arguments of your function. Adapt with a lambda when they do not line up.
- A residual returned from `vjp_fwd` must be a JAX value. Read statics such as a
  tag from `self.in_avals` instead.
- Give the type `ndim`, `mat` and `vma` (as above) if it is to be a `scan` carry
  under `jit` or `grad` on JAX below 0.11.1.
