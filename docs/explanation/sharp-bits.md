# 🔪 Quax - The Sharp Bits 🔪

Quax runs on existing JAX programs unchanged. These are the places where that
stops being true, what they look like when you hit them, and what to do.

## 🔪 A `Value` went in and a plain array came out

Quax dispatches on **operations**. It sees `lax.mul_p(x, y)` and can pick a rule
for your type. It cannot see an array a library allocates from nothing:

```python
buffer = jnp.zeros((n, *shape))   # no operand for Quax to dispatch on
```

so `buffer` is a plain array. A `Value` written into it comes back out plain,
and the type is gone from that point on.

The `*_like` functions are the same case. `jnp.zeros_like(my_value)` reads a
shape and a dtype off its argument and allocates a fresh array, so your value is
never an operand and there is no rule to find. If you need a zero of your own
type, construct it directly rather than deriving it.

This is why `diffrax.diffeqsolve` returns plain arrays under `quaxify`: it
allocates its `SaveAt` output buffer with `jnp.full` before the solve begins.
The numbers are right, the type is not preserved.

There is no general fix, because there is no general way to reconstruct your
type from an array — Quax cannot invent the units, the sparsity pattern, or the
LoRA factors. If you control the library, allocate from an operation on the
value (`jnp.broadcast_to(y0, ...)`) rather than from its shape.

## 🔪 A branch mismatch materialises instead of failing

The buffer above often surfaces at a `lax.cond`: one branch returns your
`Value`, another returns a slice of the plain buffer, and the two disagree on
structure. `cond_p` needs one output structure, so Quax materialises the branch
outputs — the same fallback that applies to any primitive with no matching rule.

You get a plain array rather than an error. If you would rather know, give your
type a `materialise` that raises.

## 🔪 A type that refuses to materialise stops there

`quax.examples.unitful` does exactly that:

```
ValueError: Refusing to materialise Unitful array.
```

This is the feature, not a bug. A unit-carrying array has no meaningful
dimensionless form, so silently dropping to a plain array would hand you a
number whose units you can no longer check. The error names the boundary where
the information was lost.

If you want a type that survives these boundaries, implement `materialise` to
return the dense array. If you want the boundary flagged, raise.

## 🔪 A gradient carries the primal's metadata, not the derivative's

Differentiate a `Unitful` in metres and the cotangent is in metres, whatever the
derivative is actually measured in. Neither Quax nor a `jax.custom_vjp` rule can
change this — [Autodiff](autodiff.md#metadata-on-a-cotangent-is-the-primals) has
the why. If your metadata should transform under differentiation, track it
yourself.

## 🔪 A loop carry cannot change its metadata

A `Value`'s Python-level metadata — units, a sparsity pattern, anything held in
an `eqx.field(static=True)` — is invisible to JAX's type system. JAX enforces
that a loop carry is type-stable, but it cannot see static metadata, so a body
that *changes* it slips past that check:

```python
def square_thrice(x):
    return lax.fori_loop(0, 3, lambda i, c: c * c, x)

quax.quaxify(square_thrice)(Unitful(jnp.asarray([2.0]), meters))
# TypeError: `lax.scan` carry changed structure ...
```

Squaring three times should give `{m: 8}`, but the units change on every
iteration, so no single carry structure fits the loop. Quax refuses rather than
hand back an array wearing one iteration's units.
[Control flow](control-flow.md#the-loop-carry-constraint) explains how Quax
traces a loop body and why a change of metadata never settles.

Keep loop carries metadata-stable. If the metadata must change, do that outside
the loop, or hoist it into the value itself where JAX can see it — an exponent
stored as a traced array rather than a static field is checked like any other
carry.
