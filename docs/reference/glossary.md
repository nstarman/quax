# Glossary

The terms the rest of these docs use, each with a link to the page that covers it
in full.

`ArrayValue`
:   The `Value` subclass for types that stand in for a single array, which is
    what most Quax types are. See [`quax.ArrayValue`][].

`aval`
:   What JAX sees of a `Value`: its shape and dtype, and nothing else. A `Value`
    returns it from `aval()`, which must give the same result every time for
    the same instance. See [Implementing `aval()`](api/quax.md#implementing-aval).

boundary
:   Where a `Value` enters a quaxified function: as an argument to the function
    that `quaxify` returns. Only values that cross it are traced by Quax. One
    built inside the function is a plain Python object to JAX, and fails as soon
    as it is passed to a JAX function or operator. See
    [Programs bottom out in primitives](../explanation/how-quaxify-works.md#programs-bottom-out-in-primitives),
    and [the error it raises](errors.md#errors-from-jax-and-plum).

`default`
:   An optional static method on a `Value`: a catch-all for primitives that have
    no registered rule. See
    [The three methods](../explanation/how-quaxify-works.md#the-three-methods).

hijax
:   JAX's own extension API for custom types. A hijax type has only the
    operations written for it, where a Quax type runs existing code. See
    [Quax and hijax](../explanation/hijax.md).

`HiValue`
:   A `Value` that holds one hijax value as its single leaf, from
    `quax.experimental.hijax`. See
    [How to build a hijax value](../how-to/build-a-hijax-value.md).

`materialise`
:   How a `Value` becomes a plain JAX array, when no rule or `default` handles a
    primitive. A type that would lose its metadata can raise instead. See
    [The three methods](../explanation/how-quaxify-works.md#the-three-methods)
    and [Sharp bits](../explanation/sharp-bits.md#a-type-that-refuses-to-materialise-stops-there).

precedence
:   A number passed to [`quax.register`][]. When two rules match a call equally
    well, the higher precedence wins. See
    [How to resolve an ambiguous rule](../how-to/resolve-an-ambiguous-rule.md).

primitive
:   One of the operations every JAX program decomposes into, such as
    `lax.mul_p` or `lax.reduce_sum_p`. Quax works at this level. See
    [Programs bottom out in primitives](../explanation/how-quaxify-works.md#programs-bottom-out-in-primitives).

`quaxify`
:   The JAX transform that runs a function with `Value`s in place of arrays. It
    reinterprets each primitive according to the types of its operands. See
    [How quaxify works](../explanation/how-quaxify-works.md).

rule
:   A function registered with [`quax.register`][] for a primitive and a
    combination of operand types. Quax picks the rule by multiple dispatch on
    those types. See
    [What it does instead](../explanation/how-quaxify-works.md#what-it-does-instead).

`unwrap=`
:   An argument to [`quax.register`][] naming a `Value` class, such as a
    `HiValue` subclass. The rule then receives each operand's leaf rather than
    the value, and a hijax result is wrapped back up. See [How to build a hijax value](../how-to/build-a-hijax-value.md).

`Value`
:   The base class of every Quax type: an Equinox module that says what JAX sees
    (`aval`) and how to become a plain array (`materialise`). See
    [`quax.Value`][].
