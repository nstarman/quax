# Errors and warnings

The messages Quax raises, grouped by exception class and keyed by their text.
Values filled in at run time are shown in angle brackets, as `<primitive>`.
Messages are quoted from the source of `quax` and `quax.experimental.hijax`.

## `TypeError`

`` `<primitive>` carry changed structure: the body was given … and returned … ``
:   **When.** A `lax.while_loop`, `lax.fori_loop` or `lax.scan` runs under
    `quaxify`, and its body returns a carried `quax.Value` whose pytree
    structure, static metadata included, differs from the one it was given.
    `<primitive>` is `` `lax.while_loop` `` or `` `lax.scan` ``; a `fori_loop`
    reports as whichever it lowered to.
    **Cause.** The body changes metadata that JAX cannot see, such as units, so
    no single carry type fits every iteration.
    **Fix.** Keep the carry's metadata the same across iterations, or move the
    change outside the loop. See
    [Sharp bits](../explanation/sharp-bits.md#a-loop-carry-cannot-change-its-metadata).

`` `<primitive>` carry structure did not settle after <retraces> traces of the body ``
:   **When.** A `lax.while_loop` or `lax.scan` body under `quaxify` keeps
    changing which carry entries are `quax.Value`s, pass after pass.
    `<primitive>` is `` `lax.while_loop` `` or `` `lax.scan` ``, and
    `<retraces>` is 3, or more if an entry was lifted with [`quax.lift`][].
    **Cause.** Quax traces the body until the carry's structure stops changing,
    and it did not stop.
    **Fix.** Make the body return the same structure it is given. See
    [Control flow](../explanation/control-flow.md#how-it-works).

`` `<primitive>` carry entry <i> starts as a plain array and the body returns it as a `<cls>`, which has no `quax.lift` rule to convert the plain array with. ``
:   **When.** A `lax.while_loop`, `lax.fori_loop` or `lax.scan` runs under
    `quaxify`, one of its carry entries starts plain, such as `0.0`, and its body
    returns a `quax.Value` there. The gradient of a `scan` inside `quaxify` can
    raise it too, as JAX starts its cotangents from plain zeros.
    **Cause.** The `Value` does not consist of one array of the plain one's shape
    and dtype, so Quax cannot start the loop from it.
    **Fix.** Start the carry as a `Value`, or register a [`quax.lift`][] rule
    for the type.

`` `quax.lift` was asked for a `<cls>` like … and its rule returned … ``
:   **When.** A loop under `quaxify` converts a carry entry that starts plain with
    a rule registered with [`quax.lift`][].
    **Cause.** The rule returned a value whose pytree structure, or an array's
    shape or dtype, differs from those of its `like` argument.
    **Fix.** Build the result from `like`: `jnp.asarray(x, like.<field>.dtype)`
    and `jnp.zeros_like(like.<field>)`, wrapped in `type(like)`.

`` a unitful array's shard_map spec must be a PartitionSpec or a UnitfulArrayPspec, got <spec>. ``
:   **When.** A `quax.examples.hijax` unitful array is given something else as
    its `in_specs` or `out_specs` entry in `jax.shard_map`.
    **Fix.** Pass `P(...)` or `UnitfulArrayPspec(P(...))`.

`` shard_map spec <spec> is too long for a unitful array of rank <n>, … `` / `` shard_map spec <spec> names <axes>, which the mesh does not have. ``
:   **When.** A `quax.examples.hijax` unitful array's `in_specs` or `out_specs`
    entry has more entries than the array (or the `shard_map` output) has
    axes, or names an axis the mesh does not have.
    **Cause.** JAX checks these for a plain `PartitionSpec` only, so the
    example type checks its own specs.
    **Fix.** Give the spec one entry per axis at most, naming only mesh axes.

`` `lax.while_loop` carry changed its number of arrays inside the body, so it cannot be bound against the initial carry. ``
:   **When.** After the carry structure settles, it flattens to a different number
    of arrays than the initial carry.
    **Cause.** A `quax.Value` in the carry was replaced by one with more or fewer
    array fields.
    **Fix.** Give the initial carry the structure the body produces.

`` `lax.cond` branches returned different pytrees, and still disagreed after materialising every `quax.Value` ``
:   **When.** The branches of a `lax.cond` under `quaxify` return outputs of
    different structure.
    **Cause.** Quax retries with every `quax.Value` turned into a plain array, and
    the branches still disagree, so the difference is not a `Value` at all.
    **Fix.** Make every branch return the same pytree. See
    [Sharp bits](../explanation/sharp-bits.md#a-branch-mismatch-materialises-instead-of-failing).

`Multiple array-ish types <types> are specifying default process rules.`
:   **When.** A primitive has no registered rule for its operands, and more than
    one operand's type overrides [`quax.Value.default`][].
    **Cause.** Quax cannot choose between two default rules.
    **Fix.** Register a rule for that primitive and that combination of types with
    [`quax.register`][].

`Primitive <primitive> got an operand of type '<type>' that is neither a quax.Value nor array-like; quax has no rule for it.`
:   **When.** A primitive under `quaxify` receives an operand that is neither a
    `quax.Value` nor array-like, such as a string or `None` passed to an operator.
    **Cause.** No rule matched, and the fallback can only handle arrays.
    **Fix.** Pass an array or a `quax.Value`. An operator method that sees this
    error can catch it and return `NotImplemented`.

`` <fn> (the unwrapped rule for <primitive>) does not accept the primitive parameter(s) <names>. Name them as keyword-only arguments, or take `**kwargs`. ``
:   **When.** A rule registered with `quax.register(<primitive>, unwrap=...)` is
    called with a primitive parameter it does not name, whose value is not `None`.
    **Fix.** Add the parameter to the rule's signature as keyword-only, or accept
    `**kwargs`.

`` `unwrap=<cls>` needs a `<name>` classmethod. ``
:   **When.** `quax.register(..., unwrap=<cls>)` is given a class without
    `unwrap_operands` or `wrap_result`.
    **Fix.** Pass a [`quax.experimental.hijax.HiValue`][] subclass, which has both.

`` cannot read the signature of <fn> (<primitive>), which `unwrap=<cls>` needs to count its operands. … ``
:   **When.** `quax.register(..., unwrap=...)` is given a function whose signature
    Python cannot inspect, such as a builtin.
    **Fix.** Wrap it in a lambda that names the operands, for example
    `lambda x, y, **kw: fn(x, y)`.

`` cannot unwrap operands for <fn> (<primitive>): it takes `*args`, so its number of operands is unknown. … ``
:   **When.** `quax.register(..., unwrap=...)` is given a function that takes
    `*args`.
    **Fix.** Name the operands in a lambda, or write a rule without `unwrap=`.

`custom_vjp bwd rule returned a cotangent that flattens to <n> leaves for an input that flattens to <m>. The cotangent must have the same structure as the primal.`
:   **When.** A `jax.custom_vjp` function is called on a `quax.Value` under
    `quaxify`, and its bwd rule returns a cotangent of a different structure.
    **Cause.** A bwd rule written for plain arrays returned a plain-array
    cotangent for a `Value` input.
    **Fix.** Call the `custom_vjp` function from inside a rule, on the `Value`'s
    leaves. See
    [How to use a custom kernel](../how-to/use-a-custom-kernel.md#sharp-bits).

`The following fields were not initialised during __init__: <names>`
:   **When.** A `quax.Value` subclass with a custom `__init__` returns without
    setting every field.
    **Fix.** Set each named field in `__init__`.

`_DenseArrayValue is internal and final; …`
:   **When.** A class subclasses Quax's internal `_DenseArrayValue`.
    **Fix.** Subclass [`quax.ArrayValue`][] instead.

## `ValueError`

`cannot infer the number of operands of the rule for <primitive>: <fn> takes no positional parameters without defaults. …`
:   **When.** `quax.register(..., unwrap=...)` is given a function with no
    positional parameters that lack a default.
    **Fix.** Name the operands in a lambda, for example
    `lambda x, y, **kw: fn(x, y)`.

`Primals and tangents had the same class, but different flattened results.`
:   **When.** A `jax.custom_jvp` function is called with a `quax.Value` under
    `quaxify`, the quaxified function is differentiated from outside
    (`jax.jvp` or `jax.grad` of it), and the JVP rule returns a primal and a tangent of the same
    `quax.Value` class that flatten to different pytrees: for example a
    `Unitful` primal in metres with a tangent in square metres, since the units
    are a static field.
    **Cause.** JAX pairs each primal leaf with one tangent leaf, so the two must
    have the same structure.
    **Fix.** Make the JVP rule return a tangent with the primal's structure,
    static fields included.

`` Refusing to materialise <type> in `<primitive>`, which would discard what its hijax type carries. Register a rule for `<primitive>`, or override `materialise`. ``
:   **When.** A primitive with no registered rule reaches a
    [`quax.experimental.hijax.HiValue`][] subclass that does not override
    `materialise`.
    **Fix.** Register a rule for `<primitive>` with
    `quax.register(<primitive>, unwrap=<type>)`, or override `materialise`. The
    form without `in <primitive>` comes from calling `materialise` directly.
    See [What does not work with a hijax value](hijax-limits.md#errors-and-the-unsupported).

`Refusing to materialise …` (the example types)
:   **When.** An operation with no rule reaches an example type that refuses to
    become a plain array: `quax.examples.unitful.Unitful` always, and
    `LoraArray`, `NamedArray`, the sparse and the tridiagonal types when
    constructed with `allow_materialise=False`.
    **Cause.** The type would lose its metadata, and raises instead.
    **Fix.** Register a rule for the operation. See
    [Sharp bits](../explanation/sharp-bits.md#a-type-that-refuses-to-materialise-stops-there).

`` shard_map out_specs <spec> require replication over <axes>, but this <type> output varies (or is unreduced) over it. ``
:   **When.** A `quax.examples.hijax` unitful array leaves a `jax.shard_map`
    through an `out_specs` entry that does not name a mesh axis the value
    varies over.
    **Cause.** JAX checks this promise for a plain `PartitionSpec` only, so the
    example type checks it for its own outputs.
    **Fix.** Name the axis in the spec, or reduce over the axis first: inside
    `quaxify`, `jax.lax.psum` keeps the example type's units. On a bare
    `UnitfulArray`, outside `quaxify`, `unwrap` the value, `jax.lax.psum` the
    array and `wrap` it again in its units.

## `ImportError`

`` quax.experimental.hijax needs jax>=<floor> for `jax.experimental.hijax` (found jax==<version>). … ``
:   **When.** `quax.experimental.hijax`, or `quax.examples.hijax`, is imported on
    a JAX whose `jax.experimental.hijax` is missing or lacks a name Quax needs.
    A trailing `Missing: …` lists those names.
    **Fix.** Upgrade JAX. See
    [JAX versions](hijax-limits.md#jax-versions).

## Warnings

`RuntimeWarning: Quax's fast equinox.Module construction is disabled: …`
:   **When.** On import, Quax could not reach the Equinox internals its fast
    `Value` construction uses.
    **Cause.** Usually an Equinox newer than this version of Quax supports.
    Results are unaffected; tracing code with many `Value`s is slower.
    **Fix.** Install an Equinox version this Quax supports, or upgrade Quax.

`` MethodRedefinitionWarning: `<new method>` (`<file>:<line>`) overwrites the earlier definition `<earlier method>` (`<file>:<line>`). ``
:   **When.** `quax.register` was given a rule with the same signature and
    `precedence` as one already registered for the primitive. Plum raises it
    when it next resolves the primitive's rules (usually the first dispatch
    after registering), not at the registration itself. With `unwrap=`, there
    is one warning per operand combination replaced.
    **Cause.** Plum keeps one rule per signature, so the new rule took the
    earlier one's place. Re-running a notebook cell that registers a rule
    warns too.
    **Fix.** If the replacement is intended, ignore or filter the warning.
    Otherwise give one of the rules a different signature, or a higher
    `precedence` so that both stay registered and it wins where both match.

## Errors from JAX and plum

Not raised by Quax, but seen under `quaxify`.

`` AmbiguousLookupError: `<primitive>_dispatcher(...)` is ambiguous. ``
:   **When.** Two registered rules match a call equally well.
    **Fix.** See [How to resolve an ambiguous rule](../how-to/resolve-an-ambiguous-rule.md).

`Error interpreting argument to <primitive> as a JAX value. The problematic value is of type <type> …`
:   **When.** A `quax.Value` that did not cross the
    [`quaxify` boundary](glossary.md), for example one built inside the
    quaxified function, is passed to a `jax.lax` function. A `jnp` function or
    a Python operator raises a different `TypeError` for the same mistake
    (`sin requires ndarray or scalar arguments`, `unsupported operand type(s)`).
    **Fix.** Create the value outside and pass it in as an argument.

`UnexpectedTracerError`
:   **When.** A value created inside a `quaxify` call is used after that call
    returns, for example by appending it to a list from inside the function.
    **Cause.** `quaxify` is a JAX transform, and JAX's rule applies: a traced
    value must not outlive the trace it belongs to.
    **Fix.** Return the value instead of storing it.
