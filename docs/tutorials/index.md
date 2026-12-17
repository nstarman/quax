# Tutorials

Lessons for someone new to Quax. Work through them in order; each assumes only
the ones before it.

If you already use Quax and have a specific problem, the
[how-to guides](../how-to/index.md) are the better place.

The terms these pages use are defined in the
[glossary](../reference/glossary.md).

1. [Use a Quax type](use-a-quax-type.md). Run an unmodified JAX function on
   arrays that carry physical units, catch a units error inside it, and
   differentiate through it.
2. [Custom rules](custom_rules.md). Write a units type of your own, with
   `aval`, `materialise`, and a rule per operation.
3. [Default rules](default_rules.md). Give a type one rule that covers every
   operation, and use it to change only the backward pass.
4. [Redispatching](redispatch.md). Write rules that work with Quax types
   written by someone else.
