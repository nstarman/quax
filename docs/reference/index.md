# Reference

Facts to look up while working: the API, the example libraries, and the messages
Quax prints. To learn Quax, start with the [tutorials](../tutorials/index.md);
for why it behaves as it does, see the [explanation](../explanation/index.md).

## API

- [`quax`](api/quax.md): `quaxify`, `register`, `Value` and `ArrayValue`.
- [`quax.experimental`](api/experimental.md): `quax.experimental.hijax`, for
  building a `Value` around a hijax type.

## Example libraries

- [Example libraries](examples.md): every module in `quax.examples`.
- [`quax.examples.lora`](api/lora.md)
- [`quax.examples.unitful`](api/unitful.md)
- [`quax.examples.hijax`](api/hijax.md)

## Messages and limits

- [Errors and warnings](errors.md): what Quax raises, keyed by the message.
- [What does not work with a hijax value](hijax-limits.md): limits, tested JAX
  versions and the stability promise of `quax.experimental`.

## Not yet written

- **A glossary.** Value, rule, primitive, materialise and the `quaxify` boundary
  are defined in prose across the explanation pages, not in one place.
