# Example libraries

`quax.examples` ships working Quax types. Three have their own API pages; the
rest are documented only by their source, which is meant to be read as a
starting point for a library of your own. They are not officially supported
libraries.

| Module | What it provides | Documentation |
|---|---|---|
| `quax.examples.lora` | LoRA weight matrices, and `loraify` for Equinox models | [API](api/lora.md) |
| `quax.examples.unitful` | arrays with physical units | [API](api/unitful.md) |
| `quax.examples.hijax` | arrays with physical units whose cotangent carries the inverse units, built on hijax | [API](api/hijax.md) |
| `quax.examples.named` | arrays with named axes | [source](https://github.com/nstarman/quax/tree/main/src/quax/examples/named) |
| `quax.examples.prng` | PRNG keys as array-ish values, instead of the special-cased `jax.random.key` | [source](https://github.com/nstarman/quax/tree/main/src/quax/examples/prng) |
| `quax.examples.sparse` | sparse arrays as array-ish values, instead of `jax.experimental.sparse` | [source](https://github.com/nstarman/quax/tree/main/src/quax/examples/sparse) |
| `quax.examples.structured_matrices` | a tridiagonal matrix with an efficient matmul | [source](https://github.com/nstarman/quax/tree/main/src/quax/examples/structured_matrices) |
| `quax.examples.zero` | symbolic zeros: `a + zero` returns `a` while tracing, and `zero[:5]` is a zero of a different shape | [source](https://github.com/nstarman/quax/tree/main/src/quax/examples/zero) |
