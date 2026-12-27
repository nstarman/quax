# Quax — Agent Instructions

Quax provides multiple dispatch in JAX via custom interpreters, enabling custom array-ish objects to work transparently with existing JAX programs.

## Essential Commands

```bash
uv run pytest                # run all tests (doctests included)
uv run pytest tests/unit/    # unit tests only
uv run pytest tests/usage/   # integration/usage tests
uv run zensical serve        # build and serve docs locally (run nbconvert first, see CONTRIBUTING.md)
uv run prek run --all-files     # lint + format (ruff, pyright, taplo)
```

> Always use `uv run` — never bare `python` or `pytest`.

## Architecture

| Module | Role |
|--------|------|
| [_values.py](src/quax/_values.py) | `Value` (base `eqx.Module`; requires `aval()` and `materialise()`), `ArrayValue` (exposes `.shape`, `.dtype`, `.ndim`, `.size`), internal `_DenseArrayValue` |
| [_quaxify.py](src/quax/_quaxify.py) | `quaxify(fn)` and `_Quaxify`; wraps any JAX function to enable quax dispatch |
| [_dispatch.py](src/quax/_dispatch.py) | `register(primitive)`, the plum rule table, and the dispatch cache |
| [_dispatchable.py](src/quax/_dispatchable.py) | `quax.dispatchable`, `DispatchableFunction` and `dispatch_call_p`: whole-function dispatch. The batching rule records inner `vmap`s in `batch_axes`; the JVP and transpose rules bind derived `jvp(f)` / `transpose(jvp(f))` functions so AD under quax follows the rule; the quax rule `dispatch_call_quax` lives in `_primitives.py` |
| [_primitives.py](src/quax/_primitives.py) | Handlers for `jit_p`, `while_p`, `cond_p`, `scan_p`, and their jaxpr caches |
| [_trace.py](src/quax/_trace.py) | `_QuaxTrace`/`_QuaxTracer`; the interpreter that dispatches via plum |
| [_module.py](src/quax/_module.py) | `_FastModuleMeta`; skips equinox per-instance validation on hot paths |
| [_compat.py](src/quax/_compat.py) | Version flags (`JAX_GE_0_9_2`, etc.) for JAX API differences, and `hi_aval` for recognising a hijax value |
| [experimental/hijax.py](src/quax/experimental/hijax.py) | `HiValue`, used with `quax.register(..., unwrap=...)`: build a `quax.Value` around a `jax.experimental.hijax` type. Resolves the hijax names, which get renamed upstream |

## Using and extending quax

The user-facing material — the dispatch resolution ladder, creating a custom
`ArrayValue`, writing and disambiguating rules, boundary behaviour, choosing
between quax, `jax.experimental.hijax` and the two combined, and
troubleshooting — lives in [skills/quax/SKILL.md](skills/quax/SKILL.md). It is
the single source of truth for that; do not duplicate it here.

Reference implementations: [src/quax/examples/zero/_core.py](src/quax/examples/zero/_core.py)
(minimal) and [src/quax/examples/lora/_core.py](src/quax/examples/lora/_core.py) (advanced).

[src/quax/examples/hijax/](src/quax/examples/hijax/) is the worked
quax-plus-hijax combination. [docs/explanation/hijax.md](docs/explanation/hijax.md) tells a user when to
reach for it; [docs/explanation/why-not-built-on-hijax.md](docs/explanation/why-not-built-on-hijax.md)
records why the two libraries are arranged this way.

## Testing Patterns

| Path | Purpose |
|------|---------|
| [tests/unit/myarray.py](tests/unit/myarray.py) | Shared `MyArray(ArrayValue)` fixture with registered primitives |
| [tests/conftest.py](tests/conftest.py) | `getkey` fixture via `eqxi.GetKey()` |
| `tests/unit/test_numpy/` | Parametrized `jnp.*` tests (separate files for `MyArray` vs plain JAX arrays) |
| `tests/unit/test_lax/` | Same for `lax` primitives |
| `tests/usage/` | Integration tests for each `quax.examples` type |

Tests use `(func_name, args, kw, expect_myarray)` parameter tuples. Common marks: `xfail_quax58`, `mark_todo`, `mark_nomd`.

`pytest` runs with `JAX_CHECK_TRACER_LEAKS=1` and jaxtyping/beartype enabled — type errors surface at test time.

## Key Pitfalls

- **`eqx.field(static=True)` is mandatory** for shapes, dtypes, and bool flags — forget it and JAX will attempt to trace through them.
- **`materialise()` may intentionally raise** — `MyArray.materialise()` (test fixture) and `LoraArray.materialise()` raise on purpose; do not "fix" them.
- **Name every registered rule** — `@quax.register` handlers are named after the primitive and the
  types they dispatch on (`add_unitful_unitful`, `convert_element_type_zero`, `cond_quax`), never
  `def _`. Dispatch ignores the name; tracebacks, plum's ambiguity errors, and profiles do not.
- **Registering a `jax.custom_jvp` mutates it globally** — `quax.register(cjvp)` sets `cjvp.fun` to a `DispatchableFunction` and calls `jax.clear_caches()`. Tests that register one must use a `custom_jvp` private to that test module.
- **`Value.batch_leaves` gates rules under an inner `vmap`** — `dispatch_call_quax` vmaps a rule over values' leaves only when every value argument sets it; otherwise it runs the body. Set it only for one-array-plus-static-data types (`MyArray`, `Unitful`); a multi-leaf type would be silently mis-sliced.
- **`dispatch_call_p` params must be hashable and stable** — `fn` is the `DispatchableFunction` itself, never a per-call lambda, or jit caches miss. No primitive param may be named `key`: on JAX 0.7.2 it collides with an internal cache's argument.
- **`_DenseArrayValue` is internal** — never instantiate or reference it from user code.
- **hijax under `jit` trips the leak checker on JAX 0.10.2 and 0.11.0** — consuming a hi value reports a false `JAX_CHECK_TRACER_LEAKS` failure. A JAX regression, reproducible without quax, fixed in 0.11.1; `tests/usage/test_hijax.py` disables the check on those two versions only, so a recurrence on a fixed version fails the suite.
- **`_compat.py` version gates** — use `typeof` from `_compat` (not `jax.core.get_aval` directly); `_primitives.py` and `_compat.py` carry dual branches for JAX API differences across versions.
- **Tests import across modules** — e.g. `from ..myarray import MyArray`; keep internal test imports relative.
- **Pre-commit Pyright runs only on `src/`** — the pre-commit hook excludes `tests/`, even though `[tool.pyright]` includes it.
- **Doctests are not collected.** No `--doctest-glob`/`--doctest-modules` is set, so examples in `src/` docstrings never run. Markdown examples run through Sybil, wired up in [conftest.py](conftest.py): [README.md](README.md), [skills/quax/SKILL.md](skills/quax/SKILL.md), and the docs pages its `patterns` list (the tutorials, how-to guides, `start/` pages and most explanation pages). A docs page that is not listed, such as `explanation/sharp-bits.md` or the API pages, is not run; verify its examples by hand. Each `python` block is its own test, so a block must be runnable after the blocks above it on the same page.

## Dependencies

Read [pyproject.toml](pyproject.toml) for the full list. Key dependencies include:

- `jax` (core library)
- `equinox` (base class and utilities)
- `plum` (multiple dispatch)
- `pytest` (testing)
- `zensical` (documentation)

## Further Reading

- [.github/skills/code-review/SKILL.md](.github/skills/code-review/SKILL.md) — what to look for when reviewing a quax change (also picked up by GitHub Copilot code review)
- [CONTRIBUTING.md](CONTRIBUTING.md) — setup and workflow
- [src/quax/examples/README.md](src/quax/examples/README.md) — guide for built-in examples
- [docs/](docs/) — full documentation (also served at <https://nstarman.github.io/quax>)

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When `graphify` is installed (`uv tool install graphifyy`) and graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
