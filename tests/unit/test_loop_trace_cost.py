"""Tracing a loop body must not pretty-print its jaxpr.

`jax.make_jaxpr` names the callable it traces by `str(fn)` when `fn` has no
`__code__`. The `str` of `quaxify(jaxpr_as_fun(jaxpr))` prints the whole jaxpr,
so handing that to `make_jaxpr` costs time proportional to the loop body on
every trace, for a string that is then thrown away.
"""

import jax
import jax._src.core as core
import jax.numpy as jnp
import pytest
from jax import lax

import quax

from .myarray import MyArray


@pytest.fixture
def jaxpr_str_forbidden(monkeypatch):
    # JAX swallows any error from `str(fn)`, so record the calls instead.
    printed: list[None] = []
    original = core.Jaxpr.__str__

    def record(self):
        printed.append(None)
        return original(self)

    monkeypatch.setattr(core.Jaxpr, "__str__", record)
    monkeypatch.setattr(core.Jaxpr, "__repr__", record)
    yield
    assert not printed, "a jaxpr was pretty-printed while tracing"


def test_scan_trace_does_not_print_body(jaxpr_str_forbidden):
    def f(init, xs):
        return lax.scan(lambda c, x: (c + x, c * x), init, xs)

    init = MyArray(jnp.zeros(1))
    xs = MyArray(jnp.ones((4, 1)))
    jax.make_jaxpr(quax.quaxify(f))(init, xs)


def test_while_trace_does_not_print_body(jaxpr_str_forbidden):
    def f(x):
        return lax.while_loop(lambda c: jnp.all(c < 50.0), lambda c: c * 2.0, x)

    jax.make_jaxpr(quax.quaxify(f))(MyArray(jnp.ones(4)))
