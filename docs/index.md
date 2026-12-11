# Quax

JAX + multiple dispatch + custom array-ish objects.

Wrap an existing JAX function in `quax.quaxify`, pass in your own array-ish
objects, and the function runs on them unchanged: a LoRA matmul `(W + AB)v` is
rewritten into the cheaper `Wv + ABv`, units are checked as they flow through a
solver, a symbolic zero skips the work it stands for.

```
pip install quax
```

## Where to start

- **I want to know what this is and whether it fits.**
  [What Quax does](start/what-it-does.md), then
  [Is Quax right for you?](start/is-it-right.md)
- **I want to see it run.** [Quickstart](start/quickstart.md) adds LoRA to a
  linear layer in a few lines.
- **I want to learn the basics.** The [tutorials](tutorials/index.md) start
  with using an existing Quax type, then teach you to write your own.
- **I need to get something done.** The [how-to guides](how-to/index.md) solve
  specific problems, for people already using Quax.
- **I need to look something up.** The [reference](reference/index.md) has the
  API, the example libraries, and the error messages Quax prints.
- **I want to understand how it works.** The [explanation](explanation/index.md)
  pages cover the dispatch model, autodiff, control flow, and where Quax stops
  being transparent.

## See also: other libraries in the JAX ecosystem

**Always useful**  
[Equinox](https://github.com/patrick-kidger/equinox): neural networks and everything not already in core JAX!  
[jaxtyping](https://github.com/patrick-kidger/jaxtyping): type annotations for shape/dtype of arrays.  

**Deep learning**  
[Optax](https://github.com/deepmind/optax): first-order gradient (SGD, Adam, ...) optimisers.  
[Orbax](https://github.com/google/orbax): checkpointing (async/multi-host/multi-device).  
[Levanter](https://github.com/stanford-crfm/levanter): scalable+reliable training of foundation models (e.g. LLMs).  

**Scientific computing**  
[Diffrax](https://github.com/patrick-kidger/diffrax): numerical differential equation solvers.  
[Optimistix](https://github.com/patrick-kidger/optimistix): root finding, minimisation, fixed points, and least squares.  
[Lineax](https://github.com/patrick-kidger/lineax): linear solvers.  
[BlackJAX](https://github.com/blackjax-devs/blackjax): probabilistic+Bayesian sampling.  
[sympy2jax](https://github.com/patrick-kidger/sympy2jax): SymPy<->JAX conversion; train symbolic expressions via gradient descent.  
[PySR](https://github.com/milesCranmer/PySR): symbolic regression. (Non-JAX honourable mention!)  

**Built on Quax**  
[Quaxed](https://github.com/GalacticDynamics/quaxed): a namespace of already-wrapped `quaxify(jnp.foo)` operations.  
[unxt](https://github.com/GalacticDynamics/unxt): Unitful Quantities.

**Awesome JAX**  
[Awesome JAX](https://github.com/n2cholas/awesome-jax): a longer list of other JAX projects.  
