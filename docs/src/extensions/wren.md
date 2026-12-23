# [Wren extension](@id extension-wren)

`ComposableTuringIDModelsWrenExt` is loaded automatically when Wren is available alongside ComposableTuringIDModels.

## Scope

[Wren](https://juliabayes.org/Wren.jl) is a probabilistic programming language with its own samplers and optimisers.
The extension lets them take an [`IDProblem`](@ref), which is a model together with its data.
The model is built as usual, and nothing in it changes.

```julia
using ComposableTuringIDModels, Wren, Enzyme

problem = IDProblem(model, y)
chain = nuts(problem, 1000, 4)
```

The draws have the names they have in a chain from Turing, so [`forecast`](@ref ComposableTuringIDModels.forecast), `returned` and `predict` take the chain too.
Each chain starts from a draw from the prior of the model.
Every keyword of Wren's `nuts` can be used, such as `adtype` for the automatic differentiation backend.

`MAP` and `MLE` find the posterior mode and the maximum likelihood estimate, with an Optimization.jl solver.

```julia
using OptimizationOptimJL

fit = MAP(problem, LBFGS())
parameters(fit)
```

Wren and Turing need different versions of FlexiChains, so use an environment that does not have Turing.

## Public API

The extension adds methods to `Wren.nuts`, `Wren.MAP` and `Wren.MLE` for an [`IDProblem`](@ref).
It adds no functions of its own.
