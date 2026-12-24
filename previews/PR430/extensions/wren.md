# Wren extension

`ComposableTuringIDModelsWrenExt` is loaded automatically when Wren is available alongside ComposableTuringIDModels.

## Scope

[Wren](https://juliabayes.org/Wren.jl) is a probabilistic programming language with its own samplers and optimisers. The extension lets them take an [`IDProblem`](/lib/public#ComposableTuringIDModels.IDProblem), which is a model together with its data. The model is built as usual, and nothing in it changes.

Take a renewal model of daily cases, where `y` is a vector of counts:

```julia
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk

model = IDModel(
    Renewal(; generation_time = [0.2, 0.5, 0.3],
        rt = LatentSeries(RandomWalk()), initialisation = Normal(3, 0.5)),
    NegativeBinomialError())
problem = IDProblem(model, y)
```

With Turing it is fitted as

```julia
using Turing

chain = sample(as_turing_model(problem), NUTS(), MCMCThreads(), 1000, 4)
```

and with Wren as

```julia
using Wren, Enzyme

chain = nuts(problem, 1000, 4)
```

The draws have the names they have in a chain from Turing, so [`forecast`](/lib/public#ComposableTimeSeries.forecast), `returned` and `predict` take the chain too. Each chain starts from a draw from the prior of the model. Every keyword of Wren's `nuts` can be used, such as `adtype` for the automatic differentiation backend. The default is Enzyme in reverse mode with runtime activity, which these models need.

`MAP` and `MLE` find the posterior mode and the maximum likelihood estimate, with an Optimization.jl solver.

```julia
using OptimizationOptimJL

fit = MAP(problem, LBFGS())
parameters(fit)
```

Wren and Turing need different versions of FlexiChains, so each needs an environment without the other. The code on this page is not run when the documentation is built, for the same reason.

## Public API

The extension adds methods to `Wren.nuts`, `Wren.MAP` and `Wren.MLE` for an [`IDProblem`](/lib/public#ComposableTuringIDModels.IDProblem). It adds no functions of its own.
