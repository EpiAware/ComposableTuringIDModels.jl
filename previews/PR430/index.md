# ComposableTuringIDModels.jl

Build infectious disease models from interchangeable parts, and simulate or fit them.

## Why ComposableTuringIDModels?
- Assemble an epidemic model from interchangeable latent, infection, and observation parts instead of writing one monolithic model.

- Swap a single latent process, infection mechanism, or observation modifier on its own to test how each assumption shapes your conclusions.

- Turn every component into a [Turing](https://turinglang.org) / [DynamicPPL](https://github.com/TuringLang/DynamicPPL.jl) model through `as_turing_model`, so parts nest as submodels and work with NUTS and prior simulation.

- Generate synthetic data from any composed model, then fit the same model to real observations.

- Combine built-in random walks, AR/MA/ARIMA processes, renewal, exponential-growth, and ODE infection models with reporting delays, ascertainment, aggregation, and count or continuous error families.

## Getting started

Estimate the reproduction number from daily case counts.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing
using ComposableTuringIDModels: Renewal

cases = [
    2, 1, 3, 4, 3, 5, 8, 6, 9, 12, 14, 15, 21, 24, 28,
    30, 33, 38, 36, 39, 37, 35, 36, 31, 29, 26, 25, 20, 19, 16,
]
model = IDModel(
    Renewal(; generation_time = Gamma(6.5, 0.62)), NegativeBinomialError()
)
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(RandomWalk)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

```
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(RandomWalk)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

A model has two parts. The infection part is a renewal process whose log reproduction number follows a random walk, unless you give it another process. The observation part says how cases vary around infections.

`as_turing_model` joins the model to the data and gives a Turing model, which Turing samples.

```julia
posterior = as_turing_model(model, cases)
chain = sample(Xoshiro(1), posterior, NUTS(0.95), 500; progress = false)
```

```ansi
[90m╭─[39m[0m[1mFlexiChain (500 iterations, 1 chain)[22m[90m ────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [38;5;209m↓ iter  = 251:750[39m                                                            [90m│[39m
[90m│[39m [38;5;32m→ chain = 1:1[39m                                                                [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (5)[22m[90m ── AbstractPPL.VarName[39m                                        [90m│[39m
[90m│[39m  [32mFloat64        [39m  init, std, init_incidence, cluster_factor                  [90m│[39m
[90m│[39m  [32mVector{Float64}[39m  ϵ_t [37m(29,)[39m                                                  [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mInt64  [39m  n_steps, tree_depth                                                [90m│[39m
[90m│[39m  [32mBool   [39m  is_accept, numerical_error                                         [90m│[39m
[90m│[39m  [32mFloat64[39m  acceptance_rate, log_density, hamiltonian_energy                   [90m│[39m
[90m│[39m           hamiltonian_energy_error, max_hamiltonian_energy_error, step_size  [90m│[39m
[90m│[39m           nom_step_size, logprior, loglikelihood, logjoint                   [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

`returned` gives the quantities behind each posterior draw, including `Rt`. The line is the posterior median and the band is the 95% interval.

```julia
using AlgebraOfGraphics, CairoMakie

Rt = stack(draw -> draw.Rt, vec(returned(posterior, chain)))
bands = mapslices(r -> quantile(r, [0.025, 0.5, 0.975]), Rt; dims = 2)
path = (
    day = 1:30, median = bands[:, 2],
    lower = bands[:, 1], upper = bands[:, 3],
)
draw(
    data(path) * (
        mapping(:day, :lower, :upper) * visual(Band; alpha = 0.3) +
            mapping(:day, :median) * visual(Lines)
    );
    axis = (xlabel = "Day", ylabel = "Rt")
)
```

![](pzbazjk.png){width=600px height=450px}

`Rt` falls through the outbreak and drops below 1 after cases peak.

## Swap a part

Each part can be changed without touching the other. Here reports arrive after a delay, and the counts are Poisson.

```julia
delayed = IDModel(
    model.infection_model, LatentDelay(PoissonError(), LogNormal(1.0, 0.4))
)
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(RandomWalk)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: LatentDelay
   └─ model: PoissonError
```

```
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(RandomWalk)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: LatentDelay
   └─ model: PoissonError
```

## Related packages
- [ComposableRecurrences.jl](https://composablerecurrences.epiaware.org/) runs the renewal, latent and delay recursions that the infection and observation models are built on.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/) supplies the primary and interval censoring behind the discretised delay distributions.

- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/) modifies the behaviour of the underlying Distributions.jl distributions.

- [ReparameterisedDistributions.jl](https://reparameteriseddistributions.epiaware.org/) switches distributions between parameterisations, so a prior can be stated in whichever one is natural.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/) lowers a distribution onto a backend-agnostic dynamical-systems representation, so a delay distribution and a compartmental model become two views of one thing.

- [Turing.jl](https://turinglang.org/) is the probabilistic programming backend every model here compiles down to.

## Where to learn more
- New here? Start with the [Overview](https://composableturingidmodels.epiaware.org/dev/explanation/overview) and the [Composable design](https://composableturingidmodels.epiaware.org/dev/explanation/design) page.

- Want worked examples? See the [tutorials](https://composableturingidmodels.epiaware.org/dev/tutorials), which fit complete models to real surveillance data.

- Want the full interface? Browse the [Public API](https://composableturingidmodels.epiaware.org/dev/lib/public).

- Want to see the code or report a problem? Check the [GitHub repository](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Adapted from

The modelling code in this package is **ported and adapted** from the open-source, Apache-2.0 licensed `EpiAware` package ([CDCgov/Rt-without-renewal](https://github.com/CDCgov/Rt-without-renewal), ported from the fork [seabbs/Rt-without-renewal](https://github.com/seabbs/Rt-without-renewal)). ComposableTuringIDModels is a modified, derived work: it has been renamed, re-architected around the generic `as_turing_model` constructor, and upgraded to build against the latest Turing.jl. See [`NOTICE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/NOTICE) for attribution and [`LICENSE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/LICENSE) for the Apache-2.0 terms. The commit history is the record of what changed.

## Part of the EpiAware ecosystem

ComposableTuringIDModels is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling. See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableTuringIDModels.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableTuringIDModels in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Code of conduct

Please note that the ComposableTuringIDModels project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.

## License

Apache License 2.0. See [`LICENSE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/LICENSE) and [`NOTICE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/NOTICE).
