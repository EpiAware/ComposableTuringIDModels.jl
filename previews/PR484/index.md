# ComposableTuringIDModels.jl

_A toolkit for composable probabilistic infectious disease modelling in Julia._
>
> **Early-stage software.** ComposableTuringIDModels is under active development and breaking changes should be expected. Pin the version you use and check the release notes when updating.
>

## Why ComposableTuringIDModels?
- Assemble an epidemic model from interchangeable latent, infection, and observation parts instead of writing one monolithic model.

- Swap a single latent process, infection mechanism, or observation modifier on its own to test how each assumption shapes your conclusions.

- Turn every component into a [Turing](https://turinglang.org) / [DynamicPPL](https://github.com/TuringLang/DynamicPPL.jl) model through `as_turing_model`, so parts nest as submodels and work with NUTS and prior simulation.

- Generate synthetic data from any composed model, then fit the same model to real observations.

- Combine built-in random walks, AR/MA/ARIMA processes, renewal, exponential-growth, and ODE infection models with reporting delays, ascertainment, aggregation, and count or continuous error families.

## Getting started

You assemble a model from parts, and `ComposableTuringIDModels` turns the assembly into a single Turing model you can simulate from and fit. Each part is itself a model, joined through the generic `as_turing_model` constructor.

Compose a model: an ARIMA-style latent process (a differenced AR) folded into a direct-infections process, observed with Poisson error.

```julia
using ComposableTuringIDModels, Distributions, Turing
model = IDModel(
    DirectInfections(;
        Z = DiffLatentModel(; model = AR(), init = [Normal(), Normal()]),
        initialisation = Normal()),
    PoissonError())
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: DiffLatentModel
│     └─ model: AR
│        └─ ϵ_t: HierarchicalNormal
└─ observation: PoissonError
```

Build a Turing model; `missing` observations simulate from the prior.

```julia
n = 30
prior_model = as_turing_model(model, missing, n)
```

```ansi
DynamicPPL.Model{typeof(ComposableTuringIDModels._as_turing_model_idmodel), (:model, :y_t, :n), (), (:y_t,), Tuple{IDModel{DirectInfections{DiffLatentModel{AR{Distributions.Truncated{Distributions.Normal{Float64}, Distributions.Continuous, Float64, Float64, Float64}, Distributions.Normal{Float64}, Int64, HierarchicalNormal{Float64, Distributions.Truncated{Distributions.Normal{Float64}, Distributions.Continuous, Float64, Float64, Float64}}, typeof(identity)}, Vector{Distributions.Normal{Float64}}}, typeof(exp), Distributions.Normal{Float64}}, PoissonError}, Missing, Int64}, Tuple{}, DynamicPPL.DefaultContext, false}(ComposableTuringIDModels._as_turing_model_idmodel, (model = IDModel, y_t = missing, n = 30), NamedTuple(), DynamicPPL.DefaultContext())
```

Sample from the prior and inspect the generated quantities.

```julia
draw = rand(prior_model)
(; generated_y_t, I_t, Z_t) = prior_model()
```

```ansi
(generated_y_t = Union{Missing, Int64}[0, 0, 0, 0, 0, 0, 0, 0, 0, 0  …  0, 0, 0, 0, 0, 0, 0, 0, 0, 0], expected_y_t = [0.5595455879821399, 0.4105114799926355, 0.05932128614493847, 0.008001640146402592, 0.0010826977775013787, 0.00014917986758745033, 2.0397867688841047e-5, 2.728803866696677e-6, 3.4425516364077547e-7, 4.379452632072951e-8  …  2.519829612377786e-18, 3.008390697580937e-19, 3.833746521275033e-20, 5.249036269627949e-21, 7.566587025157405e-22, 1.1418216899107772e-22, 1.6169020472924448e-23, 2.335091627114612e-24, 3.3896733318275467e-25, 4.6481733592297877e-26], I_t = [0.5595455879821399, 0.4105114799926355, 0.05932128614493847, 0.008001640146402592, 0.0010826977775013787, 0.00014917986758745033, 2.0397867688841047e-5, 2.728803866696677e-6, 3.4425516364077547e-7, 4.379452632072951e-8  …  2.519829612377786e-18, 3.008390697580937e-19, 3.833746521275033e-20, 5.249036269627949e-21, 7.566587025157405e-22, 1.1418216899107772e-22, 1.6169020472924448e-23, 2.335091627114612e-24, 3.3896733318275467e-25, 4.6481733592297877e-26], Z_t = [-0.4114856477869193, -0.7212067577016812, -2.6556424535734164, -4.658964113113655, -6.659154783485078, -8.641213188138508, -10.630935560732338, -12.642502561946014, -14.712738072865722, -16.77461237031805  …  -40.35319576188952, -42.47856685616817, -44.538714703928136, -46.52709783391025, -48.46398530851304, -50.35510245835625, -52.3098005100148, -54.24484647387012, -56.17474914349298, -58.16159347449264])
```

Condition on data and run inference.

```julia
using StatsBase
posterior_model = as_turing_model(model, generated_y_t, n)
chain = sample(posterior_model, NUTS(), 1_000)
summarystats(chain)
```

```ansi
[90m╭─[39m[0m[1mFlexiSummary (9 statistics)[22m[90m ─────────────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [37m  iter    collapsed[39m                                                          [90m│[39m
[90m│[39m [37m  chain   collapsed[39m                                                          [90m│[39m
[90m│[39m [38;5;209m↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95][39m          [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (34)[22m[90m ── AbstractPPL.VarName[39m                                       [90m│[39m
[90m│[39m  [32mFloat64[39m  init[1], init[2], diff.init, diff.damp, diff.ρ, diff.std           [90m│[39m
[90m│[39m           diff.ϵ_t[1], diff.ϵ_t[2], …, diff.ϵ_t[22], diff.ϵ_t[23]            [90m│[39m
[90m│[39m           diff.ϵ_t[24], diff.ϵ_t[25], diff.ϵ_t[26], diff.ϵ_t[27]             [90m│[39m
[90m│[39m           init_incidence                                                     [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std     …  rhat    q5       q50      q95             [90m│[39m
[90m│[39m  init[1]       1.5929   0.0001     1.4783  1.5928   1.5929   1.5930          [90m│[39m
[90m│[39m  init[2]       -1.1293  0.0001     1.4462  -1.1294  -1.1293  -1.1292         [90m│[39m
[90m│[39m  diff.init     -1.7444  0.0000     1.1302  -1.7445  -1.7444  -1.7444         [90m│[39m
[90m│[39m  diff.damp     0.2068   0.0000     1.9496  0.2068   0.2068   0.2068          [90m│[39m
[90m│[39m  diff.ρ        0.2068   0.0000  …  1.9496  0.2068   0.2068   0.2068          [90m│[39m
[90m│[39m  diff.std      0.1675   0.0010     1.3569  0.1663   0.1673   0.1699          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   0.8159   0.0000     1.0311  0.8158   0.8158   0.8159          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   1.2253   0.0001     1.3762  1.2251   1.2253   1.2254          [90m│[39m
[90m│[39m  diff.ϵ_t[3]   0.7485   0.0001     1.7471  0.7483   0.7485   0.7485          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  1.2874   0.0001     2.1162  1.2873   1.2875   1.2875          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  -0.8963  0.0000     1.3014  -0.8964  -0.8963  -0.8963         [90m│[39m
[90m│[39m  diff.ϵ_t[22]  0.1521   0.0001     1.4034  0.1520   0.1521   0.1522          [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -0.2262  0.0001     1.8678  -0.2264  -0.2262  -0.2260         [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -1.8707  0.0001  …  1.2219  -1.8708  -1.8708  -1.8706         [90m│[39m
[90m│[39m  diff.ϵ_t[25]  0.3982   0.0000     1.0132  0.3982   0.3982   0.3983          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  0.8732   0.0000     1.0118  0.8731   0.8732   0.8733          [90m│[39m
[90m│[39m  diff.ϵ_t[27]  -0.3808  0.0001     2.0739  -0.3810  -0.3808  -0.3807         [90m│[39m
[90m│[39m  init_incide…  -1.3481  0.0001     1.8277  -1.3482  -1.3481  -1.3479         [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

## Swap a part

Because every part is interchangeable, the same swap-in/swap-out pattern applies throughout. Replace `PoissonError()` with `NegativeBinomialError()`, wrap the observation in a `LatentDelay`, or change the latent process — without touching the rest of the model.

Same infection process, two observation assumptions.

```julia
latent = DiffLatentModel(; model = AR(), init = [Normal(), Normal()])
infections = DirectInfections(; Z = latent, initialisation = Normal())

poisson_model = IDModel(infections, PoissonError())
negbin_model = IDModel(infections, NegativeBinomialError())
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: DiffLatentModel
│     └─ model: AR
│        └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

That is the point: you compare modelling assumptions by swapping parts, not by rewriting models.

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

If you use ComposableTuringIDModels in your work, please cite it. Citation metadata lives in [`CITATION.cff`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/CITATION.cff), which GitHub renders as a "Cite this repository" button on the repository page.

## Code of conduct

Please note that the ComposableTuringIDModels project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.

## License

Apache License 2.0. See [`LICENSE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/LICENSE) and [`NOTICE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/NOTICE).
