# ComposableTuringIDModels.jl

_A toolkit for composable probabilistic infectious disease modelling in Julia._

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
(generated_y_t = Union{Missing, Int64}[1, 0, 1, 2, 3, 0, 0, 5, 3, 7  …  12, 20, 32, 38, 39, 56, 62, 71, 74, 86], expected_y_t = [0.8545241139286575, 1.4076829815909437, 1.5914204717417841, 1.7577565804197617, 1.930623883228081, 2.103667409402841, 2.3144089658529112, 2.5814126583357906, 2.9012789072849854, 3.314441945993394  …  17.94892628336171, 21.421073573274935, 26.393622155637374, 31.830096574207655, 38.128722850758386, 45.61048848410862, 52.8891761071996, 62.41086316311539, 72.78605665909969, 84.67842239104372], I_t = [0.8545241139286575, 1.4076829815909437, 1.5914204717417841, 1.7577565804197617, 1.930623883228081, 2.103667409402841, 2.3144089658529112, 2.5814126583357906, 2.9012789072849854, 3.314441945993394  …  17.94892628336171, 21.421073573274935, 26.393622155637374, 31.830096574207655, 38.128722850758386, 45.61048848410862, 52.8891761071996, 62.41086316311539, 72.78605665909969, 84.67842239104372], Z_t = [-0.493553511857007, 0.0056021223040096935, 0.12828404090052503, 0.2276953707903676, 0.32150025127901083, 0.4073392520408031, 0.5028113936543996, 0.6119938361171694, 0.7288086873309111, 0.861946312422713  …  2.5511873411017087, 2.728032228937295, 2.9367794409916215, 3.1240693203912917, 3.3046249237441963, 3.483794745727818, 3.631855752518214, 3.7973963944155606, 3.951181452490016, 4.102517860889813])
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
[90m│[39m  init[1]       -0.0356  0.6116     1.0017  -1.0910  -0.0046  0.9796          [90m│[39m
[90m│[39m  init[2]       0.0504   0.7272     0.9997  -1.1660  0.0684   1.2743          [90m│[39m
[90m│[39m  diff.init     0.1556   0.5129     1.0007  -0.6835  0.1541   0.9993          [90m│[39m
[90m│[39m  diff.damp     0.0376   0.0282     1.0129  0.0030   0.0321   0.0941          [90m│[39m
[90m│[39m  diff.ρ        0.0376   0.0282  …  1.0129  0.0030   0.0321   0.0941          [90m│[39m
[90m│[39m  diff.std      0.0399   0.0292     0.9992  0.0019   0.0359   0.0935          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   -0.0567  0.9645     1.0010  -1.6069  -0.0487  1.5879          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   -0.0733  1.0144     0.9992  -1.7696  -0.0393  1.5848          [90m│[39m
[90m│[39m  diff.ϵ_t[3]   -0.0064  1.0653     1.0010  -1.7286  -0.0154  1.7551          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  -0.0692  0.9212     1.0027  -1.6088  -0.0511  1.4008          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  -0.2706  0.9787     1.0176  -1.9218  -0.2817  1.3499          [90m│[39m
[90m│[39m  diff.ϵ_t[22]  -0.3113  0.9392     1.0041  -1.8643  -0.3019  1.2071          [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -0.3128  0.9049     1.0017  -1.8357  -0.3224  1.1626          [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -0.3638  0.9276  …  1.0035  -1.8551  -0.3613  1.1457          [90m│[39m
[90m│[39m  diff.ϵ_t[25]  -0.3490  0.9055     1.0015  -1.8284  -0.3541  1.1057          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  -0.2748  0.9332     0.9998  -1.8998  -0.2806  1.2647          [90m│[39m
[90m│[39m  diff.ϵ_t[27]  -0.0164  0.9634     1.0134  -1.6410  -0.0077  1.5348          [90m│[39m
[90m│[39m  init_incide…  -0.1114  0.8215     1.0079  -1.4890  -0.1242  1.2543          [90m│[39m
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
