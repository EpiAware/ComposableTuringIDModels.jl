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
(generated_y_t = Union{Missing, BigInt}[15, 58, 579, 7849, 95065, 1107978, 12411044, 137007466, 1584359189, 19669383047  …  218827725200306395414528, 4028177662410771428016128, 76142256771137520850173952, 1485334149155651367976566784, 27776918288913552990827184128, 530379319852203443327219007488, 9481216756247066520625514283008, 174058559392992982262954122543104, 3071352127334004892383777524809728, 55237070274483518983539707932049408], expected_y_t = [8.54909599659479, 45.760081106285774, 617.5935279294306, 7856.015747538383, 95159.53832226229, 1.1073146017117961e6, 1.24092714002716e7, 1.3701121748558354e8, 1.5844356060335405e9, 1.9669276851952442e10  …  2.1882772520045917e23, 4.0281776624126054e24, 7.614225677113321e25, 1.485334149155589e27, 2.77769182889135e28, 5.30379319852205e29, 9.481216756247065e30, 1.74058559392993e32, 3.071352127334005e33, 5.523707027448352e34], I_t = [8.54909599659479, 45.760081106285774, 617.5935279294306, 7856.015747538383, 95159.53832226229, 1.1073146017117961e6, 1.24092714002716e7, 1.3701121748558354e8, 1.5844356060335405e9, 1.9669276851952442e10  …  2.1882772520045917e23, 4.0281776624126054e24, 7.614225677113321e25, 1.485334149155589e27, 2.77769182889135e28, 5.30379319852205e29, 9.481216756247065e30, 1.74058559392993e32, 3.071352127334005e33, 5.523707027448352e34], Z_t = [0.9947352176351764, 2.6723217911664325, 5.2747401909356695, 7.817944526224904, 10.312219784479458, 12.766358036039383, 15.182864116430858, 17.58448303156616, 20.03240376800997, 22.551233376331936  …  52.59148140187417, 55.504265984264784, 58.443555293798546, 61.41434694571681, 64.34291258095634, 67.29229963089908, 70.17577511933615, 73.08585425232073, 75.956335637466, 78.8458520313015])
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
[90m│[39m  [32mFloat64 [39m  n_steps, is_accept, acceptance_rate, log_density                  [90m│[39m
[90m│[39m            hamiltonian_energy, hamiltonian_energy_error                      [90m│[39m
[90m│[39m            max_hamiltonian_energy_error, tree_depth, numerical_error         [90m│[39m
[90m│[39m            step_size, nom_step_size, logprior                                [90m│[39m
[90m│[39m  [32mBigFloat[39m  loglikelihood, logjoint                                           [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std     …  rhat  q5       q50      q95               [90m│[39m
[90m│[39m  init[1]       0.2433   0.0000     NaN   0.2433   0.2433   0.2433            [90m│[39m
[90m│[39m  init[2]       -0.8303  0.0000     NaN   -0.8303  -0.8303  -0.8303           [90m│[39m
[90m│[39m  diff.init     0.3161   0.0000     NaN   0.3161   0.3161   0.3161            [90m│[39m
[90m│[39m  diff.damp     0.8593   0.0000     NaN   0.8593   0.8593   0.8593            [90m│[39m
[90m│[39m  diff.ρ        0.8593   0.0000  …  NaN   0.8593   0.8593   0.8593            [90m│[39m
[90m│[39m  diff.std      1.5229   0.0000     NaN   1.5229   1.5229   1.5229            [90m│[39m
[90m│[39m  diff.ϵ_t[1]   -1.6989  0.0000     NaN   -1.6989  -1.6989  -1.6989           [90m│[39m
[90m│[39m  diff.ϵ_t[2]   0.3841   0.0000     NaN   0.3841   0.3841   0.3841            [90m│[39m
[90m│[39m  diff.ϵ_t[3]   -1.8202  0.0000     NaN   -1.8202  -1.8202  -1.8202           [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  -1.5443  0.0000     NaN   -1.5443  -1.5443  -1.5443           [90m│[39m
[90m│[39m  diff.ϵ_t[21]  0.0025   0.0000     NaN   0.0025   0.0025   0.0025            [90m│[39m
[90m│[39m  diff.ϵ_t[22]  1.4509   0.0000     NaN   1.4509   1.4509   1.4509            [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -1.0551  0.0000     NaN   -1.0551  -1.0551  -1.0551           [90m│[39m
[90m│[39m  diff.ϵ_t[24]  0.7437   0.0000  …  NaN   0.7437   0.7437   0.7437            [90m│[39m
[90m│[39m  diff.ϵ_t[25]  0.1753   0.0000     NaN   0.1753   0.1753   0.1753            [90m│[39m
[90m│[39m  diff.ϵ_t[26]  1.0967   0.0000     NaN   1.0967   1.0967   1.0967            [90m│[39m
[90m│[39m  diff.ϵ_t[27]  0.8280   0.0000     NaN   0.8280   0.8280   0.8280            [90m│[39m
[90m│[39m  init_incide…  0.1138   0.0000     NaN   0.1138   0.1138   0.1138            [90m│[39m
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
