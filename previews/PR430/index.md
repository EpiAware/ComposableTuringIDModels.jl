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
using ComposableTuringIDModels: AR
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
DynamicPPL.Model{typeof(ComposableTuringIDModels._as_turing_model_idmodel), (:model, :y_t, :n), (), (:y_t,), Tuple{IDModel{DirectInfections{DiffLatentModel{ComposableTuringIDModels.AR{Distributions.Truncated{Distributions.Normal{Float64}, Distributions.Continuous, Float64, Float64, Float64}, Distributions.Normal{Float64}, Int64, HierarchicalNormal{Float64, Distributions.Truncated{Distributions.Normal{Float64}, Distributions.Continuous, Float64, Float64, Float64}}, typeof(identity)}, Vector{Distributions.Normal{Float64}}}, typeof(exp), Distributions.Normal{Float64}}, PoissonError}, Missing, Int64}, Tuple{}, DynamicPPL.DefaultContext, false}(ComposableTuringIDModels._as_turing_model_idmodel, (model = IDModel, y_t = missing, n = 30), NamedTuple(), DynamicPPL.DefaultContext())
```

Sample from the prior and inspect the generated quantities.

```julia
draw = rand(prior_model)
(; generated_y_t, I_t, Z_t) = prior_model()
```

```ansi
(generated_y_t = Union{Missing, Int64}[2, 3, 5, 6, 12, 43, 74, 144, 243, 462  …  63429, 101138, 142252, 221222, 349304, 528123, 811161, 1256396, 2043068, 2952172], expected_y_t = [0.8697744278394403, 2.6287485947687883, 5.608725323315239, 11.224190081081854, 22.114562751869894, 42.507021184713395, 77.51866772410781, 143.1085653863037, 243.47935345741612, 474.5828759243166  …  63464.3495241652, 100986.49909525983, 142226.58131831474, 221076.37664339953, 349400.31323747954, 527865.7794201382, 811251.1757372796, 1.2568056884105806e6, 2.0426838704275023e6, 2.951265603124873e6], I_t = [0.8697744278394403, 2.6287485947687883, 5.608725323315239, 11.224190081081854, 22.114562751869894, 42.507021184713395, 77.51866772410781, 143.1085653863037, 243.47935345741612, 474.5828759243166  …  63464.3495241652, 100986.49909525983, 142226.58131831474, 221076.37664339953, 349400.31323747954, 527865.7794201382, 811251.1757372796, 1.2568056884105806e6, 2.0426838704275023e6, 2.951265603124873e6], Z_t = [1.8570423705367336, 2.963071663306268, 3.720887228456175, 4.414635027726289, 5.092800089395334, 5.746233016465987, 6.34708253104746, 6.960167290554275, 7.491595898032564, 8.159000012115172  …  13.054797352240717, 13.519305864398449, 13.861740457818437, 14.302827266301106, 14.760537323016932, 15.173161074563144, 15.602896746124486, 16.040647641853905, 16.526338873739817, 16.894308404156675])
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
[90m│[39m  init[1]       0.6995   0.0002     2.0644  0.6990   0.6997   0.6997          [90m│[39m
[90m│[39m  init[2]       -0.8383  0.0004     2.1449  -0.8390  -0.8381  -0.8378         [90m│[39m
[90m│[39m  diff.init     -0.8603  0.0555     2.1460  -0.9616  -0.8321  -0.8057         [90m│[39m
[90m│[39m  diff.damp     0.8026   0.0000     1.7540  0.8025   0.8026   0.8026          [90m│[39m
[90m│[39m  diff.ρ        0.8026   0.0000  …  1.7540  0.8025   0.8026   0.8026          [90m│[39m
[90m│[39m  diff.std      0.3715   0.0189     2.1460  0.3530   0.3617   0.4060          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   1.2682   0.0027     2.1460  1.2632   1.2695   1.2708          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   0.8663   0.0036     2.1460  0.8598   0.8681   0.8698          [90m│[39m
[90m│[39m  diff.ϵ_t[3]   1.8920   0.0049     2.1460  1.8829   1.8945   1.8967          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  1.7140   0.0000     1.0929  1.7140   1.7140   1.7141          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  -0.0311  0.0001     1.6304  -0.0312  -0.0310  -0.0310         [90m│[39m
[90m│[39m  diff.ϵ_t[22]  0.4121   0.0000     1.4975  0.4121   0.4121   0.4122          [90m│[39m
[90m│[39m  diff.ϵ_t[23]  1.2939   0.0000     1.3084  1.2938   1.2939   1.2939          [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -0.6552  0.0001  …  1.2465  -0.6553  -0.6552  -0.6551         [90m│[39m
[90m│[39m  diff.ϵ_t[25]  0.4985   0.0001     2.1291  0.4985   0.4985   0.4987          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  -0.0224  0.0001     2.0124  -0.0225  -0.0224  -0.0223         [90m│[39m
[90m│[39m  diff.ϵ_t[27]  -1.3536  0.0000     1.5771  -1.3537  -1.3536  -1.3535         [90m│[39m
[90m│[39m  init_incide…  -1.7258  0.0002     2.1460  -1.7260  -1.7259  -1.7254         [90m│[39m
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

If you use ComposableTuringIDModels in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Code of conduct

Please note that the ComposableTuringIDModels project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.

## License

Apache License 2.0. See [`LICENSE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/LICENSE) and [`NOTICE`](https://github.com/EpiAware/ComposableTuringIDModels.jl/blob/main/NOTICE).
