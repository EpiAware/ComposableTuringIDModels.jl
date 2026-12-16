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
(generated_y_t = Union{Missing, Int64}[0, 1, 0, 0, 0, 0, 0, 0, 0, 0  …  0, 0, 0, 1, 0, 0, 0, 0, 0, 0], expected_y_t = [0.6346898284365188, 0.40999106970425436, 0.2089570993843557, 0.12101971488997953, 0.06580992662890858, 0.041112183044616744, 0.023879021337036215, 0.017547303797141187, 0.014202036039870195, 0.012690474169387692  …  0.03474776010645744, 0.039734351052785506, 0.03763662964383812, 0.03486892108727236, 0.032459905484865915, 0.040823526811297785, 0.053600912194266326, 0.06962636898130022, 0.09101681834651033, 0.12255766060849228], I_t = [0.6346898284365188, 0.40999106970425436, 0.2089570993843557, 0.12101971488997953, 0.06580992662890858, 0.041112183044616744, 0.023879021337036215, 0.017547303797141187, 0.014202036039870195, 0.012690474169387692  …  0.03474776010645744, 0.039734351052785506, 0.03763662964383812, 0.03486892108727236, 0.032459905484865915, 0.040823526811297785, 0.053600912194266326, 0.06962636898130022, 0.09101681834651033, 0.12255766060849228], Z_t = [0.1775746001765137, -0.25942644197405074, -0.9334328554347748, -1.4796083549264116, -2.0887911326513913, -2.559257318205681, -3.1025615150776322, -3.4106615119089705, -3.6221764828077614, -3.7347101736038484  …  -2.72744670766085, -2.5933457408463396, -2.64758405139264, -2.7239659010188304, -2.7955561698855025, -2.5663032674756665, -2.2939957337443673, -2.0324184599629254, -1.7645175137911424, -1.4669802021403893])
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
[90m│[39m  init[1]       -0.4729  0.6659     1.0179  -1.5541  -0.4450  0.6978          [90m│[39m
[90m│[39m  init[2]       -0.0172  0.7730     1.0113  -1.3158  -0.0029  1.2194          [90m│[39m
[90m│[39m  diff.init     0.1796   0.7124     0.9990  -0.9929  0.2049   1.3684          [90m│[39m
[90m│[39m  diff.damp     0.0394   0.0293     1.0007  0.0043   0.0339   0.0950          [90m│[39m
[90m│[39m  diff.ρ        0.0394   0.0293  …  1.0007  0.0043   0.0339   0.0950          [90m│[39m
[90m│[39m  diff.std      0.0865   0.0584     0.9995  0.0097   0.0775   0.1921          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   0.1276   1.0000     1.0032  -1.4537  0.0365   1.8434          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   0.1406   0.9894     1.0008  -1.5549  0.1576   1.6941          [90m│[39m
[90m│[39m  diff.ϵ_t[3]   0.1398   1.0314     1.0065  -1.5727  0.1794   1.7665          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  -0.1076  0.9938     0.9995  -1.7812  -0.1094  1.5329          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  -0.0884  0.9720     1.0008  -1.6197  -0.0678  1.5228          [90m│[39m
[90m│[39m  diff.ϵ_t[22]  -0.1531  0.9275     1.0091  -1.6935  -0.1349  1.2934          [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -0.0561  0.9766     1.0037  -1.6425  -0.0850  1.5664          [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -0.0087  0.9672  …  0.9999  -1.6077  -0.0186  1.6447          [90m│[39m
[90m│[39m  diff.ϵ_t[25]  -0.0506  0.9800     1.0022  -1.6765  -0.0062  1.6395          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  -0.1392  0.9542     1.0227  -1.6318  -0.1318  1.3402          [90m│[39m
[90m│[39m  diff.ϵ_t[27]  -0.0193  1.1103     1.0023  -1.8329  -0.0064  1.8401          [90m│[39m
[90m│[39m  init_incide…  -0.5752  0.8492     1.0124  -2.0034  -0.5340  0.8058          [90m│[39m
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
