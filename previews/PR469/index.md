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
(generated_y_t = Union{Missing, Int64}[2, 3, 0, 1, 0, 5, 0, 5, 3, 2  …  2, 0, 0, 0, 0, 0, 0, 0, 0, 0], expected_y_t = [1.0039573733749763, 0.5429044821932728, 0.6125122550211737, 0.714422713345976, 0.7741039328745326, 0.9088738945512271, 1.0341279941186943, 1.191908094684415, 1.2538105170086296, 1.2399540908151303  …  0.49488591692062184, 0.4351539790258659, 0.3856975377546591, 0.32683919866235733, 0.26347945415392987, 0.22122465113781248, 0.19297672256598705, 0.16969512705543566, 0.14742306365273167, 0.12987832227109364], I_t = [1.0039573733749763, 0.5429044821932728, 0.6125122550211737, 0.714422713345976, 0.7741039328745326, 0.9088738945512271, 1.0341279941186943, 1.191908094684415, 1.2538105170086296, 1.2399540908151303  …  0.49488591692062184, 0.4351539790258659, 0.3856975377546591, 0.32683919866235733, 0.26347945415392987, 0.22122465113781248, 0.19297672256598705, 0.16969512705543566, 0.14742306365273167, 0.12987832227109364], Z_t = [0.46721869189044485, -0.14755275376472987, -0.026917200245526574, 0.1269886719921925, 0.20721999411252073, 0.3677202040248821, 0.4968276821601082, 0.6388245922158989, 0.6894564562496646, 0.6783434837154274  …  -0.24015888552331388, -0.36878620743558177, -0.48943266930374685, -0.6550178479220561, -0.8705107585710665, -1.0453074444663473, -1.1819165774973706, -1.3104826938876002, -1.4511797133183995, -1.5778881210417155])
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
[90m│[39m  init[1]       0.0729   0.5987     1.0000  -0.9053  0.0672   1.0277          [90m│[39m
[90m│[39m  init[2]       -0.0568  0.7571     1.0005  -1.2820  -0.0758  1.2244          [90m│[39m
[90m│[39m  diff.init     0.0242   0.5542     1.0045  -0.8859  0.0165   0.9195          [90m│[39m
[90m│[39m  diff.damp     0.0401   0.0292     1.0018  0.0034   0.0349   0.0926          [90m│[39m
[90m│[39m  diff.ρ        0.0401   0.0292  …  1.0018  0.0034   0.0349   0.0926          [90m│[39m
[90m│[39m  diff.std      0.1044   0.0489     1.0180  0.0378   0.0980   0.1927          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   0.2077   0.9729     0.9991  -1.3415  0.1885   1.7913          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   0.1612   1.0210     0.9991  -1.5156  0.1503   1.8893          [90m│[39m
[90m│[39m  diff.ϵ_t[3]   0.0301   0.9583     1.0017  -1.5801  -0.0016  1.5816          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  -0.1791  0.9981     0.9994  -1.7894  -0.2149  1.4952          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  -0.1491  1.0331     1.0042  -1.8281  -0.1643  1.6438          [90m│[39m
[90m│[39m  diff.ϵ_t[22]  -0.1111  1.0298     1.0014  -1.7568  -0.1404  1.5969          [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -0.0782  1.0214     1.0032  -1.7166  -0.0829  1.4810          [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -0.0104  1.0025  …  1.0036  -1.6634  0.0150   1.6463          [90m│[39m
[90m│[39m  diff.ϵ_t[25]  -0.0768  0.9642     1.0003  -1.6158  -0.0993  1.4964          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  0.0188   1.0277     0.9998  -1.7497  0.0262   1.6687          [90m│[39m
[90m│[39m  diff.ϵ_t[27]  -0.0397  1.0424     0.9997  -1.7298  -0.0833  1.7258          [90m│[39m
[90m│[39m  init_incide…  0.2986   0.7427     0.9999  -0.9055  0.3457   1.4857          [90m│[39m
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
