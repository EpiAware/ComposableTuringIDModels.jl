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
(generated_y_t = Union{Missing, Int64}[0, 0, 0, 0, 0, 1, 3, 4, 8, 12  …  679, 849, 1034, 1405, 1915, 2599, 3391, 4359, 5476, 7854], expected_y_t = [0.1602318052169924, 0.37547774253980404, 0.590815965842755, 0.9103948066973355, 1.4351674686105993, 2.2665546025454275, 3.6358013381828194, 5.922566024114686, 9.892002784524966, 16.02612958322376  …  675.8683981682516, 878.1268454705447, 1060.939203583908, 1376.0045196028384, 1894.3820137536127, 2592.667020877767, 3422.289092331288, 4461.317141636818, 5671.394238011806, 7709.933358795925], I_t = [0.1602318052169924, 0.37547774253980404, 0.590815965842755, 0.9103948066973355, 1.4351674686105993, 2.2665546025454275, 3.6358013381828194, 5.922566024114686, 9.892002784524966, 16.02612958322376  …  675.8683981682516, 878.1268454705447, 1060.939203583908, 1376.0045196028384, 1894.3820137536127, 2592.667020877767, 3422.289092331288, 4461.317141636818, 5671.394238011806, 7709.933358795925], Z_t = [0.44128327457818517, 1.2928609204636006, 1.7461662996107796, 2.178540084148353, 2.633698549460126, 3.090677886431526, 3.563246541552343, 4.051186809196226, 4.564143635345009, 5.046637493328491  …  8.788415384018247, 9.050208058316631, 9.239326840113552, 9.499356307276242, 9.819064954408828, 10.132859366861213, 10.41048193559474, 10.675616328845003, 10.91560726804384, 11.222681827236748])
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
[90m│[39m  init[1]       -0.6864  0.4337     1.7288  -1.5051  -0.6078  -0.0708         [90m│[39m
[90m│[39m  init[2]       0.5177   0.5284     1.4096  -0.3194  0.5275   1.3403          [90m│[39m
[90m│[39m  diff.init     0.6896   0.4016     1.0272  0.1143   0.6952   1.3958          [90m│[39m
[90m│[39m  diff.damp     0.0297   0.0114     1.1551  0.0162   0.0281   0.0513          [90m│[39m
[90m│[39m  diff.ρ        0.0297   0.0114  …  1.1551  0.0162   0.0281   0.0513          [90m│[39m
[90m│[39m  diff.std      0.0761   0.0157     1.0994  0.0560   0.0714   0.1080          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   -0.2969  0.8727     1.0012  -1.9040  -0.1026  0.9578          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   -0.3489  0.5455     1.5664  -1.3885  -0.2568  0.3500          [90m│[39m
[90m│[39m  diff.ϵ_t[3]   0.5807   0.9474     1.1669  -0.8015  0.5173   2.2282          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  0.0703   0.3150     1.4842  -0.5082  0.0791   0.5698          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  0.8083   0.3139     1.4070  0.3486   0.7801   1.3249          [90m│[39m
[90m│[39m  diff.ϵ_t[22]  1.0291   0.4042     2.1236  0.1779   1.0740   1.5996          [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -0.7415  0.3759     1.0243  -1.2894  -0.7883  -0.0826         [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -0.0410  0.5221  …  1.5552  -1.1432  0.0166   0.7649          [90m│[39m
[90m│[39m  diff.ϵ_t[25]  -0.5447  0.3696     1.3370  -1.1513  -0.5110  0.0467          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  -0.1305  0.2784     1.0402  -0.6380  -0.1120  0.2820          [90m│[39m
[90m│[39m  diff.ϵ_t[27]  1.6659   0.4718     1.0561  0.9596   1.6633   2.5027          [90m│[39m
[90m│[39m  init_incide…  -0.8018  0.9997     1.1974  -2.1548  -0.9049  1.2263          [90m│[39m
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
