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
(generated_y_t = Union{Missing, Int64}[0, 0, 0, 0, 0, 1, 0, 2, 4, 4  …  3194, 5343, 8299, 12717, 19916, 32918, 57035, 96927, 153033, 239300], expected_y_t = [0.09142401720429572, 0.06229160521258423, 0.11231622942882302, 0.21381555482617698, 0.4187954912256267, 0.7928575750435464, 1.4867867375455217, 2.7428200870604917, 5.291774254122537, 10.393032627682931  …  3237.292696315037, 5255.967827292434, 8171.295800856564, 12809.83343857157, 20003.54509019247, 33376.98403431141, 56681.27367438433, 96743.16914259386, 153402.24638401234, 238620.84618926083], I_t = [0.09142401720429572, 0.06229160521258423, 0.11231622942882302, 0.21381555482617698, 0.4187954912256267, 0.7928575750435464, 1.4867867375455217, 2.7428200870604917, 5.291774254122537, 10.393032627682931  …  3237.292696315037, 5255.967827292434, 8171.295800856564, 12809.83343857157, 20003.54509019247, 33376.98403431141, 56681.27367438433, 96743.16914259386, 153402.24638401234, 238620.84618926083], Z_t = [-1.447204805197031, -1.8308863505042468, -1.2413946496128299, -0.5975992693841607, 0.07466969357476039, 0.7129305833582174, 1.3416594988230495, 1.954028879516668, 2.611195846947055, 3.2861779015469805  …  9.02753493148678, 9.512161698561894, 9.953425039589018, 10.403010651908186, 10.848707050893395, 11.360664100211974, 11.890241424426922, 12.42485726477755, 12.885861071327014, 13.327673413157989])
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
[90m│[39m  init[1]       -0.2731  0.0001     2.2482  -0.2733  -0.2730  -0.2730         [90m│[39m
[90m│[39m  init[2]       1.0114   0.0000     2.2457  1.0114   1.0114   1.0114          [90m│[39m
[90m│[39m  diff.init     -1.4361  0.0168     2.2482  -1.4772  -1.4291  -1.4240         [90m│[39m
[90m│[39m  diff.damp     0.0061   0.0000     1.6981  0.0061   0.0061   0.0061          [90m│[39m
[90m│[39m  diff.ρ        0.0061   0.0000  …  1.6981  0.0061   0.0061   0.0061          [90m│[39m
[90m│[39m  diff.std      0.0299   0.0000     2.2035  0.0298   0.0299   0.0299          [90m│[39m
[90m│[39m  diff.ϵ_t[1]   1.1598   0.0000     1.7330  1.1598   1.1598   1.1598          [90m│[39m
[90m│[39m  diff.ϵ_t[2]   -0.1761  0.0000     1.2713  -0.1761  -0.1761  -0.1761         [90m│[39m
[90m│[39m  diff.ϵ_t[3]   -1.1006  0.0000     1.6343  -1.1006  -1.1006  -1.1006         [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  0.6049   0.0000     1.9891  0.6049   0.6049   0.6049          [90m│[39m
[90m│[39m  diff.ϵ_t[21]  0.4433   0.0000     1.5362  0.4433   0.4433   0.4433          [90m│[39m
[90m│[39m  diff.ϵ_t[22]  -2.1289  0.0000     1.4584  -2.1289  -2.1289  -2.1289         [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -0.9089  0.0000     1.7759  -0.9089  -0.9089  -0.9089         [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -1.3915  0.0000  …  1.2996  -1.3915  -1.3915  -1.3914         [90m│[39m
[90m│[39m  diff.ϵ_t[25]  0.5883   0.0000     1.8827  0.5883   0.5883   0.5883          [90m│[39m
[90m│[39m  diff.ϵ_t[26]  -0.4694  0.0000     1.9758  -0.4694  -0.4694  -0.4694         [90m│[39m
[90m│[39m  diff.ϵ_t[27]  1.7757   0.0000     2.0503  1.7757   1.7757   1.7757          [90m│[39m
[90m│[39m  init_incide…  0.3135   0.0000     1.4167  0.3135   0.3135   0.3135          [90m│[39m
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
