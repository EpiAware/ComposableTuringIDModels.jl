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
(generated_y_t = Union{Missing, BigInt}[5, 48, 582, 6876, 79098, 882496, 9731214, 105494957, 1139726067, 12296748543  …  2050283579206286442496, 21520765407022735687680, 223441163039540860944384, 2340919871950914519564288, 23885550211309591869784064, 231454288848669176426921984, 2291914884126176747412520960, 22579233932398351052250808320, 215883212319724731531203182592, 2098569685930797662241235664896], expected_y_t = [7.427704847163965, 52.3587330951508, 601.8674868010842, 6804.360714426741, 78609.41496177806, 881982.98647274, 9.73194081381293e6, 1.0548998604522344e8, 1.1397652337453685e9, 1.2296647764633615e10  …  2.0502835791769958e21, 2.15207654070989e22, 2.234411630386028e23, 2.340919871949898e24, 2.3885550211313526e25, 2.3145428884866832e26, 2.291914884126142e27, 2.257923393239858e28, 2.158832123197247e29, 2.0985696859307977e30], I_t = [7.427704847163965, 52.3587330951508, 601.8674868010842, 6804.360714426741, 78609.41496177806, 881982.98647274, 9.73194081381293e6, 1.0548998604522344e8, 1.1397652337453685e9, 1.2296647764633615e10  …  2.0502835791769958e21, 2.15207654070989e22, 2.234411630386028e23, 2.340919871949898e24, 2.3885550211313526e25, 2.3145428884866832e26, 2.291914884126142e27, 2.257923393239858e28, 2.158832123197247e29, 2.0985696859307977e30], Z_t = [1.0744152178722786, 3.0273170550456263, 5.469235609826001, 7.894517277504782, 10.341445064812966, 12.75912635542981, 15.160122211601694, 17.543324897713056, 19.923286453174523, 22.30179083305885  …  48.14146337810461, 50.49250356512079, 52.8326333899882, 55.1817845019914, 57.504514224625595, 59.77562293984944, 62.06838348327192, 64.35602645250535, 66.61373339893666, 68.88800711089812])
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
[90m│[39m  init[1]       1.7751   0.0000     NaN   1.7751   1.7751   1.7751            [90m│[39m
[90m│[39m  init[2]       1.4102   0.0000     NaN   1.4102   1.4102   1.4102            [90m│[39m
[90m│[39m  diff.init     -1.3632  0.0000     NaN   -1.3632  -1.3632  -1.3632           [90m│[39m
[90m│[39m  diff.damp     0.7169   0.0000     NaN   0.7169   0.7169   0.7169            [90m│[39m
[90m│[39m  diff.ρ        0.7169   0.0000  …  NaN   0.7169   0.7169   0.7169            [90m│[39m
[90m│[39m  diff.std      0.1525   0.0000     NaN   0.1525   0.1525   0.1525            [90m│[39m
[90m│[39m  diff.ϵ_t[1]   -1.4133  0.0000     NaN   -1.4133  -1.4133  -1.4133           [90m│[39m
[90m│[39m  diff.ϵ_t[2]   -1.6009  0.0000     NaN   -1.6009  -1.6009  -1.6009           [90m│[39m
[90m│[39m  diff.ϵ_t[3]   0.7148   0.0000     NaN   0.7148   0.7148   0.7148            [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  diff.ϵ_t[20]  0.8254   0.0000     NaN   0.8254   0.8254   0.8254            [90m│[39m
[90m│[39m  diff.ϵ_t[21]  -0.0317  0.0000     NaN   -0.0317  -0.0317  -0.0317           [90m│[39m
[90m│[39m  diff.ϵ_t[22]  1.9985   0.0000     NaN   1.9985   1.9985   1.9985            [90m│[39m
[90m│[39m  diff.ϵ_t[23]  -1.0079  0.0000     NaN   -1.0079  -1.0079  -1.0079           [90m│[39m
[90m│[39m  diff.ϵ_t[24]  -0.9797  0.0000  …  NaN   -0.9797  -0.9797  -0.9797           [90m│[39m
[90m│[39m  diff.ϵ_t[25]  1.6353   0.0000     NaN   1.6353   1.6353   1.6353            [90m│[39m
[90m│[39m  diff.ϵ_t[26]  1.1152   0.0000     NaN   1.1152   1.1152   1.1152            [90m│[39m
[90m│[39m  diff.ϵ_t[27]  -1.7758  0.0000     NaN   -1.7758  -1.7758  -1.7758           [90m│[39m
[90m│[39m  init_incide…  -0.3837  0.0000     NaN   -0.3837  -0.3837  -0.3837           [90m│[39m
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
