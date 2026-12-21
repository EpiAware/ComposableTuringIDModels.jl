# ComposableTuringIDModels.jl <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="ComposableTuringIDModels logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://composableturingidmodels.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://composableturingidmodels.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/ComposableTuringIDModels.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableTuringIDModels.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl) [![AD](https://github.com/EpiAware/ComposableTuringIDModels.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposableTuringIDModels.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FComposableTuringIDModels&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/ComposableTuringIDModels) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FComposableTuringIDModels&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/ComposableTuringIDModels) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/ComposableTuringIDModels.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/ComposableTuringIDModels.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

*A toolkit for composable probabilistic infectious disease modelling in Julia.*

> **Early-stage software.**
> ComposableTuringIDModels is under active development and breaking changes should be expected.
> Pin the version you use and check the release notes when updating.

## Why ComposableTuringIDModels?

- Assemble an epidemic model from interchangeable latent, infection, and observation parts instead of writing one monolithic model.
- Swap a single latent process, infection mechanism, or observation modifier on its own to test how each assumption shapes your conclusions.
- Turn every component into a [Turing](https://turinglang.org) / [DynamicPPL](https://github.com/TuringLang/DynamicPPL.jl) model through `as_turing_model`, so parts nest as submodels and work with NUTS and prior simulation.
- Generate synthetic data from any composed model, then fit the same model to real observations.
- Combine built-in random walks, AR/MA/ARIMA processes, renewal, exponential-growth, and ODE infection models with reporting delays, ascertainment, aggregation, and count or continuous error families.

## Getting started

You assemble a model from parts, and `ComposableTuringIDModels` turns the assembly into a single Turing model you can simulate from and fit.
Each part is itself a model, joined through the generic `as_turing_model` constructor.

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

Build a Turing model; `missing` observations simulate from the prior.

```julia
n = 30
prior_model = as_turing_model(model, missing, n)
```

Sample from the prior and inspect the generated quantities.

```julia
draw = rand(prior_model)
(; generated_y_t, I_t, Z_t) = prior_model()
```

Condition on data and run inference.

```julia
using StatsBase
posterior_model = as_turing_model(model, generated_y_t, n)
chain = sample(posterior_model, NUTS(), 1_000)
summarystats(chain)
```

## Swap a part

Because every part is interchangeable, the same swap-in/swap-out pattern applies throughout.
Replace `PoissonError()` with `NegativeBinomialError()`, wrap the observation in a `LatentDelay`, or change the latent process — without touching the rest of the model.

Same infection process, two observation assumptions.

```julia
latent = DiffLatentModel(; model = AR(), init = [Normal(), Normal()])
infections = DirectInfections(; Z = latent, initialisation = Normal())

poisson_model = IDModel(infections, PoissonError())
negbin_model = IDModel(infections, NegativeBinomialError())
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

- New here?
  Start with the [Overview](https://composableturingidmodels.epiaware.org/dev/explanation/overview) and the [Composable design](https://composableturingidmodels.epiaware.org/dev/explanation/design) page.
- Want worked examples?
  See the [tutorials](https://composableturingidmodels.epiaware.org/dev/tutorials), which fit complete models to real surveillance data.
- Want the full interface?
  Browse the [Public API](https://composableturingidmodels.epiaware.org/dev/lib/public).
- Want to see the code or report a problem?
  Check the [GitHub repository](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Adapted from

The modelling code in this package is **ported and adapted** from the open-source, Apache-2.0 licensed `EpiAware` package ([CDCgov/Rt-without-renewal](https://github.com/CDCgov/Rt-without-renewal), ported from the fork [seabbs/Rt-without-renewal](https://github.com/seabbs/Rt-without-renewal)).
ComposableTuringIDModels is a modified, derived work: it has been renamed, re-architected around the generic `as_turing_model` constructor, and upgraded to build against the latest Turing.jl.
See [`NOTICE`](NOTICE) for attribution and [`LICENSE`](LICENSE) for the Apache-2.0 terms.
The commit history is the record of what changed.

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Part of the EpiAware ecosystem

ComposableTuringIDModels is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling.
See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposableTuringIDModels.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposableTuringIDModels in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposableTuringIDModels.jl).

## Code of conduct

Please note that the ComposableTuringIDModels project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->

## License

Apache License 2.0.
See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
