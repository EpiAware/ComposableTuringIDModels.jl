# Normal (Gaussian) observation-error model.

@doc raw"""
A normal (Gaussian) observation-error model with an inferred standard deviation.

Unlike [`PoissonError`](@ref) and [`NegativeBinomialError`](@ref), which model
**count** observations, `NormalError` models **continuous** observations: each
observed value is normally distributed about its expected value,

```math
y_t \sim \mathrm{Normal}(Y_t, \sigma),
```

with the standard deviation ``\sigma`` drawn from the prior in `std`. It is the
minimal non-count observation error, useful for already-aggregated or transformed
quantities (e.g. log-incidence, prevalence proportions, wastewater
concentrations) where a Gaussian likelihood is appropriate.

The noise is **absolute**, so ``\sigma`` does not scale with the expected value.
For noise proportional to it use [`LogNormalError`](@ref), and for any other family [`ObservationError`](@ref).

The field `std` sets the prior for ``\sigma`` — a `Distribution` (a constant, one
scalar RV) or a process (a length-`n`, e.g. time-varying, standard deviation). It
is drawn through the single [`as_turing_submodel`](@ref) seam and read per time
point via `at`, so a process makes the observation noise time-varying with no
other change.

# Examples
```jldoctest NormalError; output = false
using ComposableTuringIDModels, Distributions
ne = NormalError()
mdl = as_turing_model(ne, missing, fill(10.0, 10))
rand(mdl)
nothing
# output
```
"""
struct NormalError{S <: PriorLike} <: AbstractObservationErrorModel
    "Prior for the observation standard deviation."
    std::S
end

NormalError(; std = truncated(Normal(0, 0.125); lower = 0)) = NormalError(std)

@model function generate_observation_error_priors(
        obs_model::NormalError, y_t, Y_t
    )
    σ ~ as_turing_submodel(obs_model.std, length(Y_t); prefix = true)
    return (; σ = σ)
end

# Through the shared moment core rather than a bare constructor, so a
# non-finite spread from a diverging sampler scores `-Inf` rather than raising.
observation_error(::NormalError, Y_t, σ) = _moment_dist(Normal, Y_t, σ)
