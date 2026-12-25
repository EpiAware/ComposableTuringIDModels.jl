# Stochastic infections: the noise specification both parameterisations share,
# and the non-centred renewal modifier that applies it.

@doc raw"""
Stochastic infections for a renewal process, giving the noise family and its width.

A deterministic renewal fixes infections at the renewal expectation ``\iota_t``.
`InfectionNoise` gives them a distribution of their own, matched to the first two moments of a negative binomial.

```math
\mathbb{E}[I_t] = \iota_t, \qquad
\mathrm{Var}[I_t] = \iota_t \left(1 + \iota_t \xi^2\right),
```

``\iota_t = R_t \sum_i I_{t-i} g_i`` is the renewal expectation and ``\xi`` the overdispersion, so ``\xi = 0`` leaves Poisson variance.
The coefficient of variation that follows is ``c_t = \sqrt{1/\iota_t + \xi^2}``, which diverges as ``\iota_t`` approaches zero.
An arbitrarily small expectation would then get an arbitrarily wide draw.
A smooth upper limit ``u - \mathrm{softplus}(u - c_t, k)`` holds it, with `cv_cap` = ``u`` and `cv_sharpness` = ``k``.
An infinite `cv_cap` removes the limit and restores the exact negative-binomial variance.

Being smooth costs the limit an absolute offset, ``\log(1 + e^{-k(u - c_t)}) / k``, which is 0.2% of the coefficient of variation at the defaults and ``6.7 \times 10^{-4}`` as ``c_t`` approaches zero.
Subtracting it from a smaller coefficient of variation would leave zero or less, which is no distribution at all, so the limit applies only while it returns a positive value.
Below that the limit is nowhere near binding, 0.5 against ``6.7 \times 10^{-4}``, and the exact coefficient of variation is used.
This is reached with `overdispersion = 0` past a few million infections.

`dist` is the family those moments are matched onto.
The default `LogNormal` keeps infections positive by construction, so no truncation is needed and no proposal can drive a downstream log-normal observation model to a negative mean.
`Normal` gives the linear form, but infections can then fall below zero, most often when few are expected.
A Poisson or negative binomial count has a log density of `-Inf` at a negative mean, so the sampler rejects those paths, and simulating from one is an error.
Use `LogNormal` when infections are low, or `Gamma` with a [`StochasticRenewal`](@ref).
Any continuous family `ReparameterisedDistributions` registers for `(:mean, :sd)` works with `StochasticRenewal` and forward simulation.
Non-centred gradient sampling on `Renewal` also requires a parameter-differentiable `quantile` (`LogNormal` and `Normal` work; families such as `Gamma` do not until `EpiAwareADTools` supports `quantile_ad_safe`).

With a [`SusceptibleDepletion`](@ref) the noise is drawn first and the number drawn then goes through the pool, so ``\iota_t`` is the number expected if everyone were susceptible.
`Normal` noise is then an error, because a negative number would add to the pool.

The same specification drives both parameterisations.

  - [`StochasticRenewal`](@ref) is **centred**.
    Infections are the sampled parameter and the likelihood informs them directly.
    Prefer it.
  - Used as a positional modifier on a [`Renewal`](@ref) it is **non-centred**.
    Standard normals are sampled and the location and scale applied inside the scan.
    That is what the modifier seam can express, and it is the worse parameterisation when the data are informative.

# Keyword Arguments

  - `dist`: the noise family (default `LogNormal`).
  - `overdispersion`: the prior for ``\xi``, or a fixed scalar that costs no parameter.
  - `cv_cap`: the soft upper limit on the coefficient of variation.
  - `cv_sharpness`: how sharply that limit is approached.

# Examples

A wider family and no cap, used by a [`StochasticRenewal`](@ref).

```jldoctest InfectionNoise; output = false
using ComposableTuringIDModels, Distributions, Random
noise = InfectionNoise(; dist = Normal, overdispersion = 0.3, cv_cap = Inf)
sr = StochasticRenewal(
    [0.2, 0.3, 0.5]; rt = FixedIntercept(0.0),
    initialisation = Normal(log(500.0), 0.0), noise = noise
)
as_turing_model(sr, 8)(Xoshiro(1)).I_t
nothing
# output
```

## Fields

  - `dist`: the noise family, matched to the negative-binomial moments.
  - `overdispersion`: the prior for ``\xi``, or a fixed scalar.
  - `cv_cap`: the soft upper limit on the coefficient of variation.
  - `cv_sharpness`: the sharpness of that limit.
"""
struct InfectionNoise{D, X, C} <: AbstractRenewalModifier
    "The noise family, matched to the negative-binomial moments."
    dist::D
    "Prior for the overdispersion ``\\xi``, or a fixed scalar."
    overdispersion::X
    "Soft upper limit on the coefficient of variation."
    cv_cap::C
    "Sharpness of the soft limit."
    cv_sharpness::C

    # An inner constructor so no default one is generated. The family has to
    # reach the field as `Type{F}` rather than as a `UnionAll`, see
    # `_moment_family`.
    function InfectionNoise(
            dist, overdispersion, cv_cap::C, cv_sharpness::C
        ) where {C}
        dist isa Type && dist <: DiscreteUnivariateDistribution && throw(
            ArgumentError(
                "infection noise needs a continuous family, and " *
                    "`$(nameof(dist))` draws whole numbers, which a " *
                    "gradient sampler cannot. Use `LogNormal` or `Gamma`."
            )
        )
        return new{_moment_family(dist), typeof(overdispersion), C}(
            dist, overdispersion, cv_cap, cv_sharpness
        )
    end
end

function InfectionNoise(;
        dist = LogNormal, overdispersion = 0.1, cv_cap = 0.5,
        cv_sharpness = 10.0
    )
    cap, sharp = promote(cv_cap, cv_sharpness)
    return InfectionNoise(dist, overdispersion, cap, sharp)
end

# The negative-binomial standard deviation `sqrt(iota (1 + iota ξ²))`, written
# as `c_t ι` so the cap applies to the coefficient of variation.
#
# A non-positive expectation has no such moment pair, so it returns `NaN`, which
# the moment core's guards turn into a `-Inf` score or a `NaN` draw.
#
# The smooth cap costs an offset of `log1p(exp(-k(u - c)))/k`, 6.7e-4 at the
# defaults, and a small `ξ` past a few million infections makes the raw
# coefficient of variation smaller than that. The capped value is therefore used
# only while it is positive, and below that a cap of 0.5 is nowhere near
# binding.
function _noise_sd(ι, ξ, cv_cap, cv_sharpness)
    ι > 0 || return convert(typeof(float(ι * ξ * cv_cap)), NaN)
    raw = sqrt(inv(ι) + ξ^2)
    capped = _soft_upper(raw, cv_cap, cv_sharpness)
    return (capped > 0 ? capped : raw) * ι
end

function _noise_sd(noise::InfectionNoise, ι, ξ)
    return _noise_sd(ι, ξ, noise.cv_cap, noise.cv_sharpness)
end

_can_be_negative(::Any) = false
_can_be_negative(noise::InfectionNoise) =
    minimum(_noise_dist(noise, 1.0, 0.1)) < 0

# The per-step distribution the CENTRED form scores `I_t` against.
function _noise_dist(noise::InfectionNoise, ι, ξ)
    return _moment_dist(noise.dist, ι, _noise_sd(noise, ι, ξ))
end

# The per-step draw the NON-CENTRED form transforms a standard normal into.
function _noise_draw(
        dist::Type{D}, ι, ξ, z, cv_cap, cv_sharpness
    ) where {D}
    return _moment_draw(dist, ι, _noise_sd(ι, ξ, cv_cap, cv_sharpness), z)
end

# The overdispersion slot, drawn once per model. A fixed scalar is a constant
# rather than a point-mass parameter, so it stays out of the sampled space.
# Kept as a `@model` so both parameterisations resolve the slot through the
# same call with no branch on what the slot holds. `n` is the series length, so
# a process-valued prior gives a time-varying overdispersion read per step with
# `at`.
@model function _noise_overdispersion(noise::InfectionNoise{<:Any, <:Real}, n)
    return noise.overdispersion
end

@model function _noise_overdispersion(noise::InfectionNoise, n)
    ξ ~ as_turing_submodel(noise.overdispersion, n; prefix = true)
    return ξ
end

# --- the non-centred modifier -----------------------------------------------

# Pure ComposableRecurrences step applying `InfectionNoise` per stratum and
# time. Keeps the distribution family `D` in the type parameter only and stores
# only parameter fields so `ComposableRecurrences` runs its pure-step adjoint;
# passive state `s` enables `CR.trace` of the pre-noise expectation.
struct _InfectionNoiseStep{D, C, X, V}
    cv_cap::C
    cv_sharpness::C
    overdispersion::X
    raw::V
end

function _infection_noise_step(noise::InfectionNoise{Type{D}}, ξ, raw) where {D}
    return _InfectionNoiseStep{D, typeof(noise.cv_cap), typeof(ξ), typeof(raw)}(
        noise.cv_cap, noise.cv_sharpness, ξ, raw
    )
end

CR.init(::_InfectionNoiseStep, θ, history) = zero(float(first(history)))

function CR.step(::_InfectionNoiseStep{D}, θ, v, s) where {D}
    drawn = _noise_draw(
        D, v, θ.overdispersion, θ.raw, θ.cv_cap, θ.cv_sharpness
    )
    return drawn, s
end

CR.ntrace(::_InfectionNoiseStep, S) = S
CR.trace(::_InfectionNoiseStep, θ, v, s, v′, s′) = (v,)
# The noise is drawn around what the day is expected to be, so it is no part of
# the solve for infections that lead to others on the same day.
CR.aftersolve(::_InfectionNoiseStep) = true

# The incidence entering this modifier is the last point at which it is still
# the renewal expectation.
is_noise(::InfectionNoise) = true
is_noise(::_InfectionNoiseStep) = true

# One standard normal for each step, or for each stratum at each step.
# The strata are drawn together, because a `Replicate` holds their number in its
# type and here that is only known when the model runs, which stops Julia
# inferring the log density.
# Steps are the last axis, so a longer series adds its draws at the end and
# `forecast` can continue the fitted ones.
@model function _noise_raw(n)
    ϵ_t ~ as_turing_submodel(IID(Normal()), prod(n))
    return reshape(ϵ_t, n)
end

@doc raw"""
Sample the **non-centred** infection noise ahead of the scan.

Draws `n` standard normals through the [`IID`](@ref) seam and resolves the
overdispersion slot, returning the ComposableRecurrences modifier the recurrence
runs.
A fixed scalar `overdispersion` costs no parameter.
The draws are named `I_raw`, prefixed by the modifier's position in the renewal's
modifier tuple.

A `Dims{2}` shape draws one standard normal per stratum per step.
Each stratum therefore gets its own noise about its own expectation, in the same
way a [`Stratify`](@ref) or [`Replicate`](@ref) rate gives [`ImportedCases`](@ref)
one exogenous stream per stratum.
With `G` strata the draws are one vector `I_raw.ϵ_t`, in which entry
`(t - 1) * G + g` is stratum `g` on day `t` of the renewal, so
`reshape(draw, G, :)` has a row for each stratum and a column for each day.
Day 1 of the renewal is [`observation_lead_in`](@ref) days before day 1 of the
data.
A process-valued `overdispersion` still draws one path, so wrap it to vary that
across strata too.

The parameterisation is non-centred because a recurrence modifier is
deterministic. The sampled quantity is the standard normal ``\tilde I_t``, with
the location and scale applied against ``\iota_t`` inside the step.

!!! warning "Non-centred is the known-worse parameterisation here"
    When the observations inform the infections, which is the usual case for a
    renewal model, a non-centred latent path costs sampling efficiency.
    The cost shows up as maximum tree depth rather than as a wrong answer.
    [`StochasticRenewal`](@ref) draws the same noise centred and is what to
    reach for.
    Use this modifier when a non-centred draw is wanted, or for a stratified
    renewal, which the centred loop does not cover.

# Arguments

  - `mod`: the [`InfectionNoise`](@ref) specification.
  - `n`: the length of the renewal series.

# Examples
```jldoctest InfectionNoiseModifier; output = false
using ComposableTuringIDModels, Distributions, Random
using ComposableTuringIDModels: Renewal
r = Renewal(
    [0.2, 0.3, 0.5], InfectionNoise();
    rt = FixedIntercept(0.0), initialisation = Normal(log(500.0), 0.0)
)
as_turing_model(r, 8)(Xoshiro(1)).I_t
nothing
# output
```
"""
@model function as_turing_model(mod::InfectionNoise, n)
    I_raw ~ to_submodel(_noise_raw(n), true)
    ξ ~ to_submodel(_noise_overdispersion(mod, n), false)
    return _infection_noise_step(mod, _time_param(ξ), _time_param(I_raw))
end
