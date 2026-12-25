# Right-truncation correction observation modifier (nowcasting): scale the
# expected eventual totals by a composable reporting-completeness (CDF)
# submodel.

@doc raw"""
A composable reporting-completeness component: a `Distribution` (or a precomputed
vector) turned into the cumulative reporting proportion by age, for use as the
correction submodel of [`RightTruncate`](@ref).

Given a series length `n`, sampling `as_turing_model(c::ReportingCDF, n)` returns a
length-`n` vector `F` where `F[a + 1]` is the fraction of a reference day's
eventual total reported within `a` days (`a = 0, 1, …, n - 1`), in `[0, 1]`.
Reference days older than the reporting delay's support are fully reported
(`F = 1`), so the vector is padded with ones to length `n`. The CDF built from a
delay distribution is non-decreasing, but `ReportingCDF` does **not** require
monotonicity — a precomputed curve may be non-monotonic, so an over-/under-reporting
correction that recovers can be expressed.

From a distribution or a vector the curve is worked out once and held constant.
From an [`UncertainDelay`](@ref) it is estimated, and each reference day is read
off its own delay when that delay changes over time.

## Constructors

  - `ReportingCDF(distribution; max_delay, cutoff, width)` — discretise a
    continuous reporting-delay distribution, with the keywords of
    [`LatentDelay`](@ref), and take the cumulative sum of its masses.
  - `ReportingCDF(delay::UncertainDelay)` — an estimated delay, whose
    parameters are named `delay.…` in a chain.
  - `ReportingCDF(delay::ReportEffects)` — a delay with effects of the report
    day.
  - `ReportingCDF(cdf)` — from a precomputed completeness vector by age (in
    `[0, 1]`; need not be monotonic).

# Examples
```jldoctest ReportingCDF; output = false
using ComposableTuringIDModels, Distributions
c = ReportingCDF(truncated(Normal(5.0, 2.0), 0.0, Inf))
as_turing_model(c, 10)()
nothing
# output
```

## Fields

  - `cdf`: the reporting-completeness curve by age (`cdf[a + 1]`), in `[0, 1]`
    (need not be monotonic), or the [`UncertainDelay`](@ref) that gives it. A
    vector is padded with ones up to the requested length when shorter.
"""
struct ReportingCDF{T <: Union{AbstractVector{<:Real}, _DrawnDelay}} <:
    AbstractPriorModel
    "The reporting-completeness CDF by age, or the delay that gives it."
    cdf::T

    function ReportingCDF(cdf::T) where {T <: AbstractVector{<:Real}}
        all(>=(0), cdf) || throw(
            ArgumentError("The reporting completeness must be non-negative")
        )
        all(<=(1 + 1.0e-8), cdf) || throw(
            ArgumentError("The reporting completeness must not exceed 1")
        )
        # No monotonicity check, because the correction is deliberately a free
        # completeness curve so a user can supply a non-monotonic one.
        return new{T}(cdf)
    end
    ReportingCDF(delay::T) where {T <: _DrawnDelay} = new{T}(delay)
end

function ReportingCDF(distribution::ContinuousDistribution; kwargs...)
    return ReportingCDF(cumsum(_delay_operator(distribution; kwargs...).kernel))
end

@model function as_turing_model(c::ReportingCDF, n::Int)
    F = c.cdf
    nF = length(F)
    # Reference days older than the delay's support (age ≥ `nF`) are fully
    # reported, so pad the completeness with ones up to age `n - 1`.
    return nF >= n ? F[1:n] : vcat(F, ones(eltype(F), n - nF))
end

@model function as_turing_model(c::ReportingCDF{<:_DrawnDelay}, n::Int)
    delay ~ as_turing_submodel(c.cdf, n; prefix = true)
    return _completeness_by_age(delay, n)
end

# The share reported so far at each age, from one pmf per reference day.
# The reference day of age `a` is `n - a`.
function _completeness_by_age(pmfs, n)
    return map(0:(n - 1)) do a
        pmf = _day_pmf(pmfs, n - a)
        sum(@view pmf[1:min(a + 1, end)])
    end
end
_day_pmf(pmfs::AbstractVector, t) = pmfs[t]
_day_pmf(pmfs::AbstractMatrix, t) = @view pmfs[:, t]

@doc raw"""
Correct an underlying observation model for **right-truncation** (not-yet-reported
counts), the EpiNow2-style CDF-scaling nowcast.

The infection → expected-observation pipeline produces ``Y_t = \mu_t``, the
expected *eventual* total for reference day `t`. At the present time `now` (taken
to be the last reference day, `now = n`) a reference day of age ``a = now - t`` has
only had a fraction ``F[a + 1]`` of its eventual total reported, where ``F`` is the
reporting-completeness CDF. The **expected observed-so-far** is therefore
``\mu_t \cdot F[a + 1]``, and conditioning the inner observation error on that —
rather than on the full ``\mu_t`` — corrects the right-truncation. Recent,
still-maturing reference days are automatically down-weighted, while the model's
`Y_t` remains the expected eventual total.

For a nowcast, `predict` from the same model with the completeness curve
``1 - F``, which draws the counts not yet reported, and add those to the counts
to date.

The modifier mirrors [`Ascertainment`](@ref): it wraps an inner observation model,
draws a length-`n` correction series from a **submodel**, transforms the
expected-observation vector, and delegates via `to_submodel(..., false)`. The
correction `cdf_model` is any component producing a length-`n` completeness curve
`F` (by age), which need not be monotonic. A [`ReportingCDF`](@ref) builds it
from a fixed or an estimated reporting delay.

The completeness is indexed by **age**: the most recent reference day (`t = n`,
age `0`) is scaled by `F[1]` and the oldest (`t = 1`, age `n - 1`) by `F[n]`, so
the age-indexed series is **reversed** onto the reference-day axis. A
fully-reported correction (all ones) leaves the inner model unchanged.

## Constructors

  - `RightTruncate(model, cdf_model)` — from an inner observation model and a
    correction component (a latent-role submodel producing the length-`n`
    completeness curve, e.g. a [`ReportingCDF`](@ref)).
  - `RightTruncate(model, distribution; max_delay, cutoff, width)` — wrap a
    continuous reporting-delay distribution in the default
    [`ReportingCDF`](@ref).
  - `RightTruncate(model, delay::UncertainDelay)` — estimate the reporting
    delay. The counts to date say little about it, so give it informative priors.
  - `RightTruncate(model, delay::ReportEffects)` — a delay with effects of the
    report day.
  - `RightTruncate(model, cdf::AbstractVector)` — wrap a precomputed completeness
    vector in a fixed [`ReportingCDF`](@ref).

# Arguments

  - `obs_model`: the [`RightTruncate`](@ref) model.
  - `y_t`: the observed-so-far series (or `missing` when simulating predictively).
  - `Y_t`: the expected *eventual*-total series.

# Examples
```jldoctest RightTruncate; output = false
using ComposableTuringIDModels, Distributions
obs = RightTruncate(NegativeBinomialError(), truncated(Normal(5.0, 2.0), 0.0, Inf))
mdl = as_turing_model(obs, missing, fill(100.0, 30))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the inner observation-error model the corrected expected observations
    are passed to.
  - `cdf_model`: the correction submodel producing the length-`n` reporting
    completeness curve (by age).
"""
struct RightTruncate{M <: AbstractObservationModel, C <: AbstractPriorModel} <:
    AbstractObservationModel
    "The inner observation-error model."
    model::M
    "The reporting-completeness correction submodel."
    cdf_model::C
end

function RightTruncate(
        model::AbstractObservationModel, distribution::ContinuousDistribution;
        kwargs...
    )
    return RightTruncate(model, ReportingCDF(distribution; kwargs...))
end

function RightTruncate(model::AbstractObservationModel, delay::_DrawnDelay)
    _check_one_estimated_delay(model)
    return RightTruncate(model, ReportingCDF(delay))
end

function RightTruncate(model::M, cdf::V) where {
        M <: AbstractObservationModel, V <: AbstractVector{<:Real},
    }
    return RightTruncate(model, ReportingCDF(cdf))
end

@model function as_turing_model(obs_model::RightTruncate, y_t, Y_t)
    _check_one_series(:RightTruncate, Y_t)
    n = length(Y_t)

    # Draw the reporting completeness `F` (by age) from the correction submodel.
    completeness ~ as_turing_submodel(obs_model.cdf_model, n)
    length(completeness) == n || throw(
        DimensionMismatch(
            "The reporting-completeness curve must have length " *
                "$n (the expected-observation series length); got " *
                "$(length(completeness))"
        )
    )

    # `completeness[a + 1]` is the completeness of a reference day of age `a`.
    # The most recent reference day is least complete and the oldest most
    # complete, so the age-indexed completeness is reversed onto the
    # reference-day axis as `scale[t] = completeness(age = n - t)`.
    scaled_Y_t = Y_t .* reverse(completeness)

    inner ~ as_turing_submodel(obs_model.model, y_t, scaled_Y_t)
    return (; y_t = inner.y_t, expected = inner.expected)
end

_estimates_delay(model::RightTruncate) =
    model.cdf_model isa ReportingCDF{<:_DrawnDelay} ||
    _estimates_delay(model.model)
