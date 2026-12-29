# Right-truncation correction observation modifier (nowcasting): scale the
# expected eventual totals by the share reported so far.

@doc raw"""
Correct an underlying observation model for **right-truncation** (not-yet-reported
counts).

The expected series ``Y_t`` is the total each reference day ends up with.
On the last day `n`, a reference day `t` has had only the reports with a delay of
up to `n - t` days, a share ``F(n - t)`` of them.
The inner model is scored against ``Y_t F(n - t)``, so the drop in the last few
days is put down to the delay and not to fewer infections.

For a nowcast, draw the counts not yet reported from the same fit, with
``Y_t (1 - F(n - t))`` as their expected value, and add them to the counts to
date.
A [`TransformObservationModel`](@ref) sets that expected value.

If a parameter of the delay is a process, each reference day has its own delay.

## Constructors

  - `RightTruncate(model, pmf)` — from the share of reports at each delay, from a
    delay of 0 on (non-negative, sums to 1).
  - `RightTruncate(model, distribution; max_delay, cutoff, width)` — from a
    distribution, read as [`LatentDelay`](@ref) reads it.
  - `RightTruncate(model, delay::UncertainDelay)` — estimate the reporting
    delay. The counts to date say little about it, so give it informative priors.
    Its parameters are named `delay.…` in a chain.
  - `RightTruncate(model, delay::ReportEffects)` — a delay with effects of the
    report day.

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
  - `delay`: the reporting delay.
"""
struct RightTruncate{M <: AbstractObservationModel, D} <:
    AbstractObservationModel
    "The inner observation-error model."
    model::M
    "The reporting delay."
    delay::D

    function RightTruncate(
            model::M, delay
        ) where {M <: AbstractObservationModel}
        held = _reporting_delay(delay)
        held isa _DrawnDelay && _check_one_estimated_delay(model)
        return new{M, typeof(held)}(model, held)
    end
end

function RightTruncate(
        model::AbstractObservationModel, distribution::UnivariateDistribution;
        kwargs...
    )
    return RightTruncate(model, _reporting_delay(distribution; kwargs...))
end

@model function as_turing_model(obs_model::RightTruncate, y_t, Y_t)
    _check_one_series(:RightTruncate, Y_t)
    n = length(Y_t)
    delay ~ to_submodel(_delay_model(obs_model.delay, n))
    so_far = Y_t .* _share_reported(delay, n)
    inner ~ as_turing_submodel(obs_model.model, y_t, so_far)
    return (; y_t = inner.y_t, expected = inner.expected)
end

# The share of each reference day `t` reported by day `n`.
# A fixed delay leaves nothing to report after its longest delay.
function _share_reported(pmf::AbstractVector{<:Real}, n)
    share = cumsum(pmf)
    return map(1:n) do t
        n - t < length(share) ? share[n - t + 1] : one(eltype(share))
    end
end
function _share_reported(pmfs, n)
    return map(1:n) do t
        pmf = _day_pmf(pmfs, t)
        sum(@view pmf[1:min(n - t + 1, end)])
    end
end
_day_pmf(pmfs::AbstractVector, t) = pmfs[t]
_day_pmf(pmfs::AbstractMatrix, t) = @view pmfs[:, t]

_estimates_delay(model::RightTruncate) =
    model.delay isa _DrawnDelay || _estimates_delay(model.model)
