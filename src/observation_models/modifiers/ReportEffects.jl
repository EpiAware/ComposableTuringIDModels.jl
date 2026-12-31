# Report day effects on a reporting delay, for the two nowcasting models.

@doc raw"""
A reporting delay with effects of the **report day**, such as fewer reports at
weekends.

A [`ReportTriangle`](@ref) or a [`RightTruncate`](@ref) takes it in place of its
delay.
The effects act on the discrete hazard of the delay, which is the chance that an
event not reported yet is reported on a given day.
With ``h_{t,d}`` the hazard at delay ``d`` of reference day ``t`` and
``\beta_s`` the effect of report day ``s``,

```math
\operatorname{logit}(h^{*}_{t,d}) = \operatorname{logit}(h_{t,d}) + \beta_{t+d}.
```

A positive effect brings reports forward to that day, and a negative one puts
them off to later days.
Every event is reported by the longest delay, which takes any share of the delay
past it.
The delay of each reference day therefore adds up to one.

`report_day` is any latent process, drawn over the days from the first reference
day to the last report of the last one:

| Effect | `report_day` |
|:--|:--|
| Day of the week | `broadcast_dayofweek(HierarchicalNormal(); link = identity)` |
| A holiday on day 12 | `broadcast_window(HierarchicalNormal(), 12:12)` |
| Drift over time | `LatentSeries(RandomWalk())` |

It is on the logit scale, so give [`broadcast_dayofweek`](@ref)
`link = identity`.
Its default gives effects that multiply.
Days after the last report have no data, so their effects come from the prior.

The parameters are named `delay.…` for the delay and `delay.report_day.…` for the
effects.

# Arguments

  - `delay`: the delay before the effects, as [`ReportTriangle`](@ref) takes it: a
    pmf, a distribution or an [`UncertainDelay`](@ref).

# Keyword Arguments

  - `report_day`: the latent process that gives the effects.
  - `max_delay`, `cutoff`, `width`: how a distribution is discretised, as for
    [`LatentDelay`](@ref).

# Examples
```jldoctest ReportEffects; output = false
using ComposableTuringIDModels, Distributions
delay = ReportEffects(
    truncated(LogNormal(1.0, 0.5); upper = 10);
    report_day = broadcast_dayofweek(HierarchicalNormal(); link = identity))
obs = ReportTriangle(NegativeBinomialError(), delay)
rand(as_turing_model(obs, missing, fill(50.0, 15)))
nothing
# output
```

## Fields

  - `delay`: the delay before the effects.
  - `report_day`: the latent process that gives the effects.
"""
struct ReportEffects{D, E <: AbstractPriorModel} <: AbstractPriorModel
    "The delay before the effects."
    delay::D
    "The latent process that gives the effects."
    report_day::E

    function ReportEffects(delay, report_day)
        base = _reporting_delay(delay)
        effects = path_prior(report_day)
        return new{typeof(base), typeof(effects)}(base, effects)
    end
end

function ReportEffects(delay; report_day, kwargs...)
    return ReportEffects(_reporting_delay(delay; kwargs...), report_day)
end

# The delay of a reporting triangle or of its totals, as the component holds it.
# A fixed one is a pmf, or the operator built from a distribution, whose masses
# sum to less than one by the share past the last lag.
function _reporting_delay(distribution::UnivariateDistribution; kwargs...)
    return _delay_operator(distribution; kwargs...)
end
function _reporting_delay(pmf::AbstractVector{<:Real})
    _check_pmf(pmf)
    return pmf
end
_reporting_delay(delay::Union{Convolution, UncertainDelay, ReportEffects}) =
    delay
function _reporting_delay(delay)
    throw(
        ArgumentError(
            "a reporting delay is a pmf, a distribution, an UncertainDelay " *
                "or ReportEffects; got a $(nameof(typeof(delay)))"
        )
    )
end

_longest_delay(pmf::AbstractVector) = length(pmf) - 1
_longest_delay(delay::Convolution) = CR.nlags(delay) - 1
_longest_delay(u::UncertainDelay) = _uncertain_lags(u) - 1
_longest_delay(m::ReportEffects) = _longest_delay(m.delay)

# The pmf of a delay over `n` reference days, or one for each of them.
# A fixed delay has nothing to draw.
_delay_model(delay::AbstractPriorModel, n) = as_turing_model(delay, n)
_delay_model(pmf::AbstractVector, n) = _fixed_delay(pmf)
_delay_model(delay::Convolution, n) = _fixed_delay(delay.kernel)
@model _fixed_delay(pmf) = pmf

@model function as_turing_model(m::ReportEffects, n::Int)
    pmf ~ to_submodel(_base_delay(m.delay, n), false)
    report_day ~ as_turing_submodel(
        m.report_day, n + _longest_delay(m); prefix = true
    )
    return _with_report_effects(pmf, report_day, n)
end

# A delay that does not change is drawn once and not once for each day.
_base_delay(delay, n) = _delay_model(delay, n)
_base_delay(delay::UncertainDelay{<:Any, <:Any, <:Any, false}, n) =
    as_turing_model(delay)

# One pmf for each reference day `t`, whose report at delay `d` falls on day
# `t + d`.
# They are the columns of a matrix when the days share a delay, so its hazard is
# worked out once.
function _with_report_effects(pmf::AbstractVector{<:Real}, effects, n)
    by_day = [effects[t + d - 1] for d in eachindex(pmf), t in 1:n]
    return apply_hazard_effects(pmf, by_day)
end
function _with_report_effects(pmfs, effects, n)
    return map(1:n) do t
        days = t:(t + length(pmfs[t]) - 1)
        apply_hazard_effects(pmfs[t], @view effects[days])
    end
end

daily_slots(::ReportEffects) = (:delay, :report_day)
# The effects run past the last reference day by the longest delay, and only the
# days before the first observation move them.
function _from_first_observation(m::ReportEffects, observations)
    delay = _from_first_observation(m.delay, observations)
    report_day = _from_first_observation(
        m.report_day, observations + _longest_delay(m)
    )
    return ReportEffects(delay, report_day)
end

function LatentDelay(::AbstractObservationModel, ::ReportEffects)
    throw(
        ArgumentError(
            "a LatentDelay cannot take ReportEffects. Give them to a " *
                "ReportTriangle or a RightTruncate."
        )
    )
end

# A delay with something to draw, which gives a pmf for each reference day.
const _DrawnDelay = Union{UncertainDelay, ReportEffects}
