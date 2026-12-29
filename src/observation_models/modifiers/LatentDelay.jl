# Reporting-delay observation modifier: a ComposableRecurrences causal
# convolution of the expected observations with the delay PMF.

@doc raw"""
Apply a reporting delay to an underlying observation model.

The expected observations are convolved with the delay PMF before being passed
to the wrapped `model`.
Only time points with a full delay window are kept, so a delay PMF `pmf`
shortens the expected series by `length(pmf) - 1`.

The delay composes through the same constant-vs-process seam as every other
parameter, so it can be **fixed** (a known PMF, or a continuous distribution
discretised once at construction), **uncertain** (an [`UncertainDelay`](@ref)
whose distribution's parameters are prior slots, sampled and rediscretised per
draw so the delay is inferred), or **time-varying** (a delay that changes with
time). A time-varying delay is either a deterministic per-time sequence of PMFs or
an [`UncertainDelay`](@ref) with a process-valued parameter; it is applied with a
time-indexed convolution (one kernel per step). The delay of a day is that of
the reports arriving on it, and not of the infections that day. In a
[`ReportTriangle`](@ref) or a [`RightTruncate`](@ref) it is that of the
reference day. The uncertain and
process-valued cases thread their parameters through the same
[`as_turing_submodel`](@ref) seam every other component uses, so a prior on the
delay composes exactly like a prior anywhere else in the model.

## Constructors
  - `LatentDelay(model, pmf)` — from a fixed delay PMF (non-negative, sums to 1).
  - `LatentDelay(model, distribution; max_delay = nothing, cutoff = 1.0e-3,
    width = 1)` — discretise a fixed delay distribution once, with a
    primary event uniform over `width` (CensoredDistributions.jl).
    The delay runs to its upper bound when it has one, as a `truncated`
    distribution does, and otherwise until at most `cutoff` of it is left out.
    `max_delay` sets the longest delay kept, whatever the distribution, and one
    that leaves out more than `cutoff` is an error.
    The share left out is lost rather than spread over the delays kept.
    A distribution on whole days gives its own share of each day, such as a
    delay from `double_interval_censored` with an `interval` of one day.
  - `LatentDelay(model, pmfs::AbstractVector{<:AbstractVector})` — a deterministic
    time-varying delay from a per-time sequence of PMFs (one per time point, all
    the same length, each non-negative and summing to 1).
  - `LatentDelay(model, delay::UncertainDelay)` — an inferred delay whose
    distribution parameters carry priors; time-invariant when the parameters are
    `Distribution`s and time-varying when any is a process (see
    [`UncertainDelay`](@ref)).

## Fields

  - `model`: the wrapped observation model the delayed expected observations are
    passed to.
  - `delay`: the delay specification — the fixed delay PMF (a vector), the
    `ComposableRecurrences.Convolution` built from a delay distribution, a
    per-time sequence of PMFs, or an [`UncertainDelay`](@ref) component that
    samples the delay parameters and builds the PMF(s) per draw. A PMF is held
    as it was given, lag 0 first.

# Examples

A fixed delay:

```jldoctest LatentDelay; output = false
using ComposableTuringIDModels, Distributions
obs = LatentDelay(NegativeBinomialError(), truncated(Normal(5.0, 2.0), 0.0, Inf))
mdl = as_turing_model(obs, missing, fill(10, 30))
mdl()
nothing
# output
```

A fixed delay with an explicit horizon expressed on the distribution itself
(truncating above at 15, rather than passing `max_delay = 15` separately):

```jldoctest LatentDelay; output = false
bounded = LatentDelay(
    NegativeBinomialError(), truncated(Normal(5.0, 2.0), 0.0, 15.0)
)
length(bounded.delay.kernel)
nothing
# output
```

A deterministic time-varying delay — a PMF per time point (here sharpening over
time), all the same length:

```jldoctest LatentDelay; output = false
n = 30
pmfs = [(w = [0.6 - 0.01t, 0.3, 0.1 + 0.01t]; w ./ sum(w)) for t in 1:n]
tv = LatentDelay(PoissonError(), pmfs)
as_turing_model(tv, missing, fill(100.0, n))().y_t
nothing
# output
```
"""
struct LatentDelay{M <: AbstractObservationModel, D} <: AbstractObservationModel
    model::M
    delay::D

    function LatentDelay{M, D}(model, delay) where {M, D}
        return new{M, D}(model, delay)
    end
end

# Fixed PMF: validated and stored as given. A reversed PMF is still a valid
# one, so storing it reversed would make a PMF set into the slot convolve
# backwards with nothing to say so.
function LatentDelay(
        model::AbstractObservationModel, pmf::AbstractVector{<:Real}
    )
    _check_pmf(pmf)
    return LatentDelay{typeof(model), typeof(pmf)}(model, pmf)
end
function _check_pmf(pmf)
    all(>=(0), pmf) || throw(ArgumentError("Delay PMF must be non-negative"))
    isapprox(sum(pmf), 1) || throw(
        ArgumentError(
            "Delay PMF must sum to 1, but it sums to $(sum(pmf)). It is the " *
                "share at each delay and not the running total."
        )
    )
    return nothing
end

# Fixed distribution: discretise once at construction.
# The masses sum to less than one by the share past the last lag, so they are
# held as the operator they build and not as a PMF, which must sum to one.
function LatentDelay(
        model::AbstractObservationModel, distribution::UnivariateDistribution;
        kwargs...
    )
    return LatentDelay(model, _delay_operator(distribution; kwargs...))
end

function LatentDelay(model::AbstractObservationModel, delay::Convolution)
    return LatentDelay{typeof(model), typeof(delay)}(model, delay)
end

# A fixed delay distribution as a convolution from lag 0.
# `delay_lags` settles the number of lags here, once, so it is constant in a
# fit.
function _delay_operator(
        distribution; max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    lags = CR.delay_lags(distribution; max_delay, cutoff, width)
    return Convolution(distribution; lags, width)
end

# A deterministic time-varying delay is one PMF per time point, all the same
# length.
# Each is validated and the sequence is stored forward, then stacked into the
# `lags × time` kernel of a time-varying convolution in the `@model`.
function LatentDelay(
        model::AbstractObservationModel,
        pmfs::AbstractVector{<:AbstractVector{<:Real}}
    )
    !isempty(pmfs) || throw(
        ArgumentError("Delay PMF sequence must be non-empty")
    )
    d = length(first(pmfs))
    for pmf in pmfs
        all(>=(0), pmf) || throw(
            ArgumentError("Each delay PMF must be non-negative")
        )
        isapprox(sum(pmf), 1) || throw(
            ArgumentError("Each delay PMF must sum to 1")
        )
        length(pmf) == d || throw(
            DimensionMismatch("All delay PMFs must have the same length")
        )
    end
    return LatentDelay{typeof(model), typeof(pmfs)}(model, pmfs)
end

# Uncertain / process-valued delay: hold the component and sample it per draw.
function LatentDelay(model::AbstractObservationModel, delay::AbstractPriorModel)
    _check_one_estimated_delay(model)
    return LatentDelay{typeof(model), typeof(delay)}(model, delay)
end

# Every estimated delay is drawn as `delay`, so two in one chain need a prefix
# to tell them apart.
function _check_one_estimated_delay(model)
    _estimates_delay(model) && throw(
        ArgumentError(
            "the observation model already estimates a delay, and both would " *
                "be named `delay`. Give the inner one a name, such as " *
                "`PrefixObservationModel(model, \"Report\")`"
        )
    )
    return nothing
end
_estimates_delay(model::AbstractObservationModel) =
    any(_estimates_delay, wrapped_models(model))
_estimates_delay(model::LatentDelay) =
    model.delay isa AbstractPriorModel || _estimates_delay(model.model)

@doc raw"""
A delay whose distribution's **parameters are prior slots**, so the reporting
delay is inferred rather than fixed.

`UncertainDelay(family, params; max_delay, width)` describes a continuous delay distribution
`family(θ...)` whose positional parameters `θ` are drawn from the priors in
`params` (one prior per parameter). Each prior may be a bare `Distribution` (the
parameter is **constant** — uncertain but time-invariant) or a process (an
[`AbstractPriorModel`](@ref), e.g. a `RandomWalk`, so the parameter is
**time-varying**), through the same constant-vs-process seam every other component
uses. Each draw builds the discretised delay PMF, as a fixed delay does:

  - if every parameter is a `Distribution`, one time-invariant PMF is built and
    `as_turing_model(u::UncertainDelay)` returns it; and
  - if any parameter is a process, `as_turing_model(u::UncertainDelay, n)` builds
    one PMF **per time point** — each parameter is read at time `t` via
    [`at`](@ref) (a constant stays constant, a process path is indexed), so the
    delay, and its discretised PMF, varies with time. A time-varying delay needs a
    series length, so the no-`n` method raises an error.

The longest delay `max_delay` is **required** and fixed: it holds the PMF length
constant across draws and across time points (only the parameters vary), which the
convolution relies on.
The share of a drawn delay past `max_delay` is lost, so set it beyond the longest
delay the priors make likely.
A `max_delay` that loses more than `cutoff` of the delay is an error, checked at
the means of the priors only.
Other draws can lose more, and a delay with a process as a parameter is not
checked.
Set `cutoff = nothing` to lose a share on purpose.
`width` is the width of a lag.

The parameters are named `param1`, `param2` and so on, in the order of `params`,
under the name of the slot that holds the delay.
In a [`LatentDelay`](@ref) they are `delay.param1` and `delay.param2`.
Two estimated delays in one observation model need a
[`PrefixObservationModel`](@ref) around the inner one to tell them apart.

A delay that changes with time is discretised once for each time point.
When reports to a nowcast depend on the day they arrive, such as the day of the
week, use [`ReportEffects`](@ref), which discretises a fixed delay once.

## Constructor

  - `UncertainDelay(family, params; max_delay, width = 1, cutoff = 1.0e-3)` —
    `family` is a distribution
    constructor (e.g. `LogNormal`, `Gamma`) called as `family(θ...)`, and `params`
    is a vector or tuple of priors (a `Distribution` or a process), one per
    positional parameter of `family`.

## Fields

  - `params`: the priors for the delay distribution's positional parameters.
  - `family`: the distribution constructor built from the sampled parameters.
  - `max_delay`: the longest delay kept, which fixes the PMF length.
  - `width`: the width of a lag, in the delay's own unit.
  - `cutoff`: the share of the delay at the prior means that may be lost, or
    `nothing` for no check.

# Examples

An uncertain (time-invariant) delay whose `LogNormal` parameters carry priors:

```jldoctest UncertainDelay; output = false
using ComposableTuringIDModels, Distributions
delay = UncertainDelay(
    LogNormal, [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)];
    max_delay = 20)
obs = LatentDelay(NegativeBinomialError(), delay)
mdl = as_turing_model(obs, missing, fill(100.0, 40))
rand(mdl)
nothing
# output
```

A time-varying delay: the `LogNormal` meanlog is a `RandomWalk` (it drifts with
time) while the sdlog carries a constant prior:

```jldoctest UncertainDelay; output = false
using ComposableTimeSeries: RandomWalk
tv = UncertainDelay(
    LogNormal, [LatentSeries(RandomWalk()), truncated(Normal(0.4, 0.2), 0, Inf)];
    max_delay = 20)
tv_obs = LatentDelay(NegativeBinomialError(), tv)
as_turing_model(tv_obs, missing, fill(100.0, 40))().y_t
nothing
# output
```
"""
struct UncertainDelay{P <: Tuple, F, T <: Real, TV} <: AbstractPriorModel
    params::P
    family::F
    max_delay::T
    width::T
    cutoff::Union{Nothing, Float64}

    # The fields in declaration order, which is the form a field-wise rebuild
    # supplies and the keyword constructor below has no signature for.
    # `TV` is read off `params` rather than taken, so it cannot come to describe
    # parameters the delay no longer holds.
    function UncertainDelay(
            params::Union{AbstractVector, Tuple}, family, max_delay, width,
            cutoff::Union{Nothing, Real} = 1.0e-3
        )
        !isnothing(max_delay) || throw(
            ArgumentError(
                "UncertainDelay needs a fixed `max_delay` so the " *
                    "delay PMF length is constant across draws"
            )
        )
        width > 0 || throw(ArgumentError("width must be positive"))
        is_prior(p) = p isa Distribution || p isa AbstractPriorModel
        all(is_prior, params) || throw(
            ArgumentError(
                "Each UncertainDelay parameter must be a " *
                    "`Distribution` (constant → uncertain) or a process " *
                    "(an `AbstractPriorModel` → time-varying)"
            )
        )
        dmax, w = promote(float(max_delay), float(width))
        dmax >= w || throw(
            ArgumentError("max_delay can't be shorter than width")
        )
        # A process-valued parameter makes the delay time-varying; recorded as a
        # type parameter so the `LatentDelay` convolution branch stays
        # type-stable.
        tv = any(p -> p isa AbstractPriorModel, params)
        # Held as a `Tuple` so priors of different types keep their own
        # concrete types.
        ps = Tuple(params)
        tv || isnothing(cutoff) ||
            _check_kept_at_means(family, ps, dmax, w, cutoff)
        # The family reaches the field as `Type{F}`, not a `UnionAll`, so the
        # distribution it builds infers a concrete type, see `_family_type`.
        return new{typeof(ps), _family_type(family), typeof(dmax), tv}(
            ps, family, dmax, w, cutoff
        )
    end
end

function UncertainDelay(
        family, params::Union{AbstractVector, Tuple}; max_delay, width = 1,
        cutoff = 1.0e-3
    )
    return UncertainDelay(params, family, max_delay, width, cutoff)
end

# A prior with no mean, such as a Cauchy, gives no delay to check.
function _check_kept_at_means(family, priors, max_delay, width, cutoff)
    means = map(mean, priors)
    all(isfinite, means) || return nothing
    typical = family(means...)
    masses = CR.delay_masses(typical, _lag_count(max_delay, width); width)
    lost = 1 - sum(masses)
    lost <= cutoff || throw(
        ArgumentError(
            "`max_delay = $max_delay` loses $(round(lost; sigdigits = 2)) of " *
                "the delay at the means of its priors, $typical. Raise it, " *
                "or set `cutoff = nothing` to lose that share on purpose"
        )
    )
    return nothing
end

# The number of lags from 0 to the longest delay kept.
# A ratio within rounding of a whole number, such as `0.6 / 0.2`, is that
# number.
_uncertain_lags(u::UncertainDelay) = _lag_count(u.max_delay, u.width)
function _lag_count(max_delay, width)
    n = max_delay / width
    return ceil(Int, isapprox(n, round(n)) ? round(n) : n) + 1
end

# The masses of the delay a draw `θs` of the parameters gives.
function _drawn_masses(u::UncertainDelay, θs)
    return CR.delay_masses(u.family(θs...), _uncertain_lags(u); width = u.width)
end

# Draw the parameters one at a time, as `param1`, `param2`, ....
# Drawn together from a product distribution their gradient costs more than the
# rest of the delay.
# A `~` needs the names in the code, so there is a model for each number of
# parameters.
for N in 1:8
    names = [Symbol(:param, i) for i in 1:N]
    draws = [
        :($(names[i]) ~ as_turing_submodel(params[$i], n; prefix = true))
            for i in 1:N
    ]
    @eval @model function _draw_delay_params(params::NTuple{$N, Any}, n)
        $(draws...)
        return ($(names...),)
    end
end

# An all-constant delay gives a single time-invariant pmf, rebuilt and
# discretised per draw.
@model function as_turing_model(
        u::UncertainDelay{P, F, T, false}
    ) where {P, F, T}
    θs ~ to_submodel(_draw_delay_params(u.params, 1), false)
    return _drawn_masses(u, θs)
end

@doc raw"""
Sample a **constant-parameter** [`UncertainDelay`](@ref) over an axis,
returning the same pmf at every point.

Every parameter is a `Distribution` (uncertain but constant), so one pmf is
drawn and copied across the axis. This is
what lets a stratified renewal's generation-interval slot take a fully
constant `UncertainDelay`: drawn at `n_strata`, every stratum gets the same
(uncertain) interval, with no new component. Give one of the parameters a
[`Hierarchy`](@ref) instead for a **partially pooled** per-stratum interval —
that makes the delay time-varying (see the method below) rather than needing
this one.
"""
@model function as_turing_model(
        u::UncertainDelay{P, F, T, false}, n::Int
    ) where {P, F, T}
    # Drawn here and not through the method above, because one more model inside
    # another stops Julia inferring the log density.
    θs ~ to_submodel(_draw_delay_params(u.params, 1), false)
    pmf = _drawn_masses(u, θs)
    return [pmf for _ in 1:n]
end

# A time-varying delay yields a pmf per time point, so it needs a series length
# and cannot stand in for a single time-invariant pmf.
function as_turing_model(u::UncertainDelay{P, F, T, true}) where {P, F, T}
    throw(
        ArgumentError(
            "A time-varying UncertainDelay (a process-valued parameter) " *
                "yields a pmf per time point and needs a series length `n`; " *
                "it cannot be used where a single time-invariant pmf is " *
                "required (e.g. a Renewal generation interval)."
        )
    )
end

@doc raw"""
Sample a **time-varying** [`UncertainDelay`](@ref) as a length-`n` sequence of
delay pmfs.

Each parameter is drawn through the [`as_turing_submodel`](@ref) seam: a
`Distribution` parameter draws a scalar (constant across time), while a process
parameter (an [`AbstractPriorModel`](@ref)) draws a length-`n` path. The pmf at
time `t` is built from each parameter read at `t` via [`at`](@ref), so the delay
distribution — and its discretised pmf — varies with time. The fixed `max_delay`
keeps every pmf the same length.
"""
@model function as_turing_model(
        u::UncertainDelay{P, F, T, true}, n::Int
    ) where {P, F, T}
    params_t ~ to_submodel(_draw_delay_params(u.params, n), false)
    return _pmfs_over_time(u, params_t, n)
end

# The pmf at each time point.
# A function of its own, because a closure inside a model body captures a
# variable the model assigns twice and boxes it.
function _pmfs_over_time(u::UncertainDelay, params_t, n)
    return map(1:n) do t
        # `_at_all` reads each element at a static position, because indexing a
        # heterogeneous tuple with a runtime `i` would return a `Union` that
        # Enzyme's type analysis rejects.
        θs = _at_all(params_t, t)
        _drawn_masses(u, θs)
    end
end

# Read every drawn parameter at time `t`, one static tuple position at a time.
_at_all(::Tuple{}, t) = ()
function _at_all(params::Tuple, t)
    return (at(first(params), t), _at_all(Base.tail(params), t)...)
end

# The length of an expected series along its time axis, which is the last axis
# of a stratified `strata × time` matrix and the only axis of a vector.
_time_length(Y_t::AbstractVector) = length(Y_t)
_time_length(Y_t::AbstractMatrix) = size(Y_t, 2)

# A modifier with one value per time point does not say which stratum each
# value is for.
_check_one_series(name, Y_t) = nothing
function _check_one_series(name, Y_t::AbstractMatrix)
    throw(
        ArgumentError(
            "$name takes one series but was given $(size(Y_t, 1)) strata. " *
                "Use `SplitObservations($name(...))` to apply it to each one."
        )
    )
end

# Whether a `delay` field yields per-time kernels or a single time-invariant
# pmf.
# Dispatched on the field type so the `LatentDelay` convolution branch is
# type-stable, with no runtime `isa` on sampled values.
_delay_timevarying(::AbstractVector{<:Real}) = false
_delay_timevarying(::AbstractVector{<:AbstractVector{<:Real}}) = true
_delay_timevarying(::AbstractPriorModel) = false
_delay_timevarying(::UncertainDelay{P, F, T, TV}) where {P, F, T, TV} = TV

function as_turing_model(obs_model::LatentDelay, y_t, Y_t)
    return _latent_delay(obs_model, obs_model.delay, y_t, Y_t)
end

# A `missing` series is passed down as it is, so the component that scores it
# sizes it from the convolved series it actually reads.
# Sizing it here instead would simulate a series as long as the input, with the
# lead-in at its head coming back as `missing` rather than not coming back at
# all.
#
# An aggregation is the exception, because its reporting windows are read off
# the length of `y_t` and it right-aligns a shorter `Y_t` against them.
# It needs the series on the input calendar, which sizing it here supplies.
#
# A stratified expected series is `strata × time`, and the delay acts along the
# time axis of each stratum, so `n` is the time length, not the length of the
# flattened array.
function _delay_input(obs_model::LatentDelay, y_t, Y_t)
    if ismissing(y_t) && _needs_input_calendar(obs_model.model)
        y_t = Vector{Missing}(missing, length(Y_t))
    end
    return y_t, _time_length(Y_t)
end

# The expected series after a delay, from one pmf per time point.
# Only the times with a full delay window, `d:n`, are reported.
# Column `t` of the `lags × time` kernel weights the inputs reaching time `t`.
function _delayed(pmfs::AbstractVector{<:AbstractVector{<:Real}}, Y_t, n)
    length(pmfs) == n || throw(
        DimensionMismatch(
            "a delay given day by day needs one PMF for each step of the " *
                "series it delays, which is the observations plus the " *
                "longest delay: $n are needed but $(length(pmfs)) were given"
        )
    )
    d = length(first(pmfs))
    _check_delay_length(d, n)
    return Convolution(TimeVarying(reduce(hcat, pmfs)))(Y_t; start = d)
end

# The expected series after a delay, from a single pmf, which is the fast path.
_delayed(pmf::AbstractVector{<:Real}, Y_t, n) =
    _delayed(Convolution(pmf), Y_t, n)
function _delayed(delay::Convolution, Y_t, n)
    d = CR.nlags(delay)
    _check_delay_length(d, n)
    return delay(Y_t; start = d)
end

function _check_delay_length(d, n)
    d <= n || throw(
        ArgumentError(
            "The delay PMF must be no longer than the observation vector"
        )
    )
    return nothing
end

# A fixed delay samples nothing, so it adds no model level: the inner model is
# built on the delayed expected series directly.
# A model that wrapped the inner one as a submodel would repeat itself in the
# call chain whenever delays nest, and the compiler's recursion limit then
# makes the whole objective infer `Any`.
function _latent_delay(
        obs_model::LatentDelay, spec::Union{AbstractVector, Convolution}, y_t,
        Y_t
    )
    y_t, n = _delay_input(obs_model, y_t, Y_t)
    return as_turing_model(obs_model.model, y_t, _delayed(spec, Y_t, n))
end

# A delay with priors draws its pmf (or one per time point) first.
# `_delay_timevarying` is a compile-time-constant trait on the `delay` field
# type, so the branch is type-stable.
@model function _latent_delay(
        obs_model::LatentDelay, spec::AbstractPriorModel, y_t, Y_t
    )
    y_t, n = _delay_input(obs_model, y_t, Y_t)
    if _delay_timevarying(spec)
        delay ~ as_turing_submodel(spec, n; prefix = true)
    else
        delay ~ as_turing_submodel(spec; prefix = true)
    end
    inner ~ as_turing_submodel(obs_model.model, y_t, _delayed(delay, Y_t, n))
    return (; y_t = inner.y_t, expected = inner.expected)
end

# As a generation time it starts at day 0, as one given as a distribution does.
_drawn_interval(::UncertainDelay, masses) = _from_day_zero(_stack_pmfs(masses))
