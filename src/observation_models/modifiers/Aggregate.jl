# Aggregation observation modifier (sum expected observations over reporting
# windows).

# Scatter the predictions for the present time points back into a length-`n`
# vector, zero where not present.
# The predictions are the last windows, as in every other observation chain.
# There are fewer than the present windows when a delay leaves the first ones
# uncovered, which stay at zero, and more when the series starts before the
# data.
function _return_aggregate(pred_obs, idx, n)
    k = min(length(pred_obs), length(idx))
    agg_obs = zeros(eltype(pred_obs), n)
    agg_obs[idx[(end - k + 1):end]] = pred_obs[(end - k + 1):end]
    return agg_obs
end

# The data an `Aggregate` returns, zero on the days without a report.
# Data with gaps is read from the carrier it came in, because Enzyme cannot
# compile a copy of a series that holds `missing`.
_return_reports(y_t, pred_obs, idx, n) = _return_aggregate(pred_obs, idx, n)
_return_reports(y_t::NamedTuple, pred_obs, idx, n) =
    _return_reports(y_t.y, pred_obs, idx, n)
function _return_reports(y_t::MissingObservations, _, idx, n)
    reported = in(idx).(1:n)
    return _restore_missing(
        MissingObservations(y_t.value .* reported, y_t.present .| .!reported)
    )
end

@doc raw"""
Aggregate the expected observations of an underlying model over reporting windows.

Each entry of `aggregation` gives the window length to sum over at the
corresponding (broadcast) time point, and `present` (derived as
`aggregation .!= 0`) marks the time points that are reported. The aggregation and
presence vectors are broadcast to the observation length with
[`RepeatEach`](@ref), the expected observations are summed over each window, the
inner `model` is applied to the present windows, and the predictions are scattered
back into a full-length vector (zeros elsewhere).

Because the outermost modifier is applied first, the nesting of a
[`LatentDelay`](@ref) decides the units the delay is measured in.
`Aggregate(LatentDelay(model, pmf), aggregation)` sums into windows and then
convolves, so the delay is in *windows*, while `LatentDelay(Aggregate(model, aggregation), pmf)` delays the
daily series before summing, so the delay is in *time points*.

An [`IDModel`](@ref) starts its infections early enough to fill every window in
the data, whether for a delay or for a first window that reaches back before day
1. The pattern of windows is taken to repeat before the data.
Used by itself, an `Aggregate` sums what it is given. A window with no expected
values is not scored, and one partly covered is scored on what is there.

In an [`IDModel`](@ref) the first entry of `aggregation` is for the first
observation, and an effect inside the aggregation counts windows from the first
one.

An error model of probabilities, such as a [`BinomialError`](@ref), is refused,
because a sum of daily probabilities is not one.
Where the trials are the same every day, a [`TransformObservationModel`](@ref)
that divides by the length of the window gives the probability over it.

# Arguments

  - `ag`: the [`Aggregate`](@ref) model.
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest Aggregate; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: Aggregate
obs = Aggregate(PoissonError(), [0, 0, 0, 0, 0, 0, 7])
mdl = as_turing_model(obs, missing, fill(10.0, 14))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the underlying observation model applied to the aggregated windows.
  - `aggregation`: the per-period window lengths (`0` marks an unreported point).
  - `present`: the boolean presence mask (`aggregation .!= 0`).
"""
struct Aggregate{
        M <: AbstractObservationModel, A <: AbstractVector{<:Int},
        P <: AbstractVector{<:Bool},
    } <: AbstractObservationModel
    "The underlying observation model."
    model::M
    "The per-period aggregation window lengths."
    aggregation::A
    "The boolean presence mask."
    present::P

    function Aggregate(
            model::M,
            aggregation::A
        ) where {
            M <: AbstractObservationModel, A <: AbstractVector{<:Int},
        }
        all(>=(0), aggregation) || throw(
            ArgumentError(
                "each entry of `aggregation` is the number of time points " *
                    "its report covers, so none can be negative"
            )
        )
        _scores_probability(model) && throw(
            ArgumentError(
                "Aggregate sums the expected values of each window, and a " *
                    "sum of daily probabilities is not a probability. Its " *
                    "mean over the window needs the trials of each day. Use " *
                    "a `TransformObservationModel` below the `Aggregate` to " *
                    "turn each sum into a probability."
            )
        )
        present = aggregation .!= 0
        return new{M, A, typeof(present)}(model, aggregation, present)
    end
end

# The form a field-wise rebuild supplies, which the public constructor has no
# signature for because it takes fewer arguments than the struct has fields.
# `present` is derived here too rather than taken. See `rewrap`'s docstring.
Aggregate(model, aggregation, _present) = Aggregate(model, aggregation)

function Aggregate(; model::M, aggregation::A) where {
        M <: AbstractObservationModel, A <: AbstractVector{<:Int},
    }
    return Aggregate(model, aggregation)
end

# Whether the expected values reach an error model as probabilities.
_scores_probability(::BinomialError) = true
_scores_probability(::ObservationError{<:Type{<:Beta}}) = true
_scores_probability(model::AbstractObservationModel) =
    any(_scores_probability, wrapped_models(model))

# The number of time points in the data, and the data on the reporting days.
# Data with several fields, such as a binomial's `y` and `N`, is read from each
# field that has a value per time point.
_n_reports(y_t, Y_t) = length(y_t)
_n_reports(y_t::NamedTuple, Y_t) =
    ismissing(y_t.y) ? length(Y_t) : length(y_t.y)
_reports(y_t, present) = y_t[present]
_reports(y_t::NamedTuple, present) = map(y_t) do values
    values isa Union{Missing, Number} ? values : values[present]
end

# The length of the window reported on day `t`, or zero for none.
# The pattern starts on day 1 and repeats in both directions.
_window(ag::Aggregate, t) = ag.aggregation[mod1(t, length(ag.aggregation))]

# The days that report a window with expected values to sum, from an expected
# series that starts `before` days ahead of the data.
# A window ahead of the data is there for a delay inside the aggregation to
# read, so it has to be covered in full.
# One in the data is kept if any of it is covered.
# With none of it covered its sum would be an exact zero, which says that no
# counts are expected and not that nothing is known.
function _covered_windows(ag::Aggregate, n, before)
    return filter((1 - before):n) do t
        window = _window(ag, t)
        window > 0 && (t > 0 || t - window >= -before)
    end
end

@model function as_turing_model(ag::Aggregate, y_t, Y_t)
    if ismissing(y_t)
        y_t = Vector{Missing}(missing, length(Y_t))
    end
    n = _n_reports(y_t, Y_t)
    present = _present_mask(ag, n)
    idx = findall(present)
    # `Y_t` ends on the last day of the data, and `before` is how many days it
    # starts ahead of the first.
    # A longer delay outside than the series covers makes it negative.
    before = length(Y_t) - n
    scored = _covered_windows(ag, n, before)
    any(>(0), scored) || throw(
        ArgumentError(
            "Every reporting window ends before the start of the " *
                "expected observations, so there is nothing to " *
                "score. Shorten the delay applied outside the " *
                "aggregation, or lengthen the series."
        )
    )
    ends = scored .+ before
    starts = [max(1, e - _window(ag, t) + 1) for (e, t) in zip(ends, scored)]
    agg_Y_t = CR.window_sums(Y_t, starts, ends)
    inner ~ as_turing_submodel(
        ag.model, _reports(y_t, present), agg_Y_t
    )
    # Scatter counts and means back into length-`n` vectors (zeros where
    # absent).
    y_t = _return_reports(y_t, inner.y_t, idx, n)
    expected = _return_aggregate(inner.expected, idx, n)
    return (; y_t, expected)
end
