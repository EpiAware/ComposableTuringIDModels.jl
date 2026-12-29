# What data an observation chain needs, and how much of the infection series its
# delays consume before it scores anything.
# Structural accessors over an assembled observation model, with no sampling and
# no data beyond its shape.

@doc raw"""
The number of leading time points an observation model consumes before it scores
anything — the chain's **lead-in**.

Each [`LatentDelay`](@ref) convolves the expected series with a delay PMF and
returns a series shorter by `length(pmf) - 1`, because the head of a convolution
is only partially observed. The lead-in is what those delays cost, summed down
the chain.

[`as_turing_model`](@ref) adds it to the series it builds, so `n` is the number
of observations and a caller never does this arithmetic. Reading it back is for
saying *why* a model runs its infection process over more time points than the
data covers:

```julia
mdl = as_turing_model(model, y, length(y))   # infections run for
                                             # length(y) + observation_lead_in(model)
```

The walk is structural, over [`wrapped_models`](@ref): a modifier that preserves
the series length ([`Ascertainment`](@ref), [`RightTruncate`](@ref),
[`TransformObservationModel`](@ref), [`ReportTriangle`](@ref),
[`PrefixObservationModel`](@ref), [`RecordExpectedObs`](@ref)) passes its inner
model's lead-in through unchanged.

## SplitObservations streams

[`SplitObservations`](@ref) runs its streams in parallel off one expected series, so their
lead-ins do not add up. Streams that consume the same amount report that shared
lead-in as a single number. Streams that consume different amounts (a short
infection→report delay beside a long infection→death one) have no single answer,
so the lead-in comes back as a `NamedTuple` keyed by stream. The series is then
built to cover the deepest of them.

## Aggregations

An [`Aggregate`](@ref) needs the days its first window covers.
A delay *inside* it is counted in windows, so it also needs the days of that
many windows before the data, with the pattern of windows repeated back.
A delay *outside* it is counted in days, as usual.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).

# Examples
```jldoctest observation_lead_in; output = false
using ComposableTuringIDModels, Distributions
obs = LatentDelay(LatentDelay(PoissonError(), fill(1 / 15, 15)), fill(1 / 30, 30))
observation_lead_in(obs)
nothing
# output
```

Streams with different delays report one lead-in each:

```jldoctest observation_lead_in; output = false
streams = SplitObservations((
    cases = LatentDelay(PoissonError(), fill(1 / 5, 5)),
    deaths = LatentDelay(PoissonError(), fill(1 / 20, 20))))
observation_lead_in(streams)
nothing
# output
```
"""
function observation_lead_in end

# The single observation model a component wraps, or `nothing` for one that
# consumes the expected series itself.
# Read through the traversal seam, so a new length-preserving modifier needs no
# accessor of its own.
# A `SplitObservations` is not a link in a chain, so every walk below gives it
# its own
# method.
_wrapped_model(model::AbstractObservationModel) = _single_wrapped(
    wrapped_models(model)
)

_single_wrapped(::Tuple{}) = nothing
_single_wrapped(wrapped::Tuple{Any}) = only(wrapped)
_single_wrapped(::Tuple) = nothing

# Default: a component consumes nothing of its own, so its lead-in is that of
# the observation model it wraps, passed straight through.
function observation_lead_in(model::AbstractObservationModel)
    inner = _wrapped_model(model)
    return inner === nothing ? 0 : observation_lead_in(inner)
end

# Add a component's own lead-in to the one it wraps.
# The wrapped side is a plain count until a `SplitObservations` with unequal
# streams reports
# one per stream, after which the surrounding chain's lead-in is added to every
# stream.
_add_lead_in(a::Int, b::Int) = a + b
_add_lead_in(a::Int, b::NamedTuple) = map(x -> _add_lead_in(a, x), b)

# A delay consumes the head of its convolution, on top of whatever it wraps.
function observation_lead_in(model::LatentDelay)
    return _add_lead_in(
        _delay_lead_in(model.delay), observation_lead_in(model.model)
    )
end

# The lead-in of a delay specification is one less than the length of the PMF it
# convolves with.
# Every supported specification fixes that length before any parameter is drawn.
# An `UncertainDelay` fixes it with its `max_delay` and `width`, which is why
# `max_delay` is required.
_delay_lead_in(pmf::AbstractVector{<:Real}) = length(pmf) - 1
_delay_lead_in(pmfs::AbstractVector{<:AbstractVector{<:Real}}) =
    _delay_lead_in(first(pmfs))
_delay_lead_in(delay::Convolution) = CR.nlags(delay) - 1
_delay_lead_in(u::UncertainDelay) = _uncertain_lags(u) - 1

# Anything else is a delay component whose PMF length is not knowable before it
# is sampled.
# Say so rather than returning a zero that would silently drop observations.
function _delay_lead_in(spec)
    throw(
        ArgumentError(
            "The lead-in of a $(nameof(typeof(spec))) delay cannot be " *
                "read before it is sampled. Use a fixed PMF, a per-time " *
                "sequence of PMFs, or an `UncertainDelay` (whose " *
                "`max_delay` fixes the PMF length)."
        )
    )
end

# A `SplitObservations`'s streams are parallel branches of one expected series,
# so they
# share a lead-in rather than accumulating one.
# Streams that consume the same amount report it once.
# Streams that consume different amounts report one lead-in each, because no
# single number describes them all.
function observation_lead_in(model::SplitObservations)
    model.streams isa NamedTuple || return observation_lead_in(model.streams)
    lead_ins = map(observation_lead_in, model.streams)
    return allequal(values(lead_ins)) ? first(values(lead_ins)) : lead_ins
end

# The days before day 1 that the windows reach, for every window of the first
# period and then for the windows before the data that a delay inside reads.
function observation_lead_in(model::Aggregate)
    any(model.present) || return 0
    reach(t) = _window(model, t) > 0 ? _window(model, t) - t : 0
    lead_in = maximum(reach, 1:length(model.aggregation); init = 0)
    windows = _max_lead_in(observation_lead_in(model.model))
    t = 0
    while windows > 0
        lead_in = max(lead_in, reach(t))
        windows -= _window(model, t) > 0
        t -= 1
    end
    return max(lead_in, 0)
end

# The lead-in the infection series has to cover.
# A `SplitObservations`'s streams consume theirs in parallel, so the series must
# be long
# enough for the deepest of them.
_series_lead_in(model) = _max_lead_in(observation_lead_in(model))

_max_lead_in(lead_in::Int) = lead_in
_max_lead_in(lead_in::NamedTuple) = maximum(values(lead_in))

# The observation chain a requirements report runs over.
# A bare observation model is its own chain.
# The composed wrappers hand theirs over, with their methods beside the types in
# `compose.jl` and `IDProblem.jl`.
_observation_chain(model::AbstractObservationModel) = model

# The per-stream observation models a chain fans out to, or `nothing` when it
# scores a single series.
# Follows the same structural path as `observation_lead_in`, so a report is
# keyed by the same streams.
_stream_models(m::AbstractObservationModel) = _stream_models(_wrapped_model(m))

# The walk reached the component that consumes the expected series without
# meeting a `SplitObservations`, so there is one stream and nothing to key a
# report by.
_stream_models(::Nothing) = nothing

# A strata template is one model replicated across streams the data names, so
# there are no per-stream models to key a report by either.
_stream_models(
    m::SplitObservations
) = m.streams isa NamedTuple ? m.streams : nothing

# The model that scores the stream `name`, or `nothing` for a chain with one
# series or without that stream.
_stream_model(m::AbstractObservationModel, name) =
    _stream_model(_wrapped_model(m), name)
_stream_model(::Nothing, name) = nothing
function _stream_model(m::SplitObservations, name)
    m.streams isa NamedTuple || return m.streams
    return get(m.streams, name, nothing)
end

@doc raw"""
What a single observation stream requires of the data supplied for it.

## Fields

  - `name`: the stream's name, or `:y_t` for a model scoring a single series.
  - `n_required`: how long the supplied series should be along its own axis —
    time points, or reference days for a [`ReportTriangle`](@ref). This is the
    `n` the model was asked for.
  - `n_max`: the most this stream can score. It exceeds `n_required` only for a
    [`SplitObservations`](@ref) stream whose chain consumes a shorter lead-in than its
    neighbours: one series serves every stream, so it is long enough for the
    deepest, and a shallower stream is handed extra leading expected values it
    can score if earlier data happens to exist.
  - `n_scored`: how many of the expected values enter the likelihood. Equal to
    `n_max` except under an [`Aggregate`](@ref), which scores one value per
    reporting window and ignores the days between.
  - `lead_in`: the time points this stream's chain consumes (see
    [`observation_lead_in`](@ref)). Reported for explanation; it is already
    covered by the series [`as_turing_model`](@ref) builds.
  - `shape`: the shape the data takes — `:series` (one entry per time point) or
    `:triangle` (a reference-day × delay matrix).
  - `alignment`: `:right` when the stream right-aligns its data against its
    expected series, so a shorter series is scored at the end and the earlier
    expected values are unobserved; `:exact` when it does not
    ([`Aggregate`](@ref)), so the lengths must match.
  - `fields`: the fields the scoring model reads when it needs more than the
    counts, e.g. `(:y, :N)` for [`BinomialError`](@ref); empty when a plain
    series is enough.
  - `n_supplied`: the length of the supplied series, or `nothing` when the
    requirements were asked for without data. It counts positions in the
    series, so one that is wholly `missing` reports its length rather than
    `nothing`.
"""
struct StreamRequirement
    "The stream's name, or `:y_t` for a single series."
    name::Symbol
    "The length the supplied series should have along its own axis."
    n_required::Int
    "The most this stream can score."
    n_max::Int
    "How many of the expected values enter the likelihood."
    n_scored::Int
    "The time points this stream's chain consumes."
    lead_in::Int
    "The shape the data takes: `:series` or `:triangle`."
    shape::Symbol
    "Whether the stream right-aligns its data (`:right`) or not (`:exact`)."
    alignment::Symbol
    "The fields the scoring model reads, when it needs more than the counts."
    fields::Tuple{Vararg{Symbol}}
    "The length of the supplied series, or `nothing` without data."
    n_supplied::Union{Int, Nothing}
end

# A stream is satisfied when every observation supplied for it is scored.
# A right-aligning stream scores the last `n_max` it is given, so anything up to
# that is covered and more than that would drop the head.
# A stream that does not right-align has to match exactly.
# Asking without data satisfies nothing and fails nothing.
function _stream_fits(r::StreamRequirement)
    r.n_supplied === nothing && return true
    r.alignment === :exact && return r.n_supplied == r.n_max
    return r.n_supplied <= r.n_max
end

@doc raw"""
What data a model needs, stream by stream.

## Fields

  - `n`: the number of observations the model was asked for.
  - `series_length`: the length of the infection series built internally —
    `n` plus the deepest chain's lead-in.
  - `streams`: one [`StreamRequirement`](@ref) per observation stream.

Indexing by stream name returns that stream's requirement, and iterating runs
over the streams in order.
"""
struct DataRequirements
    "The number of observations the model was asked for."
    n::Int
    "The length of the infection series built internally."
    series_length::Int
    "One requirement per observation stream."
    streams::Vector{StreamRequirement}
end

Base.getindex(r::DataRequirements, name::Symbol) = _stream_named(r, name)
Base.getindex(r::DataRequirements, i::Integer) = r.streams[i]
Base.iterate(r::DataRequirements, state...) = iterate(r.streams, state...)
Base.length(r::DataRequirements) = length(r.streams)
Base.eltype(::Type{DataRequirements}) = StreamRequirement

function _stream_named(r::DataRequirements, name::Symbol)
    i = findfirst(s -> s.name === name, r.streams)
    i === nothing && throw(
        KeyError(name)
    )
    return r.streams[i]
end

@doc raw"""
Whether a dataset fits a model: a straight yes or no.

`true` when every observation supplied would be scored. A stream that
right-aligns its data (any but an [`Aggregate`](@ref)) is satisfied by
anything up to the number of expected values it is handed, because a shorter
series is scored at the end and the earlier expected values are simply
unobserved. More than that would leave the head of the data unscored, which is
`false`. An [`Aggregate`](@ref) does not right-align at all, so there the length
has to match exactly.

Data that is not there to disagree — a `missing` stream, simulated at whatever
length the chain produces — fits by construction.

[`as_turing_model`](@ref) applies one further check this does not: a stream
short by *exactly* its chain's lead-in is the old meaning of `n`, where
the caller added the lead-in to the series length by hand, and is rejected
rather than fitted over a longer series than the caller means.

Takes a model and its data, or a report already built by
[`data_requirements`](@ref). When the answer is no, print the report to see
which stream is wrong and by how much.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).
  - `y_t`: the data.
  - `n`: the number of observations.

# Examples
```jldoctest data_fits; output = false
using ComposableTuringIDModels
obs = LatentDelay(PoissonError(), fill(1 / 10, 10))
data_fits(obs, fill(10, 30), 30), data_fits(obs, fill(10, 40), 30)
nothing
# output
```
"""
data_fits(r::DataRequirements) = all(_stream_fits, r.streams)
data_fits(r::StreamRequirement) = _stream_fits(r)
data_fits(model, y_t, n::ModelShape) = data_fits(
    data_requirements(model, y_t, n)
)

@doc raw"""
What a caller must supply to fit a model to `n` observations.

Returns a [`DataRequirements`](@ref): one [`StreamRequirement`](@ref) per
observation stream, naming the stream, the length its series must have, how many
of those entries are scored, the lead-in its chain consumes, and the shape the
data takes. Pass the data as well and each stream also reports how much was
supplied, which is what [`data_fits`](@ref) reads to answer whether a dataset
fits a model.

Printing it is the intended way to read it; the fields are there for a front end
that builds its own prompts from them.

## What each stream asks for

  - The **length** is `n` for every stream. [`as_turing_model`](@ref) builds the
    infection series long enough to cover the chain's lead-in, so `n` is the
    number of observations and nothing is dropped from the head.
  - **Scored** differs from the length only under an [`Aggregate`](@ref), which
    sums the expected series over reporting windows and scores one value per
    window: a daily series under weekly reporting is supplied in full and scored
    once a week.
  - The **shape** is a plain series unless the stream ends in a
    [`ReportTriangle`](@ref), which takes a reference-day × delay matrix and
    counts its requirement down the reference days.
  - **Fields** are named when the scoring model needs more than the counts:
    [`BinomialError`](@ref) reads `(y = successes, N = trials)`, so the stream is
    supplied as a `NamedTuple` rather than as a bare vector.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).
  - `y_t`: (optional) the data, to report what was supplied alongside what is
    required.
  - `n`: the number of observations (an `Int`, or the `(n_strata, n_time)` shape
    of a stratified model). An [`IDProblem`](@ref) already holds its data, so
    `data_requirements(problem)` needs neither.

# Examples
```jldoctest data_requirements; output = false
using ComposableTuringIDModels, Distributions
using ComposableTimeSeries: RandomWalk
model = IDModel(
    DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal()),
    SplitObservations((
        cases = LatentDelay(PoissonError(), fill(1 / 5, 5)),
        deaths = LatentDelay(NegativeBinomialError(), fill(1 / 20, 20)))))
data_requirements(model, 100)
nothing
# output
```
"""
function data_requirements(model, n::ModelShape)
    return _requirements(model, missing, _n_time(n), _n_strata(n))
end

function data_requirements(model, y_t, n::ModelShape)
    return _requirements(model, y_t, _n_time(n), _n_strata(n))
end

# A `SplitObservations`'s streams are each one series over time: `_stream` has
# already taken
# the stream axis off the data, so a stream's length is never a strata-major
# count and is compared against `n_max` as it stands.
function _requirements(model, y_t, n::Int, strata::Int = 1)
    chain = _observation_chain(model)
    lead_in = observation_lead_in(chain)
    deepest = _max_lead_in(lead_in)
    streams = _stream_models(chain)
    entries = if streams === nothing
        [_stream_requirement(:y_t, chain, lead_in, deepest, y_t, n, strata)]
    else
        # A model around the streams can read a field of its own, so other names
        # are not wrong here.
        y_t isa NamedTuple && !issubset(keys(streams), keys(y_t)) &&
            _throw_stream_names(keys(streams), y_t)
        [
            _stream_requirement(
                k, streams[k], _stream(lead_in, k), deepest,
                _stream(y_t, k), n, 1
            ) for k in keys(streams)
        ]
    end
    return DataRequirements(n, n + deepest, entries)
end

function _stream_requirement(
        name::Symbol, model, lead_in::Int, deepest::Int, y_t, n::Int,
        strata::Int = 1
    )
    contract = _data_contract(_consumer(model))
    # One series serves every stream, so it covers the deepest lead-in and a
    # shallower stream is handed that much more than `n`.
    # An aggregation reads its windows from the first observation, so it takes
    # `n` whatever it is handed.
    n_max = _needs_input_calendar(model) ? n : n + deepest - lead_in
    return StreamRequirement(
        name, n, n_max, _n_scored(model, n_max), lead_in, contract.shape,
        _alignment(model), contract.fields,
        _supplied_on_time_axis(contract.shape, y_t, strata)
    )
end

# Whether a component reads its data on the calendar it was handed rather than
# on the convolved series.
# Only an `Aggregate` does, because its reporting windows are indexed off
# `length(y_t)` and it right-aligns a shorter expected series against them.
# A `ReportTriangle` builds its triangle from the series it actually reads.
_needs_input_calendar(model::AbstractObservationModel) = _needs_input_calendar(
    _wrapped_model(model)
)
_needs_input_calendar(::Nothing) = false
_needs_input_calendar(::Aggregate) = true

# Whether a stream right-aligns its data against its expected series.
# The error families and a `ReportTriangle` do, so a shorter series is scored at
# the end.
# An `Aggregate` indexes its data by a presence mask over the expected series,
# so its length has to match.
_alignment(model::AbstractObservationModel) = _alignment(_wrapped_model(model))
_alignment(::Nothing) = :right
_alignment(::Aggregate) = :exact

# Pick a stream's share of a per-stream value; a value shared across streams (a
# common lead-in, or one series reaching every stream) passes through unchanged.
_stream(x::NamedTuple, k::Symbol) = x[k]
_stream(x, ::Symbol) = x

# The component that actually reads the data.
# A modifier reshapes the expected series rather than the observations, so the
# data reaches the end of a chain untouched and the walk descends to whatever
# consumes it.
_consumer(model::AbstractObservationModel) = _descend_consumer(
    model, _wrapped_model(model)
)

_descend_consumer(model, ::Nothing) = model
_descend_consumer(_, inner) = _consumer(inner)

# A `ReportTriangle` reads the data itself, as a matrix, rather than passing it
# down to the error model it wraps.
_consumer(model::ReportTriangle) = model

# What the consuming component needs of the data supplied for its stream. The
# default is one entry per time point and nothing more.
_data_contract(::AbstractObservationModel) = (shape = :series, fields = ())

# A model needing more than the counts takes them in the `y` field of a
# `NamedTuple`.
# The other fields are per-time-point covariates rather than observations.
_data_contract(::BinomialError) = (shape = :series, fields = (:y, :N))

# A reporting triangle is a reference-day × delay matrix counted down the
# reference days.
# The delay columns are one reference day's report split by delay rather than
# further time points.
_data_contract(::ReportTriangle) = (shape = :triangle, fields = ())
_reads_triangle(::Nothing) = false
_reads_triangle(model) = _data_contract(_consumer(model)).shape === :triangle

# --- the shape the infection process is built at -----------------------------

# The infection strata a chain fixes for itself, before it sees any data.
# `nothing` leaves the count to the data.
_declared_strata(model::AbstractObservationModel) = _declared_strata(
    _wrapped_model(model)
)
_declared_strata(::Nothing) = nothing

# A strata template fixes nothing, because its streams arrive with the data.
# The map's rows are its observation streams, and every path goes through
# `infection_strata` so the streams-to-strata rule stays in one place.
function _declared_strata(m::SplitObservations)
    m.map === nothing || return infection_strata(m, size(m.map, 1))
    m.streams isa NamedTuple || return nothing
    return infection_strata(m, length(m.streams))
end

@doc raw"""
The number of observation streams a data value holds for a model, or `nothing`
when it holds a single series.

The seam a component uses to say how its data is laid out. The count is what
stratifies the infection process an [`IDProblem`](@ref) builds, mapped through
[`infection_strata`](@ref).

The default reads a stream axis off the value itself. A matrix is a panel with
one row per stream, a `NamedTuple` is one entry per stream, and anything else is
one series. A component whose data means something else says so with a method of
its own. [`ReportTriangle`](@ref) has one, because its matrix is reference days
by reporting delay and names no streams. An error family counts the axis of the
`y` field [`define_y_t`](@ref) unpacks, so a [`BinomialError`](@ref)'s `(y, N)`
is one stream and a trials covariate rather than two streams.

Returning `nothing` rather than `1` is deliberate. A single series and a one-row
panel build different infection processes and name their variables differently,
so a value with no stream axis leaves the shape a plain length.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).
  - `y_t`: the data supplied for it.

# Examples
```jldoctest observation_streams; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: observation_streams
observation_streams(PoissonError(), fill(5.0, 2, 10))
nothing
# output
```

A reporting triangle's rows are reference days, so it names no streams:

```jldoctest observation_streams; output = false
obs = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
observation_streams(obs, [10 5 2; 12 6 3])
nothing
# output
```
"""
function observation_streams(model::AbstractObservationModel, y_t)
    return _wrapped_streams(_wrapped_model(model), y_t)
end

# The walk stops at the first component that reads the raw data rather than the
# expected series.
_wrapped_streams(::Nothing, y_t) = _stream_axis_size(y_t)
_wrapped_streams(inner, y_t) = observation_streams(inner, y_t)

observation_streams(::SplitObservations, y_t) = _stream_axis_size(y_t)

# A reporting triangle's axes are reference days and reporting delays, so its
# matrix names no streams however it is supplied.
observation_streams(::ReportTriangle, y_t) = nothing

# `define_y_t` unpacks an error family's observations from the `y` field
# whatever else is supplied beside it.
# The other fields are per-time-point covariates, not streams.
function observation_streams(::AbstractObservationErrorModel, y_t::NamedTuple)
    return _stream_axis_size(y_t.y)
end

# The size of a data value's stream axis, or `nothing` when it has none.
_stream_axis_size(y::AbstractMatrix) = size(y, 1)
_stream_axis_size(y::NamedTuple) = length(y)
_stream_axis_size(::Any) = nothing

# The infection process's `ModelShape` implied by an observation model and a
# data value, before the infection model has a say in `_data_shape`.
# The chain states what it can before any data is seen, and only what it leaves
# open is read off the data.
_obs_data_shape(obs, y_t, time_steps) = _shape_from_strata(
    _resolved_strata(obs, y_t), time_steps
)

# SplitObservations across two methods rather than branched inside one, so
# `_obs_data_shape`
# returns a concrete type in a `@model` body instead of a union.
_shape_from_strata(::Nothing, time_steps) = time_steps
_shape_from_strata(strata::Int, time_steps) = (strata, time_steps)

# The infection strata an observation model and its data imply, or `nothing` for
# a single unstratified series.
function _resolved_strata(obs, y_t)
    declared = _declared_strata(obs)
    declared === nothing || return declared
    return _supplied_strata(obs, observation_streams(obs, y_t))
end

_supplied_strata(obs, ::Nothing) = nothing
_supplied_strata(obs, n_streams::Int) = infection_strata(obs, n_streams)

# How many of a stream's `n` supplied entries enter the likelihood.
# One per time point everywhere except an `Aggregate`, which hands the error
# model one value per reporting window and never scores the days its presence
# mask leaves out.
_n_scored(model::AbstractObservationModel, n::Int) = _n_scored(
    _wrapped_model(model), n
)
_n_scored(::Nothing, n::Int) = n
# The windows an `Aggregate` closes.
_n_scored(model::Aggregate, n::Int) =
    _n_scored(model.model, count(_present_mask(model, n)))

# The presence mask an `Aggregate` applies over `n` time points, broadcast by
# the same rule the model itself uses so the two agree on which points report.
_present_mask(ag::Aggregate, n) =
    broadcast_rule(RepeatEach(), ag.present, n, length(ag.present))

# How much data was supplied for a stream, on the axis its requirement is
# counted along.
# A `missing` stream is simulated at whatever length the chain produces and so
# fits by construction, giving `nothing`.
_n_supplied(shape::Symbol, y_t) = shape === :triangle ?
    _n_triangle_supplied(y_t) : _n_series_supplied(y_t)

_n_series_supplied(y_t::AbstractVector) = length(y_t)
_n_series_supplied(y_t::AbstractMatrix) = size(y_t, 2)
_n_series_supplied(y_t::MissingObservations) = length(y_t.value)
_n_series_supplied(y_t::NamedTuple) = hasproperty(y_t, :y) ?
    _n_series_supplied(y_t.y) : nothing
_n_series_supplied(::Any) = nothing

_n_triangle_supplied(y_t::ReportingTriangle) = size(y_t.counts, 1)
_n_triangle_supplied(y_t::AbstractMatrix) = size(y_t, 1)
# A long-form `(reference, delay, count)` table, and `missing`, are both sized
# from the expected series, so they cover it exactly.
_n_triangle_supplied(::Any) = nothing

# True when `_n_supplied` already counted along the time axis: a matrix carries
# its own axes, and a reporting triangle is counted down its reference days.
_counts_time_axis(::AbstractMatrix) = true
_counts_time_axis(::ReportingTriangle) = true
_counts_time_axis(y::MissingObservations) = _counts_time_axis(y.value)
_counts_time_axis(y::NamedTuple) =
    hasproperty(y, :y) ? _counts_time_axis(y.y) : true
_counts_time_axis(::Any) = false

# A stratified model scores its expected series over `eachindex(Y_t)`, so a bare
# error model sees one flat series of `n_strata * n_time` entries rather than a
# matrix.
# That length is a strata-major count, and comparing it against a time-axis
# `n_max` reads `n_strata` times too many observations, so put it back on the
# time axis first.
function _supplied_on_time_axis(shape::Symbol, y_t, strata::Int)
    supplied = _n_supplied(shape, y_t)
    supplied === nothing && return nothing
    (strata == 1 || _counts_time_axis(y_t)) && return supplied
    # A supply that does not divide evenly is the wrong length rather than a
    # flattened panel; leave it so the caller still reports what was given.
    return rem(supplied, strata) == 0 ? div(supplied, strata) : supplied
end

# --- printing ---------------------------------------------------------------

function Base.show(io::IO, ::MIME"text/plain", r::DataRequirements)
    println(
        io, "DataRequirements: ", r.n, " observation", r.n == 1 ? "" : "s",
        " per stream"
    )
    print(io, "  infection series built at length ", r.series_length)
    for stream in r.streams
        println(io)
        print(io, "  ")
        _show_stream(io, stream)
    end
    return
end

function Base.show(io::IO, ::MIME"text/plain", s::StreamRequirement)
    return _show_stream(io, s)
end

# Compact forms, for a report nested inside something else.
function Base.show(io::IO, r::DataRequirements)
    print(io, "DataRequirements(", r.n, " observations, ")
    print(io, length(r.streams), " stream")
    length(r.streams) == 1 || print(io, "s")
    return print(io, ", series ", r.series_length, ")")
end

Base.show(io::IO, s::StreamRequirement) = _show_stream(io, s)

function _show_stream(io::IO, s::StreamRequirement)
    print(io, s.name, ": ", _supply_description(s))
    s.n_max == s.n_required ||
        print(io, " (up to ", s.n_max, " if earlier data exists)")
    s.n_scored == s.n_max ||
        print(io, ", ", s.n_scored, " of them scored")
    s.lead_in == 0 || print(io, ", after a lead-in of ", s.lead_in)
    s.n_supplied === nothing && return
    _stream_fits(s) && return print(io, " — supplied ", s.n_supplied)
    return print(io, " — SUPPLIED ", s.n_supplied)
end

function _supply_description(s::StreamRequirement)
    s.shape === :triangle &&
        return "a matrix with $(s.n_required) reference-day rows"
    isempty(s.fields) && return "$(s.n_required) values"
    named = join(("`$f`" for f in s.fields), ", ")
    return "$(s.n_required) values in each of $named"
end

# --- the check `as_turing_model` runs --------------------------------------

# What `as_turing_model` refuses.
# More observations than a chain can score is an error, because their head would
# never enter the likelihood.
# Fewer is not, because the data is right-aligned and a series that starts later
# is scored at the end.
function _check_observation_count(model, y_t, n::ModelShape)
    foreach(_check_stream, data_requirements(model, y_t, n))
    return nothing
end

function _check_stream(r::StreamRequirement)
    supplied, n_max = r.n_supplied, r.n_max
    supplied === nothing && return nothing
    supplied > n_max && throw(
        ArgumentError(
            "as_turing_model: stream `$(r.name)` is scored against $n_max " *
                "expected values but $supplied observations were supplied, " *
                "so the first $(supplied - n_max) would never be scored. `n` " *
                "is the number of observations."
        )
    )
    # An exact-length component cannot right-align at all, so a series of the
    # wrong length is a call that will fail rather than one that scores what it
    # has.
    r.alignment === :exact && supplied != n_max && throw(
        ArgumentError(
            "as_turing_model: stream `$(r.name)` takes exactly $n_max values " *
                "but $supplied were supplied. An aggregation is indexed " *
                "against the expected series rather than right-aligned to it."
        )
    )
    return nothing
end

# Refuse data that a count model can never score.
# Its density is `-Inf` whatever the parameters are, so sampling would stop on
# the initial values and not say why.
# The walk follows a chain to the error model that reads each stream.
function _check_counts(model::AbstractObservationModel, y_t, stream)
    return _check_counts(_wrapped_model(model), y_t, stream)
end
_check_counts(::Nothing, y_t, stream) = nothing
function _check_counts(model::SplitObservations, y_t, stream)
    foreach(_split_streams(y_t)) do (name, y)
        _check_counts(_stream_model(model, name), y, name)
    end
    return nothing
end
_split_streams(y_t::NamedTuple) = pairs(y_t)
_split_streams(::Any) = ()
# The values on days without a report are never read, so they can be anything.
function _check_counts(model::Aggregate, y_t::AbstractVector, stream)
    seen = _present_mask(model, length(y_t))
    return _check_counts(model.model, y_t[seen], stream)
end
_check_counts(::Aggregate, y_t, stream) = nothing
# A triangle has cells that are not reported yet, which hold any value.
_check_counts(::ReportTriangle, y_t, stream) = nothing
function _check_counts(
        model::Union{PoissonError, NegativeBinomialError}, y_t, stream
    )
    _each_count(y_t) do y
        ismissing(y) || (isinteger(y) && y >= 0) ||
            _throw_not_count(model, y, stream)
    end
    return nothing
end
_each_count(f, y_t::AbstractArray) = foreach(f, y_t)
_each_count(f, y_t::MissingObservations) = foreach(f, y_t.value[y_t.present])
_each_count(f, y_t::NamedTuple) = haskey(y_t, :y) && _each_count(f, y_t.y)
_each_count(f, ::Any) = nothing
@noinline function _throw_not_count(model, y, stream)
    throw(
        ArgumentError(
            "as_turing_model: `$(nameof(typeof(model)))` needs whole numbers " *
                "from 0 up, but the data in `$stream` holds $y. Use `missing` " *
                "for a day without a count, or an error model for continuous " *
                "data, such as `NormalError`"
        )
    )
end
