# A model paired with the data it is fitted to, so the shape of the
# infection process comes from the data rather than being stored on the model.

@doc raw"""
A model and the data it is fitted to.

An [`IDModel`](@ref) says what the process is. The data says how long it runs
and how many streams it has. Holding the two together means
[`as_turing_model(problem)`](@ref as_turing_model) and
[`data_requirements(problem)`](@ref data_requirements) need no length restated.

The shape of the infection process is fixed at build time rather than stored on
the problem. The observation model states what it can of its own stratum count
(see [`infection_strata`](@ref)), and the data is read only where the model
leaves that count open. A plain vector gives a single series, while a
`strata x time` matrix or a `NamedTuple` of streams gives a stratified process.
Named streams share one series of infections when the infection model has no
strata of its own (see [`draws_strata`](@ref)).
Data whose array dimensions mean something else does not stratify anything. A
[`ReportTriangle`](@ref)'s rows are reference days, and a
[`BinomialError`](@ref)'s `N` field is a trials covariate rather than a second
stream.

Construction refuses streams that disagree with each other. It cannot see a
length disagreement on a single series, because the observation count is read
from that same series, so ask [`data_requirements`](@ref) for that.

A problem whose observations have not arrived yet is one over a blank series,
`Vector{Missing}(missing, n)`. The data is attached, or swapped for a refit,
with `Accessors`:

```julia
using Accessors
fitted = @set problem.data = y
```

An observation model that needs no infections can take the place of the
[`IDModel`](@ref), such as an [`ObservedEvents`](@ref) fitted to a line list.
It has no infection process to size, so [`data_requirements`](@ref) and
[`forecast`](@ref ComposableTuringIDModels.forecast) refuse it.

Printing an `IDProblem` shows the component tree and a summary of the data.

# Arguments

  - `model`: the composed [`IDModel`](@ref), or an observation model that needs
    no infections.
  - `data`: the observations. A vector, a `strata x time` matrix, or a
    `NamedTuple` of streams.

# Examples
```jldoctest IDProblem; output = false
using ComposableTuringIDModels, Distributions
using ComposableTimeSeries: RandomWalk
model = IDModel(
    DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal()),
    PoissonError())
problem = IDProblem(model, Vector{Missing}(missing, 20))
nothing
# output
```

```jldoctest IDProblem; output = false
rand(as_turing_model(problem))
nothing
# output
```

## Fields

  - `model`: the composed [`IDModel`](@ref), or the observation model.
  - `data`: the observations.
"""
struct IDProblem{M <: Union{IDModel, AbstractObservationModel}, D}
    "The composed model, or an observation model that needs no infections."
    model::M
    "The observations the model is fitted to."
    data::D

    function IDProblem(
            model::M, data::D
        ) where {M <: Union{IDModel, AbstractObservationModel}, D}
        _assert_data_fits(model, data)
        return new{M, D}(model, data)
    end
end

# An inner constructor, so `@set problem.data` is checked on the same terms.
# The guard fires only when the streams disagree with each other, a stream
# longer than the one the observation count is read from.
# It never rejects data `as_turing_model` would accept, because both apply the
# same rule.
function _assert_data_fits(model::IDModel, data)
    required = data_requirements(model, data, _data_shape(model, data))
    data_fits(required) && return nothing
    return throw(
        ArgumentError(
            "the data does not fit the model:\n" *
                sprint(show, MIME"text/plain"(), required)
        )
    )
end

# With no infections, there is no length for the data to disagree with.
_assert_data_fits(::AbstractObservationModel, data) = nothing
function _assert_data_fits(model::AbstractObservationErrorModel, data)
    return throw(
        ArgumentError(
            "$(_node_label(model)) needs an infection process to give its " *
                "expected values, so put both in an `IDModel`"
        )
    )
end

# The problem's lead-in and observation chain are its model's, so a requirements
# report reads the same either way.
observation_lead_in(problem::IDProblem) = observation_lead_in(problem.model)
_observation_chain(problem::IDProblem) = _observation_chain(problem.model)
observation_streams(problem::IDProblem, y_t) = observation_streams(
    problem.model, y_t
)

# There is deliberately no `data_fits(::IDProblem)`.
# The count would be read from the same data it was checked against, so for a
# single series it is true by construction and would be false reassurance.
# `data_fits(model, y_t, n)` takes the two independently.
_problem_shape(problem::IDProblem{<:IDModel}) =
    _data_shape(problem.model, problem.data)
function _problem_shape(::IDProblem{<:AbstractObservationModel})
    return throw(
        ArgumentError(
            "this `IDProblem` holds an observation model with no infection " *
                "process, so there is no length of infections to report"
        )
    )
end

data_requirements(problem::IDProblem) = data_requirements(
    problem.model, problem.data, _problem_shape(problem)
)

# The generic method would report as if nothing had been supplied, discarding
# the data the problem exists to hold, so a bare length is refused by name.
function data_requirements(::IDProblem, ::ModelShape)
    return throw(
        ArgumentError(
            "an `IDProblem` holds its own data, so " *
                "`data_requirements(problem)` takes no length; to report " *
                "over a different length or dataset use " *
                "`data_requirements(problem.model, y_t, n)`"
        )
    )
end

@doc raw"""
Build the `DynamicPPL.Model` for an [`IDProblem`](@ref).

The problem holds the data, so `as_turing_model(problem)` is
`as_turing_model(problem.model, problem.data)`, or
`as_turing_model(problem.model, problem.data, missing)` for an observation model
with no infections. There is no method taking data
alongside the problem. Fitting the same model to a different series is a
different problem, built with `Accessors`:

```julia
using Accessors
refit = @set problem.data = y_new
```

# Arguments

  - `problem`: the [`IDProblem`](@ref).
"""
as_turing_model(problem::IDProblem{<:IDModel}) =
    as_turing_model(problem.model, problem.data)
as_turing_model(problem::IDProblem{<:AbstractObservationModel}) =
    as_turing_model(problem.model, problem.data, missing)

# --- printing ---------------------------------------------------------------

# The model's components hang directly off the problem, with the data as a final
# sibling, so the pairing reads as one tree.
function Base.show(io::IO, ::MIME"text/plain", problem::IDProblem)
    print(io, "IDProblem")
    _print_component_tree(
        io, _problem_children(problem.model), "";
        trailing = (string("data: ", _data_summary(problem.data)),)
    )
    return nothing
end

_problem_children(model::IDModel) = _component_children(model)
_problem_children(model) = [("observation", model)]

Base.show(io::IO, ::IDProblem) = print(io, "IDProblem")

# Data with nothing observed in it reads as a simulation whatever shape it
# takes, because a count of values that are all blank reads as if something had
# been supplied.
_blank_summary(n) = "none, $n time points (simulating from the prior)"
function _data_summary(y::AbstractVector)
    n = length(y)
    blank = count(ismissing, y)
    blank == n && return _blank_summary(n)
    counted = string(n, " observation", n == 1 ? "" : "s")
    blank == 0 && return string(counted, " (", eltype(y), ")")
    return string(counted, ", ", blank, " missing")
end

function _data_summary(y::AbstractMatrix)
    strata, n = size(y)
    all(ismissing, y) && return _blank_summary(n)
    return string(
        strata, " strat", strata == 1 ? "um" : "a", " x ", n,
        " observation", n == 1 ? "" : "s"
    )
end

# A `NamedTuple` is a stream per entry for a `SplitObservations`, and a field
# per entry for
# a model that reads more than the counts (a `BinomialError` takes `(y, N)`), so
# the summary names the entries without claiming which.
# `data_requirements` is what distinguishes them.
function _data_summary(y::NamedTuple)
    if haskey(y, :records)
        counts = Base.structdiff(y, (; records = nothing))
        records = string(length(rowtable(y.records)), " records")
        isempty(counts) && return records
        return string(_data_summary(counts), ", and ", records)
    end
    n = _series_time_length(y)
    all(v -> all(ismissing, v), y) && return _blank_summary(n)
    return string(n, " observations in each of ", join(keys(y), ", "))
end

# Anything else names its type, since the summary has to stay one line.
_data_summary(y) = string(typeof(y))
