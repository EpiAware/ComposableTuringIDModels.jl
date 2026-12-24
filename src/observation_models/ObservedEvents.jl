# Counts and individual records of the events of one tree.
# The struct is here so that it is exported and documented.
# Everything that reads the tree is in
# `ComposableTuringIDModelsComposedDistributionsExt`.

@doc raw"""
Counts by day and individual records, such as a line list, of the events of a
tree.

The tree comes from ComposedDistributions and holds the delays between events and
the chance of each outcome.
A parameter given a prior with `uncertain` is estimated, and named after its step
in a chain, such as `events.onset_report.mu`.
It is drawn once, and the counts and the records are both scored with it.

## Counts

`counts` names an observation model for each event that is counted.
The expected series the model is given is that of the first event of the tree, and
the expected count of a later event is that series delayed along the tree.
`max_delay` is the longest delay kept, from the first event to any other.
The share of a delay past it is left out.
It is an error if that is more than `cutoff` for the delays as they are written
in the tree.
The delays drawn in a fit are not checked, so set `max_delay` beyond the longest
delay the priors make likely.

Someone who is in both the counts and the records is used twice.

## Records

How a record comes to be in the data is part of the tree:

  - `tree` alone is for cases that are in the data from their first event.
    An event that is missing had not happened by the cut-off date.
  - `truncated(tree; on = :report)` is for cases that are only in the data once
    they have had that event, as in a list of reported cases.

Using `tree` alone for a list of reported cases gives delays that are too short,
without an error.

## The `y_t` data contract

`y_t` is a `NamedTuple` with a series for each event in `counts`, and the table
`records` if there are any.
A table has a row for each record and these columns:

| Column | Meaning |
|:--|:--|
| one for each event of the tree | the day it happened, or `missing` |
| `cut_off` | the last day the records cover |
| `n` (optional) | how many identical records the row stands for |

Days are numbers, counted from any day.
An event is known to its day, so day 3 means from 3 up to 4.

# Arguments

  - `tree`: the event tree, or the tree truncated on one of its events.
  - `counts`: an observation model for each event that is counted, or nothing
    for records alone.

# Keyword Arguments

  - `max_delay`: the longest delay kept in days, needed with `counts`.
  - `cutoff`: the largest share of a delay that `max_delay` may leave out, 0.001
    by default, or `nothing` for any share.

# Examples
```julia
using ComposableTuringIDModels, ComposedDistributions, DistributionsInference
using Distributions, LoweredDistributions
tree = sequential(:onset_report => uncertain(LogNormal(1.0, 0.5);
    mu = Normal(1, 0.5), sigma = truncated(Normal(0.5, 0.2), 0, Inf)))
table = (onset = [0, 1, 1], report = [3, 2, 6], cut_off = [10, 10, 10])

# Records alone.
events = ObservedEvents(truncated(tree; on = :report))
as_turing_model(events, (records = table,), missing)

# Counts of reports as well, from 30 days of expected onsets.
events = ObservedEvents(truncated(tree; on = :report),
    (report = NegativeBinomialError(),); max_delay = 21)
as_turing_model(events, (report = fill(9, 9), records = table), fill(10.0, 30))
```

## Fields

  - `tree`: the event tree.
  - `counts`: the observation models of the counted events, or `nothing`.
  - `max_delay`: the longest delay kept, or `nothing` without counts.
  - `cutoff`: the largest share of a delay that may be left out.
"""
struct ObservedEvents{T, C <: Union{SplitObservations, Nothing}, D, P} <:
    AbstractObservationModel
    "The event tree."
    tree::T
    "The observation models of the counted events, or `nothing`."
    counts::C
    "The longest delay kept, or `nothing` without counts."
    max_delay::D
    "The largest share of a delay that may be left out."
    cutoff::P
end

ObservedEvents(tree) = ObservedEvents(tree, nothing, nothing, nothing)
function ObservedEvents(
        tree, counts::NamedTuple; max_delay::Int, cutoff = 1.0e-3
    )
    max_delay >= 0 || throw(
        ArgumentError("max_delay must not be negative; got $max_delay")
    )
    haskey(counts, :records) && throw(
        ArgumentError("`records` is the name of the table of records")
    )
    return ObservedEvents(tree, SplitObservations(counts), max_delay, cutoff)
end

# One expected series feeds every event, so the streams are not strata.
_declared_strata(::ObservedEvents) = nothing
observation_streams(::ObservedEvents, y_t) = nothing

observation_lead_in(::ObservedEvents{<:Any, Nothing}) = 0
observation_lead_in(m::ObservedEvents{<:Any, <:SplitObservations}) =
    _add_lead_in(m.max_delay, observation_lead_in(m.counts))

function as_turing_model(::ObservedEvents, y_t, Y_t)
    throw(
        ArgumentError(
            "ObservedEvents needs a tree from ComposedDistributions, with " *
                "ComposedDistributions, DistributionsInference and " *
                "LoweredDistributions loaded"
        )
    )
end
