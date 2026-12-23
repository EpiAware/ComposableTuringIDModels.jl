# Individual records scored against an event tree.
# The struct is here so that it is exported and documented.
# Everything that needs ComposedDistributions is in
# `ComposableTuringIDModelsComposedDistributionsExt`.

@doc raw"""
Individual records, such as a line list, observed through an event tree.

The tree comes from ComposedDistributions and holds the delays between events and
the chance of each outcome.
A parameter given a prior with `uncertain` is estimated, and named after its step
in a chain, such as `events.onset_report.mu`.

Say what a record without a later event means:

  - `records = :followed` when each case is in the data from its first event.
    An event that is missing had not happened by the cut-off date.
  - `records = :truncated => :report` when a case is only in the data once it has
    had that event, as in a list of reported cases.

The wrong choice gives a wrong delay without an error, so there is no default.

## The `y_t` data contract

`y_t` is `(records = table,)`, where `table` is any table with a row for each
record and these columns:

| Column | Meaning |
|:--|:--|
| one for each event of the tree | the day it happened, or `missing` |
| `cut_off` | the last day the records cover |
| `n` (optional) | how many identical records the row stands for |

Days are numbers, counted from any day.
An event is known to its day, so day 3 means from 3 up to 4.

# Arguments

  - `tree`: the event tree.

# Keyword Arguments

  - `records`: `:followed`, or `:truncated => event`.

# Examples
```julia
using ComposableTuringIDModels, ComposedDistributions, DistributionsInference
using Distributions
tree = sequential(:onset_report => uncertain(LogNormal(1.0, 0.5);
    mu = Normal(1, 0.5), sigma = truncated(Normal(0.5, 0.2), 0, Inf)))
events = ObservedEvents(tree; records = :truncated => :report)
table = (onset = [0, 1, 1], report = [3, 2, 6], cut_off = [10, 10, 10])
as_turing_model(events, (records = table,), missing)
```

## Fields

  - `tree`: the event tree.
  - `records`: how a record comes to be in the data.
"""
struct ObservedEvents{T, R} <: AbstractObservationModel
    "The event tree."
    tree::T
    "How a record comes to be in the data."
    records::R
end

function ObservedEvents(tree; records)
    records === :followed || records isa Pair{Symbol, Symbol} &&
        first(records) === :truncated || throw(
        ArgumentError(
            "`records` must be `:followed`, when each case is in the data " *
                "from its first event, or `:truncated => event`, when it is " *
                "only there once it has had that event; got " *
                "$(repr(records))"
        )
    )
    return ObservedEvents(tree, _selection(records))
end
# The event is held in a type, which the compiler reads.
_selection(::Symbol) = nothing
_selection(records::Pair) = Val(last(records))

function as_turing_model(::ObservedEvents, y_t, Y_t)
    throw(
        ArgumentError(
            "ObservedEvents needs a tree from ComposedDistributions, with " *
                "ComposedDistributions and DistributionsInference loaded"
        )
    )
end
