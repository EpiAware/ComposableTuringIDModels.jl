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

How a record comes to be in the data is part of the tree:

  - `tree` alone is for cases that are in the data from their first event.
    An event that is missing had not happened by the cut-off date.
  - `truncated(tree; on = :report)` is for cases that are only in the data once
    they have had that event, as in a list of reported cases.

Using `tree` alone for a list of reported cases gives delays that are too short,
without an error.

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

  - `tree`: the event tree, or the tree truncated on one of its events.

# Examples
```julia
using ComposableTuringIDModels, ComposedDistributions, DistributionsInference
using Distributions
tree = sequential(:onset_report => uncertain(LogNormal(1.0, 0.5);
    mu = Normal(1, 0.5), sigma = truncated(Normal(0.5, 0.2), 0, Inf)))
events = ObservedEvents(truncated(tree; on = :report))
table = (onset = [0, 1, 1], report = [3, 2, 6], cut_off = [10, 10, 10])
as_turing_model(events, (records = table,), missing)
```

## Fields

  - `tree`: the event tree.
"""
struct ObservedEvents{T} <: AbstractObservationModel
    "The event tree."
    tree::T
end

function as_turing_model(::ObservedEvents, y_t, Y_t)
    throw(
        ArgumentError(
            "ObservedEvents needs a tree from ComposedDistributions, with " *
                "ComposedDistributions and DistributionsInference loaded"
        )
    )
end
