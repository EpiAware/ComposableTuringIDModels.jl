# [ComposedDistributions + DistributionsInference + LoweredDistributions extension](@id extension-composed-distributions)

`ComposableTuringIDModelsComposedDistributionsExt` is loaded automatically when ComposedDistributions, DistributionsInference and LoweredDistributions are available alongside ComposableTuringIDModels.

## Scope

The extension fits an event tree to counts by day, to individual records such as a line list, or to both, with [`ObservedEvents`](@ref).
The tree comes from ComposedDistributions and holds the delays between events and the chance of each outcome.
Its parameters are drawn once, so counts and records inform the same delays.

## Counts

Onset to report is a tree with one delay.
The parameters with a prior are estimated.

```@example records
using ComposableTuringIDModels, ComposedDistributions, DistributionsInference
using ComposableTimeSeries: RandomWalk
using Distributions, LoweredDistributions, Random, Statistics, Turing

tree = sequential(:onset_report => uncertain(LogNormal(1.0, 0.5);
    mu = Normal(1, 1), sigma = truncated(Normal(0, 1); lower = 0)))
nothing # hide
```

Take a growing outbreak, seen up to day 20, where the delay has a log mean of 1.6 and a log standard deviation of 0.5.

```@example records
rng = Xoshiro(1)
cut_off = 20
growth = exp.(0.15 .* (0:cut_off))
onset = rand(rng, Categorical(growth ./ sum(growth)), 400) .- 1
delay = rand(rng, LogNormal(1.6, 0.5), 400)
report = floor.(Int, onset .+ rand(rng, 400) .+ delay)
by_day = [count(==(d), report) for d in 0:cut_off]
```

Name an observation model for each event that is counted.
The infections of an [`IDModel`](@ref) are then the first event of the tree, here the onsets, and each count is that series delayed along the tree.

```@example records
infections = DirectInfections(; Z = LatentSeries(RandomWalk()),
    initialisation = Normal(1, 1))
model = IDModel(infections,
    ObservedEvents(tree, (report = PoissonError(),); max_delay = 20))
rand(Xoshiro(3), as_turing_model(model, (report = by_day,), cut_off + 1))
```

`max_delay` is the longest delay kept, in days, and the infections start that many days before the first count.
A `max_delay` that leaves out more than 0.001 of a delay, as it is written in the tree, is an error, and the keyword `cutoff` changes that share.
The delay is drawn as `events.onset_report.mu` and `events.onset_report.sigma`.

## Records

How a case comes to be in the data decides which tree to give:

| | Followed from the first event | Listed once reported |
|:--|:--|:--|
| Example | every case with an onset is in the data | only reported cases are in the data |
| A case not reported by the cut-off date | is there, with a missing report date | is not there |
| Model | `ObservedEvents(tree)` | `ObservedEvents(truncated(tree; on = :report))` |

Both use the `cut_off` date of each record.
For a followed case it is the day up to which a missing event had not happened.
For a listed case it is the day by which the case had to be reported to be in the list.

A list of reported cases given to `ObservedEvents(tree)` is fitted without an error, and the delay comes out too short.

### Example

The same outbreak gives both kinds of list.

```@example records
reported = report .<= cut_off

followed = (; onset, report = ifelse.(reported, report, missing),
    cut_off = fill(cut_off, 400))
listed = (; onset = onset[reported], report = report[reported],
    cut_off = fill(cut_off, count(reported)))
count(reported)
```

Each list is fitted with the tree that matches it.
The last fit gives the list of reported cases to the tree for followed cases, which is the mistake to avoid.

```@example records
function log_mean(events, table)
    model = as_turing_model(events, (records = table,), missing)
    chain = sample(Xoshiro(2), model, NUTS(), 500; progress = false)
    return round(mean(chain[@varname(events.onset_report.mu)]); digits = 2)
end
at_report = truncated(tree; on = :report)
(followed = log_mean(ObservedEvents(tree), followed),
    listed = log_mean(ObservedEvents(at_report), listed),
    wrong = log_mean(ObservedEvents(tree), listed))
```

The first two are close to 1.6, and the last is too low.

`from_inference` from DistributionsInference puts the estimates back in the tree.
It needs `prefix = :events`, as the parameters are named `events.…` in the chain:

```@example records
using DistributionsInference: from_inference

chain = sample(Xoshiro(2), as_turing_model(
        ObservedEvents(at_report), (records = listed,), missing),
    NUTS(), 500; progress = false)
from_inference(tree, chain, mean; prefix = :events)
```

[From a line list to a nowcast](@ref tutorial-line-list) uses the fitted delay in a model of counts.

An [`IDProblem`](@ref) holds the model and the list together, which is how to fit one with [Wren](@ref extension-wren):

```julia
using Wren, Enzyme

problem = IDProblem(ObservedEvents(at_report), (records = listed,))
chain = nuts(problem, 1000, 4)
```

## Counts and records

Counts and records are given together, and the delay has one pair of parameters for both.

```@example records
model = IDModel(infections,
    ObservedEvents(at_report, (report = PoissonError(),); max_delay = 20))
both = as_turing_model(model, (report = by_day, records = listed), cut_off + 1)
rand(Xoshiro(3), both)
```

Someone who is in both the counts and the records is used twice, which makes the estimates look more certain than they are.
Here every record is also in the counts, so a real analysis would leave one of them out or split the cases between the two.

## Outcomes

A step can end in one of several outcomes, such as death or discharge, with a prior on the chance of each.

```@example records
outcomes = sequential(
    :onset_admit => uncertain(LogNormal(1.0, 0.5); mu = Normal(1, 0.5)),
    :admit_out => resolve(
        :death => (LogNormal(2.0, 0.5), Beta(3, 7)),
        :discharge => LogNormal(1.5, 0.4)))
table = (onset = [0, 1, 3], admit = [2, 5, missing],
    death = [9, missing, missing], discharge = [missing, 11, missing],
    cut_off = fill(12, 3))
rand(Xoshiro(4), as_turing_model(
    ObservedEvents(outcomes), (records = table,), missing))
```

`events.admit_out.branch_probs.stick_1` is the chance of the first outcome listed, here death.

## Choosing a backend

These models have few parameters, so ForwardDiff is usually the fastest backend for the tree alone.
With Turing, Enzyme needs runtime activity, `AutoEnzyme(; mode = set_runtime_activity(Reverse))`.

## Public API

The extension adds the method of [`as_turing_model`](@ref) for [`ObservedEvents`](@ref) with a tree.
It adds no functions of its own.
