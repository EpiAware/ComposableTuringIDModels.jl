# [ComposedDistributions + DistributionsInference extension](@id extension-composed-distributions)

`ComposableTuringIDModelsComposedDistributionsExt` is loaded automatically when ComposedDistributions and DistributionsInference are available alongside ComposableTuringIDModels.

## Scope

The extension scores individual records, such as a line list, against an event tree with [`ObservedEvents`](@ref).
The tree comes from ComposedDistributions and holds the delays between events and the chance of each outcome.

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

## Example

Onset to report is a tree with one delay.
The parameters with a prior are estimated.

```@example records
using ComposableTuringIDModels, ComposedDistributions, DistributionsInference
using Distributions, Random, Statistics, Turing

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

## Public API

The extension adds the method of [`as_turing_model`](@ref) for [`ObservedEvents`](@ref) with a tree.
It adds no functions of its own.
