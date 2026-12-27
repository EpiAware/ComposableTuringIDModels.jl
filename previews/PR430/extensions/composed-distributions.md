# ComposedDistributions + DistributionsInference + LoweredDistributions extension

`ComposableTuringIDModelsComposedDistributionsExt` is loaded automatically when ComposedDistributions, DistributionsInference and LoweredDistributions are available alongside ComposableTuringIDModels.

## Scope

The extension fits an event tree to counts by day, to individual records such as a line list, or to both, with [`ObservedEvents`](/lib/public#ComposableTuringIDModels.ObservedEvents). The tree comes from ComposedDistributions and holds the delays between events and the chance of each outcome. Its parameters are drawn once, so counts and records inform the same delays.

## Counts

Onset to report is a tree with one delay. The parameters with a prior are estimated.

```julia
using ComposableTuringIDModels, ComposedDistributions, DistributionsInference
using ComposableTimeSeries: RandomWalk
using Distributions, LoweredDistributions, Random, Statistics, Turing

tree = sequential(:onset_report => uncertain(LogNormal(1.0, 0.5);
    mu = Normal(1, 1), sigma = truncated(Normal(0, 1); lower = 0)))
```

Take a growing outbreak, seen up to day 20, where the delay has a log mean of 1.6 and a log standard deviation of 0.5.

```julia
rng = Xoshiro(1)
cut_off = 20
growth = exp.(0.15 .* (0:cut_off))
onset = rand(rng, Categorical(growth ./ sum(growth)), 400) .- 1
delay = rand(rng, LogNormal(1.6, 0.5), 400)
report = floor.(Int, onset .+ rand(rng, 400) .+ delay)
by_day = [count(==(d), report) for d in 0:cut_off]
```

```ansi
21-element Vector{Int64}:
  0
  0
  0
  2
  1
  4
  1
  2
  7
  4
  ⋮
  7
 12
 11
 12
 14
 24
 22
 22
 18
```

Name an observation model for each event that is counted. The infections of an [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel) are then the first event of the tree, here the onsets, and each count is that series delayed along the tree.

```julia
infections = DirectInfections(; Z = LatentSeries(RandomWalk()),
    initialisation = Normal(1, 1))
model = IDModel(infections,
    ObservedEvents(tree, (report = PoissonError(),); max_delay = 20))
rand(Xoshiro(3), as_turing_model(model, (report = by_day,), cut_off + 1))
```

```ansi
VarNamedTuple
├─ [36minit[39m => -0.6637635515551271
├─ [36mstd[39m => 0.13632084599735597
├─ [36mϵ_t[39m => [0.7138670364296266, -1.3473978761264749, -0.45816361477019696, -0.27755527182914164, -1.7988499804827243, -0.17740831153883255, 1.0069426825213397, 0.2935590565685586, -0.4193454911624066, 0.42093465588029777  …  1.3998699906957581, -0.6251731956205324, -0.9896758283264537, -1.6984305505236603, -0.7162149099269121, 2.482565302499357, -0.6764568481195279, -0.008707488199300152, -0.48385588204229923, 1.1814635040798847]
├─ [36minit_incidence[39m => 3.214207471561704
└─ [36mevents[39m => VarNamedTuple
             └─ [31monset_report[39m => VarNamedTuple
                                ├─ [32mmu[39m => 1.384029332754852
                                └─ [32msigma[39m => 0.09539617724133143
```

`max_delay` is the longest delay kept, in days, and the infections start that many days before the first count. A `max_delay` that leaves out more than 0.001 of a delay, as it is written in the tree, is an error, and the keyword `cutoff` changes that share. The delay is drawn as `events.onset_report.mu` and `events.onset_report.sigma`.

## Records

How a case comes to be in the data decides which tree to give:

|                                         | Followed from the first event           | Listed once reported                            |
|:--------------------------------------- |:--------------------------------------- |:----------------------------------------------- |
| Example                                 | every case with an onset is in the data | only reported cases are in the data             |
| A case not reported by the cut-off date | is there, with a missing report date    | is not there                                    |
| Model                                   | `ObservedEvents(tree)`                  | `ObservedEvents(truncated(tree; on = :report))` |

Both use the `cut_off` date of each record. For a followed case it is the day up to which a missing event had not happened. For a listed case it is the day by which the case had to be reported to be in the list.

A list of reported cases given to `ObservedEvents(tree)` is fitted without an error, and the delay comes out too short.

### Example

The same outbreak gives both kinds of list.

```julia
reported = report .<= cut_off

followed = (; onset, report = ifelse.(reported, report, missing),
    cut_off = fill(cut_off, 400))
listed = (; onset = onset[reported], report = report[reported],
    cut_off = fill(cut_off, count(reported)))
count(reported)
```

```ansi
171
```

Each list is fitted with the tree that matches it. The last fit gives the list of reported cases to the tree for followed cases, which is the mistake to avoid.

```julia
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

```ansi
(followed = 1.59, listed = 1.62, wrong = 1.4)
```

The first two are close to 1.6, and the last is too low.

`from_inference` from DistributionsInference puts the estimates back in the tree. It needs `prefix = :events`, as the parameters are named `events.…` in the chain:

```julia
using DistributionsInference: from_inference

chain = sample(Xoshiro(2), as_turing_model(
        ObservedEvents(at_report), (records = listed,), missing),
    NUTS(), 500; progress = false)
from_inference(tree, chain, mean; prefix = :events)
```

```ansi
Sequential (1 steps)
└─ onset_report: LogNormal(1.6154268823844387, 0.5290690797037212)

```

[From a line list to a nowcast](/tutorials/line-list-nowcast#tutorial-line-list) uses the fitted delay in a model of counts.

An [`IDProblem`](/lib/public#ComposableTuringIDModels.IDProblem) holds the model and the list together, which is how to fit one with [Wren](/extensions/wren#extension-wren):

```julia
using Wren, Enzyme

problem = IDProblem(ObservedEvents(at_report), (records = listed,))
chain = nuts(problem, 1000, 4)
```

## Counts and records

Counts and records are given together, and the delay has one pair of parameters for both.

```julia
model = IDModel(infections,
    ObservedEvents(at_report, (report = PoissonError(),); max_delay = 20))
both = as_turing_model(model, (report = by_day, records = listed), cut_off + 1)
rand(Xoshiro(3), both)
```

```ansi
VarNamedTuple
├─ [36minit[39m => -0.6637635515551271
├─ [36mstd[39m => 0.13632084599735597
├─ [36mϵ_t[39m => [0.7138670364296266, -1.3473978761264749, -0.45816361477019696, -0.27755527182914164, -1.7988499804827243, -0.17740831153883255, 1.0069426825213397, 0.2935590565685586, -0.4193454911624066, 0.42093465588029777  …  1.3998699906957581, -0.6251731956205324, -0.9896758283264537, -1.6984305505236603, -0.7162149099269121, 2.482565302499357, -0.6764568481195279, -0.008707488199300152, -0.48385588204229923, 1.1814635040798847]
├─ [36minit_incidence[39m => 3.214207471561704
└─ [36mevents[39m => VarNamedTuple
             └─ [31monset_report[39m => VarNamedTuple
                                ├─ [32mmu[39m => 1.384029332754852
                                └─ [32msigma[39m => 0.09539617724133143
```

Someone who is in both the counts and the records is used twice, which makes the estimates look more certain than they are. Here every record is also in the counts, so a real analysis would leave one of them out or split the cases between the two.

## Outcomes

A step can end in one of several outcomes, such as death or discharge, with a prior on the chance of each.

```julia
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

```ansi
VarNamedTuple
└─ [36mevents[39m => VarNamedTuple
             ├─ [31monset_admit[39m => VarNamedTuple
             │                 └─ [32mmu[39m => 1.8536856293203243
             └─ [31madmit_out[39m => VarNamedTuple
                             └─ [32mbranch_probs[39m => VarNamedTuple
                                                └─ [34mstick_1[39m => 0.46826344657463653
```

`events.admit_out.branch_probs.stick_1` is the chance of the first outcome listed, here death.

## Choosing a backend

These models have few parameters, so ForwardDiff is usually the fastest backend for the tree alone. With Turing, Enzyme needs runtime activity, `AutoEnzyme(; mode = set_runtime_activity(Reverse))`.

## Public API

The extension adds the method of [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model) for [`ObservedEvents`](/lib/public#ComposableTuringIDModels.ObservedEvents) with a tree. It adds no functions of its own.
