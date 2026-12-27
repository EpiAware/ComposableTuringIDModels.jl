# From a line list to a nowcast

A line list has a row for each reported case, with the dates of its events. This tutorial takes a list with dates of onset and report, estimates the delay between the two, and uses it to estimate how many people became ill on each of the last few days.

## The line list

We simulate 800 cases of a growing outbreak, and keep those reported by the day the list was made. The delay from onset to report is log-normal, with a log mean of 1.6 and a log standard deviation of 0.5.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTimeSeries: RandomWalk
using DataFrames, Dates, Statistics

rng = Xoshiro(1)
first_day, last_day = Date(2024, 3, 1), Date(2024, 4, 10)
days = first_day:last_day
growth = exp.(0.07 .* eachindex(days))
onset = rand(rng, Categorical(growth ./ sum(growth)), 800)
delay = floor.(Int, rand(rng, 800) .+ rand(rng, LogNormal(1.6, 0.5), 800))
everyone = DataFrame(
    onset = days[onset], report = days[onset] .+ Day.(delay))
linelist = filter(:report => <=(last_day), everyone)
first(linelist, 3)
```

Onsets in the last days look rare, because most of those cases are not in the list yet.

```julia
using CairoMakie

by_onset(cases) = [count(==(day), cases.onset) for day in days]
so_far, eventual = by_onset(linelist), by_onset(everyone)

fig = Figure(; size = (780, 320))
ax = Axis(fig[1, 1]; xlabel = "Day of onset", ylabel = "Cases",
    xtickformat = xs -> string.(first_day .+ Day.(round.(Int, xs) .- 1)))
barplot!(ax, eventual; color = (:grey, 0.3), label = "reported later")
barplot!(ax, so_far; color = :steelblue, label = "in the list")
axislegend(ax; position = :lt)
fig
```

![](pfoezxh.png){width=780px height=320px}

## Estimate the delay

A case with a long delay is less likely to be in the list yet, so the average delay in the list is too short. [`ObservedEvents`](/lib/public#ComposableTuringIDModels.ObservedEvents) corrects for this when the tree is truncated on the report. It takes days as numbers, counted from any day.

```julia
using ComposedDistributions, DistributionsInference, LoweredDistributions

number(date) = Dates.value(date - first_day)
records = (onset = number.(linelist.onset), report = number.(linelist.report),
    cut_off = fill(number(last_day), nrow(linelist)))

tree = sequential(:onset_report => uncertain(LogNormal(1.0, 0.5);
    mu = Normal(1, 1), sigma = truncated(Normal(0, 1); lower = 0)))
events = ObservedEvents(truncated(tree; on = :report))
delay_chain = sample(Xoshiro(2),
    as_turing_model(events, (records = records,), missing),
    NUTS(; adtype = AutoForwardDiff()), 500; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
```

`from_inference` puts the posterior means back in the tree. The parameters are named `events.…` in the chain, so it needs `prefix = :events`.

```julia
using DistributionsInference: from_inference

fitted = from_inference(tree, delay_chain, mean; prefix = :events)
onset_report = ComposedDistributions.event(fitted, :onset_report)
(fitted = mean(onset_report), in_the_list = mean(records.report .- records.onset),
    truth = mean(LogNormal(1.6, 0.5)))
```

```ansi
(fitted = 5.32337999121387, in_the_list = 4.804469273743017, truth = 5.612521029693157)
```

## Nowcast the onsets

[`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) takes the fitted delay and reduces the expected count of each day to the share reported so far. A delay that is already censored to days, from `double_interval_censored`, can be given in the same way.

```julia
n = length(days)
infections = DirectInfections(;
    Z = LatentSeries(RandomWalk()), initialisation = Normal(1, 1))
counts = NegativeBinomialError()
model = IDModel(infections, RightTruncate(counts, onset_report))
chain = sample(Xoshiro(3), as_turing_model(model, so_far, n),
    NUTS(1000, 0.95; adtype = AutoMooncake()), 500; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
```

The nowcast is the cases in the list plus a draw of those not reported yet. Those are a share $1 - F$ of each day's cases, where $F$ is the share reported by each age.

```julia
F = ReportingCDF(onset_report).cdf
unreported = zeros(n)
unreported[eachindex(F)] = 1 .- F
rest = as_turing_model(
    IDModel(infections, RightTruncate(counts, unreported)), missing, n)
drawn = vec(returned(rest, predict(Xoshiro(4), rest, chain)))
nowcast = so_far .+ stack(draw -> draw.generated_y_t, drawn)

bands = mapslices(x -> quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975]),
    nowcast; dims = 2)
fig = Figure(; size = (780, 360))
ax = Axis(fig[1, 1]; xlabel = "Day of onset", ylabel = "Cases",
    xtickformat = xs -> string.(first_day .+ Day.(round.(Int, xs) .- 1)))
band!(ax, 1:n, bands[:, 1], bands[:, 5]; color = (:seagreen, 0.2))
band!(ax, 1:n, bands[:, 2], bands[:, 4]; color = (:seagreen, 0.35))
lines!(ax, 1:n, bands[:, 3]; color = :seagreen, label = "nowcast")
lines!(ax, 1:n, eventual; color = :black, label = "eventual cases")
scatter!(ax, 1:n, so_far; color = :steelblue, markersize = 6,
    label = "in the list")
axislegend(ax; position = :lt)
fig
```

![](rsrjsoc.png){width=780px height=360px}

The bands are the middle 50% and 95% of the draws.

## What this leaves out

The nowcast treats the fitted delay as known, so its bands are a little too narrow. To estimate the delay and the nowcast together, count the cases by onset and delay and use a [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) with an [`UncertainDelay`](/lib/public#ComposableTuringIDModels.UncertainDelay), as in [the nowcasting tutorial](/tutorials/realtime-nowcast#tutorial-nowcast). A [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) in place of [`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) estimates a reproduction number from the same counts.
