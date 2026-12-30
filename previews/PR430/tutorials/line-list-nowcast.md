# From a line list to a nowcast

A line list has a row for each reported case, with the dates of its events. This tutorial takes a list with dates of onset and report, and estimates the delay between the two together with how many people became ill on each of the last few days.

## The line list

We simulate 800 cases of a growing outbreak, and keep those reported by the day the list was made. The delay from onset to report is log-normal, with a log mean of 1.6 and a log standard deviation of 0.5.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: define_y_t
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

## One model for the delay and the onsets

Count the cases in the list by their day of onset and their delay in days. [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) compares each count with the onsets expected that day times the share of cases with that delay, and estimates both. A case with a long delay is less likely to be in the list yet, so the delays in the list are too short. The model allows for this, as it leaves out the counts that could not have been seen by the last day.

```julia
n = length(days)
delay = UncertainDelay(LogNormal,
    [Normal(1, 1), truncated(Normal(0.5, 0.5); lower = 0)]; max_delay = 30)
onsets = DirectInfections(;
    Z = LatentSeries(RandomWalk()), initialisation = Normal(1, 1))
model = IDModel(onsets, ReportTriangle(NegativeBinomialError(), delay))

cases = (reference = Dates.value.(linelist.onset .- first_day) .+ 1,
    delay = Dates.value.(linelist.report .- linelist.onset),
    count = ones(Int, nrow(linelist)))
triangle = define_y_t(model.observation_model, cases, zeros(n); now = n)
chain = sample(Xoshiro(2), as_turing_model(model, triangle, n),
    NUTS(1000, 0.9; adtype = AutoMooncake()), MCMCThreads(), 500, 2;
    progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.05
```

`max_delay` is the longest delay the model allows for, in days.

## The delay

Each draw of the two parameters gives a delay.

```julia
delays = LogNormal.(
    vec(chain[@varname(delay.param1)]), vec(chain[@varname(delay.param2)]))

function ribbon!(ax, x, draws; label)
    q = mapslices(
        row -> quantile(row, [0.025, 0.25, 0.5, 0.75, 0.975]), draws; dims = 2)
    band!(ax, x, q[:, 1], q[:, 5]; color = (:seagreen, 0.2))
    band!(ax, x, q[:, 2], q[:, 4]; color = (:seagreen, 0.35))
    lines!(ax, x, q[:, 3]; color = :seagreen, label)
end

x = 0.1:0.1:20
fig = Figure(; size = (780, 320))
ax = Axis(fig[1, 1]; xlabel = "Days from onset to report", ylabel = "Density")
hist!(ax, cases.delay; bins = -0.5:20.5, normalization = :pdf,
    color = (:steelblue, 0.3), label = "in the list")
ribbon!(ax, x, stack(d -> pdf.(d, x), delays); label = "estimate")
lines!(ax, x, pdf.(LogNormal(1.6, 0.5), x); color = :black, label = "truth")
axislegend(ax)
fig
```

![](rsrjsoc.png){width=780px height=320px}

The mean delay has this median and 95% interval, in days, for a true mean of 5.6.

```julia
round.(quantile(mean.(delays), [0.5, 0.025, 0.975]); digits = 1)
```

```ansi
3-element Vector{Float64}:
 5.3
 5.1
 5.7
```

## The nowcast

The nowcast is the cases in the list plus a draw of those not reported yet. Give the counts not seen yet as `missing`, and `predict` draws them for each draw of the delay and the onsets. The uncertainty in the delay is then part of the nowcast.

```julia
unseen = ReportingTriangle(
    ifelse.(triangle.observed, triangle.counts, missing),
    trues(size(triangle.observed)), triangle.Dmax)
complete = as_turing_model(model, unseen, n)
drawn = vec(returned(complete, predict(Xoshiro(3), complete, chain)))
nowcast = stack(d -> vec(sum(d.generated_y_t.counts; dims = 2)), drawn)

fig = Figure(; size = (780, 360))
ax = Axis(fig[1, 1]; xlabel = "Day of onset", ylabel = "Cases",
    xtickformat = xs -> string.(first_day .+ Day.(round.(Int, xs) .- 1)))
ribbon!(ax, 1:n, nowcast; label = "nowcast")
lines!(ax, 1:n, eventual; color = :black, label = "eventual cases")
scatter!(ax, 1:n, so_far; color = :steelblue, markersize = 6,
    label = "in the list")
axislegend(ax; position = :lt)
fig
```

![](sbzjpye.png){width=780px height=360px}

In both plots the bands are the middle 50% and 95% of the draws.

A [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) in place of [`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) estimates a reproduction number from the same list. For a list with more than two events, or with outcomes, see [`ObservedEvents`](/lib/public#ComposableTuringIDModels.ObservedEvents).
