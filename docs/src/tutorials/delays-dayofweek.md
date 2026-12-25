```@meta
CurrentModule = ComposableTuringIDModels
```

# [Reporting delays and day-of-week effects](@id tutorial-delays)

Real surveillance data is rarely a clean count of infections on the day they occur.
Cases are reported after a delay, an incubation period followed by a reporting lag, and the number reported depends on the day of the week.
Tools for real-time estimation such as those of [abbott2020estimating](@citet) build these features into the observation model so the latent infection signal is estimated free of reporting artefacts.

This tutorial keeps the renewal infection core of the [previous example](@ref tutorial-renewal) but replaces the simple observation model with a layered one.
Infections are convolved through two delay distributions and then modulated by a day-of-week reporting pattern.
It also shows the latent process as an ARIMA-style differenced process broadcast to a weekly timescale, and assembles everything with [`IDProblem`](@ref).
The model follows the configuration of the [EpiNow2](https://epiforecasts.io/EpiNow2/) package [abbott2020estimating](@citep) and is fit to daily confirmed COVID-19 cases from Italy's first wave in 2020.

## The model

```math
\begin{aligned}
Z_w &\sim \text{ARIMA}(2,1,1), & R_t &= \exp\!\big(Z_{\lfloor t/7 \rfloor}\big), \\
I_t &= R_t \sum_{s \ge 1} g_s\, I_{t-s}, \\
S_t &= \sum_{s \ge 1} \eta_s\, I_{t-s}, & D_t &= \sum_{s \ge 1} \xi_s\, S_{t-s}, \\
y_t &\sim \mathrm{NegBinomial}\big(\omega_{t \bmod 7}\, D_t, \phi\big),
\end{aligned}
```

where ``\eta`` is the incubation-period pmf, ``\xi`` the reporting-delay pmf, and ``\omega`` a day-of-week reporting multiplier.

## A weekly latent process

The latent process is an ARIMA(2,1,1) from [ComposableTimeSeries.jl](https://github.com/EpiAware/ComposableTimeSeries.jl), given priors by [`LatentSeries`](@ref).
Differencing makes the level a random walk rather than mean-reverting, which suits a reproduction number that can drift.

```@example delays
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: ARIMA, RandomWalk
using ADTypes: AutoMooncake
Random.seed!(20240601)

scale_prior = truncated(Normal(0, 0.125); lower = 0)
arima211 = LatentSeries(ARIMA(2, 1, 1);
    φ = [
        truncated(Normal(0.1, 0.2), 0, 1), truncated(Normal(0.1, 0.05), 0, 1)],
    θ = [truncated(Normal(0.0, 0.2), -1, 1)],
    init = ([Normal(0, 0.2), Normal(0, 0.2)], [Normal(0.3, 0.3)]),
    ϵ_t = HierarchicalNormal(std = scale_prior))
```

The first entry of `init` starts the two differences the autoregression needs and the second starts the level.

[`broadcast_weekly`](@ref) makes the process piecewise-constant by week, drawing a new value each week and holding it for seven days.
This models ``R_t`` as changing weekly rather than daily, which regularises the estimate and cuts the number of latent parameters.

```@example delays
weekly_latent = broadcast_weekly(arima211)
```

## The infection process

As before, a [`Renewal`](@ref) process is driven by a discretised generation interval, here a ``\mathrm{Gamma}(1.4, 1/0.38)`` generation time.
The weekly ``\log R_t`` process built above is folded into the renewal model's `rt` slot.

```@example delays
renewal = Renewal(; generation_time = Gamma(1.4, 1 / 0.38),
    rt = weekly_latent, initialisation = Normal(log(1.0), 1.0))
nothing # hide
```

## A layered observation model

We start from the [`NegativeBinomialError`](@ref) link and build outward.
[`ascertainment_dayofweek`](@ref) wraps it with a partially pooled day-of-week multiplier, so reporting can be systematically higher or lower on particular weekdays.

```@example delays
negbin = NegativeBinomialError(cluster_factor = scale_prior)
dayofweek_negbin = ascertainment_dayofweek(
    negbin; latent_model = HierarchicalNormal(
        std = truncated(Normal(0, 1.25); lower = 0)))
```

[`LatentDelay`](@ref) convolves the expected observations with a delay distribution discretised by double interval censoring.
Two layers compose sequentially, a fixed incubation period from infection to symptom onset and then a reporting delay from onset to report whose parameters are *inferred*.
The reporting delay is an [`UncertainDelay`](@ref), whose `LogNormal` log-scale mean and standard deviation carry priors.
The delay is therefore rediscretised each draw and estimated jointly with the reproduction number rather than fixed from external data.

```@example delays
incubation = LogNormal(1.6, 0.42)   # infection -> symptom onset (fixed)
reporting = UncertainDelay(         # symptom onset -> report (inferred)
    LogNormal, [Normal(0.58, 0.3), truncated(Normal(0.47, 0.2), 0, Inf)];
    max_delay = 8)

observation = LatentDelay(LatentDelay(dayofweek_negbin, incubation), reporting)
```

Each convolution shortens the expected series by `length(pmf) - 1`.
Two stacked delays therefore need the infection process to start that many days before the first report.
[`observation_lead_in`](@ref) reads the number off the assembled chain:

```@example delays
observation_lead_in(observation)
```

The number of observations is the number of reports we have.
The infection process runs over the extra lead-in days needed to support them, derived from the chain (see [What data a model needs](@ref lead-in)).
[`data_requirements`](@ref) says what a chain needs before it is sampled.

## The data

We fit the model to the daily confirmed COVID-19 cases from Italy's first wave, the example series shipped with the EpiNow2 package and stored with the docs.

```@example delays
using CSV, DataFrames
datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "italy_data.csv")
italy = CSV.read(datapath, DataFrame)
n = 42
y_obs = italy.confirm[1:n]

using CairoMakie
fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Confirmed cases")
scatter!(ax, 1:n, y_obs; color = :black)
fig
```

## Assemble and fit

[`IDProblem`](@ref) holds the model and the data it is fitted to as one object.
Printing it shows the whole composition and a summary of the data.

```@example delays
problem = IDProblem(IDModel(renewal, observation), y_obs)
```

The problem carries its own length, so [`data_requirements`](@ref) reads straight off it.
Construction checks the data against the model, so streams that disagree with each other are refused here rather than at build time.
Passing a blank series in place of the reports, `Vector{Missing}(missing, n)`, would instead simulate from the prior.

```@example delays
data_requirements(problem)
```

Fitting the same model to a different series is a new problem rather than a different call.
It is built the way every other part of a composition is respecified, with [Accessors](https://juliaobjects.github.io/Accessors.jl/).

```@example delays
using Accessors
@set problem.data = y_obs[1:28]
```

Fitting conditions on the observed reports, differentiating with the recommended [Mooncake](https://chalk-lab.github.io/Mooncake.jl/) backend, described under [Automatic differentiation backend](@ref ad-backends).
We draw two chains in parallel with `MCMCThreads()`, which gives a cross-chain ``\hat R``.

```@example delays
posterior = as_turing_model(problem)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
nothing # hide
```

The day-of-week effect, the reporting delay, and the weekly reproduction number were all estimated jointly.
Any of them can be swapped, fixed, or removed by editing one line of the composition above.

## Prior versus posterior

Sampling the same model with [`Prior`](https://turinglang.org/) gives a prior draw over the same parameters.
Overlaying it on the posterior with [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/) shows which parameters the six weeks of Italian data moved.

```@example delays
using PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(φ), @varname(θ),
    @varname(std), @varname(cluster_factor)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

The innovation scale ``\sigma`` (`std`) and the negative-binomial overdispersion (`cluster_factor`) tighten under the data.
The autoregressive damping (`φ`) and moving-average (`θ`) coefficients of the ARIMA process stay close to their weakly informative priors.

## Posterior trajectories

`predict` on the problem with a blank series draws new reports for each posterior sample, and `returned` gives `Rt`, the infections and the predicted reports for each.

One helper draws the posterior median with 50% and 95% bands from a `time × draws` matrix.

```@example delays
using Statistics

function ci_ribbon!(ax, ts, paths; color, label)
    qs = [0.025, 0.25, 0.5, 0.75, 0.975]
    b = mapslices(row -> quantile(row, qs), paths; dims = 2)
    band!(ax, ts, b[:, 1], b[:, 5]; color = (color, 0.15))
    band!(ax, ts, b[:, 2], b[:, 4]; color = (color, 0.3))
    lines!(ax, ts, b[:, 3]; color = color, linewidth = 2, label = label)
end
nothing # hide
```

```@example delays
blank = as_turing_model(@set problem.data = Vector{Missing}(missing, n))
draws = vec(returned(blank, predict(blank, chain)))

lead_in = observation_lead_in(observation)
infection_days = (1 - lead_in):n

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
ci_ribbon!(ax1, infection_days, stack(d -> d.Rt, draws); color = :purple,
    label = "posterior median")
hlines!(ax1, [1.0]; color = :grey, linestyle = :dash)
vlines!(ax1, [0.5]; color = :grey, linestyle = :dot)
axislegend(ax1; position = :rt)
ax2 = Axis(fig[2, 1]; xlabel = "Day, numbered from the first report",
    ylabel = "Confirmed cases")
ci_ribbon!(ax2, 1:n, stack(d -> d.generated_y_t, draws); color = :teal,
    label = "posterior predictive")
scatter!(ax2, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
vlines!(ax2, [0.5]; color = :grey, linestyle = :dot)
axislegend(ax2; position = :lt)
linkxaxes!(ax1, ax2)
hidexdecorations!(ax1; grid = false)
fig
```

Both panels are drawn on one calendar, numbered so that day 1 is the first Italian report.
The ``R_t`` panel runs to the left of day 1 as well, over the lead-in the two delays consume.
The dotted line on both panels marks where the reports begin.
Nothing is observed on the lead-in days themselves.
They are estimated from the reports they feed into through the two convolutions, so the band is at its widest there and narrows once the data starts.

The weekly ``R_t`` is piecewise-constant by construction, stepping down past one as the first wave turns over.
The posterior-predictive band tracks all 42 observed Italian reports, the layered observation model having absorbed the reporting pattern rather than the infection signal.

## A time-varying reporting pattern

The day-of-week multiplier above is *static*, one weekly profile held fixed across the series.
Reporting behaviour can itself drift as testing capacity changes or weekend effects strengthen, and the same composition expresses that.
The ascertainment modifier takes any latent model, so replacing the pooled [`HierarchicalNormal`](@ref) weekday effect with a [`BroadcastLatentModel`](@ref) over a process that evolves week to week turns the fixed profile into a time-varying one, at the cost of more latent parameters.
The change is again local to the observation model, leaving the infection and latent ``R_t`` parts untouched.
We keep the static pattern here and flag the richer variant rather than fit it, because the static pattern is identifiable from six weeks of data and a fully time-varying weekday process would not be.

The reporting *delay* can drift in the same way, through the same seam.
An [`UncertainDelay`](@ref) parameter is a prior slot like any other, so replacing its constant log-mean prior with a `RandomWalk` makes the delay distribution itself time-varying.
It is then rediscretised at each time point and applied with a per-time convolution, while the log-scale spread keeps a constant prior.

```@example delays
using Accessors
drifting = UncertainDelay(
    LogNormal,
    [LatentSeries(RandomWalk()), truncated(Normal(0.47, 0.2), 0, Inf)];
    max_delay = 8)
tv_observation = @set observation.delay = drifting
```

As with the weekday profile we flag rather than fit it here, because a delay that drifts day to day asks more of six weeks of data than they can answer.

## References

```@bibliography
Pages = ["delays-dayofweek.md"]
Canonical = false
```
