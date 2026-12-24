```@meta
CurrentModule = ComposableTuringIDModels
```

# [Renewal model with negative-binomial reporting](@id tutorial-renewal)

The renewal equation expresses new infections as a function of past infections weighted by the generation interval, scaled by a time-varying reproduction number ``R_t`` [cori2013new](@citep).
Work by [mishra2020derivation](@citet) showed that this construction follows from an age-dependent branching process and pairs with a negative-binomial observation model to give a Bayesian hierarchical model for reported case counts.

This tutorial builds that model from two composed parts and fits it to the test-confirmed COVID-19 cases from South Korea that [mishra2020derivation](@citet) analysed.
The parts are a [`Renewal`](@ref) infection process carrying an autoregressive latent process for ``\log R_t``, and a [`NegativeBinomialError`](@ref) observation model.
The latent ``\log R_t`` process is *folded into* the renewal model rather than supplied as a separate top-level component, because the reproduction number is the renewal model's own parameter process.

## The model

```math
\begin{aligned}
Z_t &= \rho\, Z_{t-1} + \epsilon_t, & \epsilon_t &\sim \mathrm{Normal}(0, \sigma), \\
R_t &= \exp(Z_t), \\
I_t &= R_t \sum_{s \ge 1} g_s\, I_{t-s}, \\
y_t &\sim \mathrm{NegBinomial}(I_t, \phi).
\end{aligned}
```

``g_s`` is the discretised generation interval, ``\rho`` the autoregressive damping, ``\sigma`` the innovation standard deviation, and ``\phi`` the observation overdispersion.

## Components

The latent process is a second-order autoregressive model on ``\log R_t`` with a [`HierarchicalNormal`](@ref) innovation term, matching [mishra2020derivation](@citet).
Strong autocorrelation in the reproduction number is encoded by a first damping prior concentrated near one, ``\phi_1 \sim \mathrm{Normal}(0.8, 0.05)`` on ``[0,1]``, with a weaker second lag.

```@example renewal
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: AR
using ComposableTuringIDModels: forecast
using ADTypes: AutoMooncake
using CairoMakie, Statistics
Random.seed!(1234)

scale_prior = truncated(Normal(0, 0.125); lower = 0)
latent = LatentSeries(
    AR(2); φ = [truncated(Normal(0.8, 0.05), 0, 1),
        truncated(Normal(0.1, 0.05), 0, 1)],
    init = [Normal(0.0, 0.2), Normal(0.0, 0.2)],
    ϵ_t = HierarchicalNormal(std = scale_prior))
```

The infection process needs a discrete generation interval.
The [`Renewal`](@ref) takes a continuous distribution and discretises it with double interval censoring [charniga2024best](@citep), using [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl).
Following [mishra2020derivation](@citet) we use a ``\mathrm{Gamma}(6.5, 0.62)`` serial interval as a proxy for the generation interval.
The [`Renewal`](@ref) is the only infection model that carries a generation interval, because it is the only one that uses one.
It couples that interval to the latent ``\log R_t`` process in its `rt` slot and a prior for the initial infections.

```@example renewal
serial_interval = Gamma(6.5, 0.62)
renewal = Renewal(; generation_time = serial_interval,
    rt = latent, initialisation = Normal(log(1.0), 0.1))
```

The stored `generation_time` holds one weight per day, `kernel` from day 1 and `same_day` for day 0.
Double interval censoring allows for both infections falling anywhere within their days [charniga2024best](@citep), which is not the same as reading the density at whole days.
Two infections can so fall on the same day, however long the shortest interval, and the renewal counts them.

```@example renewal
fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Days", ylabel = "Probability")
(; kernel, same_day) = renewal.generation_time
barplot!(ax, 0:length(kernel), [same_day; kernel];
    color = (:teal, 0.4), label = "daily weights")
lines!(ax, 0:0.1:10, pdf.(serial_interval, 0:0.1:10); color = :black,
    label = "continuous density")
axislegend(ax)
fig
```

## The infection process in isolation

The renewal model is a model in its own right, so it can be run without an observation model.
Here a [`FixedIntercept`](@ref) holds ``R_t`` constant and `fix` sets the initial infections.
Infections grow when ``R_t`` is above one and decline when it is below.

```@example renewal
fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Infections Iₜ", yscale = log10)
for (R, color) in ((1.2, :purple), (1.0, :grey), (0.8, :teal))
    constant = Renewal(; generation_time = renewal.generation_time,
        rt = FixedIntercept(log(R)), initialisation = Normal())
    run = fix(as_turing_model(constant, 60), (init_incidence = log(100.0),))()
    lines!(ax, 1:60, run.I_t; color = color, linewidth = 2, label = "Rₜ = $R")
end
axislegend(ax; position = :lt)
fig
```

Reported cases are overdispersed counts of the latent infections.
The prior is placed on the cluster factor ``\sqrt{1/\phi}``, which is roughly the coefficient of variation of the observation noise and so easier to reason about a priori.

```@example renewal
obs = NegativeBinomialError(cluster_factor = scale_prior)
nothing # hide
```

The renewal infection process already carries the latent ``R_t`` process, so [`IDModel`](@ref) needs only it and the observation model.

```@example renewal
model = IDModel(renewal, obs)
```

The composed model is also a prior simulator.
Passing `missing` observations makes [`as_turing_model`](@ref) return generated quantities instead of conditioning on data: the reported cases `generated_y_t`, the latent infections `I_t`, and the latent process `Z_t`.

## The data

[mishra2020derivation](@citet) fit this model to daily test-confirmed COVID-19 cases in South Korea over the first wave of 2020.
The series is stored with the docs and read with [CSV](https://csv.juliadata.org) and [DataFrames](https://dataframes.juliadata.org).

```@example renewal
using CSV, DataFrames
datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "south_korea_data.csv")
south_korea = CSV.read(datapath, DataFrame)
nothing # hide
```

We fit the growth-and-decline window of the first wave, matching the span used by [mishra2020derivation](@citet), and take the reported cases over it as the observed series.

```@example renewal
tspan = (45, 80)
y_obs = south_korea.cases_new[first(tspan):last(tspan)]
n = length(y_obs)

fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Reported cases")
scatter!(ax, 1:n, y_obs; color = :black)
fig
```

## Fit

Conditioning on the observed counts and sampling with NUTS recovers the posterior.
We draw two chains in parallel with `MCMCThreads()` so the posterior is well resolved and the cross-chain ``\hat R`` diagnostic is available.
The slightly raised target acceptance rate keeps the sampler stable on the hierarchical innovation scale.
We differentiate with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/), the recommended backend for this package, described under [Automatic differentiation backend](@ref ad-backends).

```@example renewal
posterior = as_turing_model(model, y_obs, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
nothing # hide
```

Sampling returns a chain whose parameter names are flat.
Composition does not namespace by default, so a component's own parameter keeps its plain name however deeply it is nested, and `φ` and `std` below belong to the AR process folded into the renewal model.
A few components deliberately prefix their children, and two components that would otherwise use the same name are separated by wrapping one in `PrefixLatentModel` or `PrefixObservationModel`.
The `sample` function returns a [FlexiChains](https://github.com/penelopeysm/FlexiChains.jl) chain, which `summarystats` summarises directly.

```@example renewal
using MCMCChains
summarystats(chain)
```

## Prior versus posterior

Sampling the *same* model with [`Prior`](https://turinglang.org/), ignoring the observations, gives a prior draw over the same parameters.
Overlaying it on the posterior shows which parameters moved.
We load a [Makie](https://docs.makie.org) backend and [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/).
The FlexiChains PairPlots extension turns a chain subset to a few keys with `chain[[...]]` into a `PairPlots.Series`, so prior and posterior overlay on one corner plot.

```@example renewal
using PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(φ), @varname(std),
    @varname(cluster_factor), @varname(init_incidence)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

The innovation scale ``\sigma`` (`std`) is sharply updated away from its prior, so the data are informative about how much ``\log R_t`` moves.
The autoregressive damping (`φ`), the cluster factor and the initial infections stay closer to their priors on this short window.

## Posterior trajectories

`predict` on the model with `missing` observations draws new reports for each posterior sample.
`returned` then gives everything the model computed for each draw, including `Rt`, the infections `I_t` and the predicted reports `generated_y_t`.

One helper draws the posterior median with 50% and 95% bands from a `time × draws` matrix.

```@example renewal
function ci_ribbon!(ax, ts, paths; color, label)
    qs = [0.025, 0.25, 0.5, 0.75, 0.975]
    b = mapslices(row -> quantile(row, qs), paths; dims = 2)
    band!(ax, ts, b[:, 1], b[:, 5]; color = (color, 0.15))
    band!(ax, ts, b[:, 2], b[:, 4]; color = (color, 0.3))
    lines!(ax, ts, b[:, 3]; color = color, linewidth = 2, label = label)
end
nothing # hide
```

```@example renewal
blank = as_turing_model(model, missing, n)
draws = vec(returned(blank, predict(blank, chain)))

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
ci_ribbon!(ax1, 1:n, stack(d -> d.Rt, draws); color = :purple,
    label = "posterior median")
hlines!(ax1, [1.0]; color = :grey, linestyle = :dash)
axislegend(ax1; position = :rt)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Reported cases")
ci_ribbon!(ax2, 1:n, stack(d -> d.generated_y_t, draws); color = :teal,
    label = "posterior predictive")
scatter!(ax2, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax2; position = :lt)
fig
```

The posterior-predictive band tracks the observed South Korean series closely.
The ``R_t`` path recovers the first-wave turn-over, with an early rise well above one, a fall through ``R_t = 1`` as the wave peaks, and a decline below one as cases drop.

## Forecasting the next weeks

The same fitted model forecasts out of sample in one call.
The latent autoregression is non-centred, so [`forecast`](@ref) carries each posterior draw forward and then draws the future reported cases.
It holds the fitted parameters and the in-sample ``\log R_t`` path fixed, and continues the process over the horizon with fresh prior innovations.
The forecast is read in the same way as the fit, from a blank model that runs over the horizon too.
Cases are on a log scale because the forecast interval widens quickly.

```@example renewal
h = 14
ahead = (n + 1):(n + h)
fc = forecast(model, y_obs, chain, h)
fc_draws = vec(returned(as_turing_model(model, missing, n + h), fc))

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
ci_ribbon!(ax1, 1:(n + h), stack(d -> d.Rt, fc_draws); color = :purple,
    label = "posterior median")
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Reported cases",
    yscale = Makie.pseudolog10, yticks = [0, 10, 100, 1_000, 10_000])
scatter!(ax2, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
ci_ribbon!(ax2, ahead, stack(d -> d.generated_y_t[ahead], fc_draws);
    color = :teal, label = "forecast")
vlines!(ax1, [n + 0.5]; color = :grey, linestyle = :dash)
vlines!(ax2, [n + 0.5]; color = :grey, linestyle = :dash)
axislegend(ax2; position = :lt)
fig
```

## Swap a component

The parts share one interface, so an alternative observation assumption is a one-line change.
Swapping the negative-binomial reporting for a [`PoissonError`](@ref) leaves the renewal infection process and its latent ``R_t`` process untouched.

```@example renewal
using ComposableTuringIDModels: swap
poisson_model = swap(
    err -> err isa NegativeBinomialError ? PoissonError() : err, model)
```

[`swap`](@ref) walks the observation chain, replaces every component matching the predicate and rebuilds each wrapper around its replacement.
See [Inspecting and updating an observation chain](@ref obs-traversal) for the general form, which also targets a single stream of a [`SplitObservations`](@ref).

## References

```@bibliography
Pages = ["renewal-negbin.md"]
Canonical = false
```
