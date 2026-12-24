# Renewal model with negative-binomial reporting

The renewal equation expresses new infections as a function of past infections weighted by the generation interval, scaled by a time-varying reproduction number $R_t$ [[1](/reference/references#cori2013new)]. Work by [Mishra _et al._ [2]](/reference/references#mishra2020derivation) showed that this construction follows from an age-dependent branching process and pairs with a negative-binomial observation model to give a Bayesian hierarchical model for reported case counts.

This tutorial builds that model from two composed parts and fits it to the test-confirmed COVID-19 cases from South Korea that [Mishra _et al._ [2]](/reference/references#mishra2020derivation) analysed. The parts are a [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) infection process carrying an autoregressive latent process for $\log R_t$, and a [`NegativeBinomialError`](/lib/public#ComposableTuringIDModels.NegativeBinomialError) observation model. The latent $\log R_t$ process is _folded into_ the renewal model rather than supplied as a separate top-level component, because the reproduction number is the renewal model's own parameter process.

## The model

$$\begin{aligned}
Z_t &= \rho\, Z_{t-1} + \epsilon_t, & \epsilon_t &\sim \mathrm{Normal}(0, \sigma), \\
R_t &= \exp(Z_t), \\
I_t &= R_t \sum_{s \ge 1} g_s\, I_{t-s}, \\
y_t &\sim \mathrm{NegBinomial}(I_t, \phi).
\end{aligned}$$

$g_s$ is the discretised generation interval, $\rho$ the autoregressive damping, $\sigma$ the innovation standard deviation, and $\phi$ the observation overdispersion.

## Components

The latent process is a second-order autoregressive model on $\log R_t$ with a [`HierarchicalNormal`](/lib/public#ComposableTuringIDModels.HierarchicalNormal) innovation term, matching [Mishra _et al._ [2]](/reference/references#mishra2020derivation). Strong autocorrelation in the reproduction number is encoded by a first damping prior concentrated near one, $\phi_1 \sim \mathrm{Normal}(0.8, 0.05)$ on $[0,1]$, with a weaker second lag.

```julia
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

```ansi
LatentSeries(AR)
└─ ϵ_t: HierarchicalNormal
```

The infection process needs a discrete generation interval. The [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) takes a continuous distribution and discretises it with double interval censoring [[9](/reference/references#charniga2024best)], using [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl). Following [Mishra _et al._ [2]](/reference/references#mishra2020derivation) we use a $\mathrm{Gamma}(6.5, 0.62)$ serial interval as a proxy for the generation interval. The [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) is the only infection model that carries a generation interval, because it is the only one that uses one. It couples that interval to the latent $\log R_t$ process in its `rt` slot and a prior for the initial infections.

```julia
serial_interval = Gamma(6.5, 0.62)
renewal = Renewal(; generation_time = serial_interval,
    rt = latent, initialisation = Normal(log(1.0), 0.1))
```

```ansi
Renewal
└─ rt: LatentSeries(AR)
   └─ ϵ_t: HierarchicalNormal
```

The stored `generation_time` holds one weight per day. Double interval censoring allows for both infections falling anywhere within their days [[9](/reference/references#charniga2024best)], which is not the same as reading the density at whole days. A generation interval has no mass on day 0, so that day is dropped and the rest renormalised.

```julia
fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Days", ylabel = "Probability")
barplot!(ax, eachindex(renewal.generation_time), renewal.generation_time;
    color = (:teal, 0.4), label = "daily weights")
lines!(ax, 0:0.1:10, pdf.(serial_interval, 0:0.1:10); color = :black,
    label = "continuous density")
axislegend(ax)
fig
```

![](dkxujzw.png){width=760px height=300px}

## The infection process in isolation

The renewal model is a model in its own right, so it can be run without an observation model. Here a [`FixedIntercept`](/lib/public#ComposableTuringIDModels.FixedIntercept) holds $R_t$ constant and `fix` sets the initial infections. Infections grow when $R_t$ is above one and decline when it is below.

```julia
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

![](azmxfce.png){width=760px height=300px}

Reported cases are overdispersed counts of the latent infections. The prior is placed on the cluster factor $\sqrt{1/\phi}$, which is roughly the coefficient of variation of the observation noise and so easier to reason about a priori.

```julia
obs = NegativeBinomialError(cluster_factor = scale_prior)
```

The renewal infection process already carries the latent $R_t$ process, so [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel) needs only it and the observation model.

```julia
model = IDModel(renewal, obs)
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(AR)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

The composed model is also a prior simulator. Passing `missing` observations makes [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model) return generated quantities instead of conditioning on data: the reported cases `generated_y_t`, the latent infections `I_t`, and the latent process `Z_t`.

## The data

[Mishra _et al._ [2]](/reference/references#mishra2020derivation) fit this model to daily test-confirmed COVID-19 cases in South Korea over the first wave of 2020. The series is stored with the docs and read with [CSV](https://csv.juliadata.org) and [DataFrames](https://dataframes.juliadata.org).

```julia
using CSV, DataFrames
datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "south_korea_data.csv")
south_korea = CSV.read(datapath, DataFrame)
```

We fit the growth-and-decline window of the first wave, matching the span used by [Mishra _et al._ [2]](/reference/references#mishra2020derivation), and take the reported cases over it as the observed series.

```julia
tspan = (45, 80)
y_obs = south_korea.cases_new[first(tspan):last(tspan)]
n = length(y_obs)

fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Reported cases")
scatter!(ax, 1:n, y_obs; color = :black)
fig
```

![](ihgcprz.png){width=760px height=300px}

## Fit

Conditioning on the observed counts and sampling with NUTS recovers the posterior. We draw two chains in parallel with `MCMCThreads()` so the posterior is well resolved and the cross-chain $\hat R$ diagnostic is available. The slightly raised target acceptance rate keeps the sampler stable on the hierarchical innovation scale. We differentiate with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/), the recommended backend for this package, described under [Automatic differentiation backend](/benchmarks/ad-comparison#ad-backends).

```julia
posterior = as_turing_model(model, y_obs, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.003125
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 10 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 11 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

Sampling returns a chain whose parameter names are flat. Composition does not namespace by default, so a component's own parameter keeps its plain name however deeply it is nested, and `φ` and `std` below belong to the AR process folded into the renewal model. A few components deliberately prefix their children, and two components that would otherwise use the same name are separated by wrapping one in `PrefixLatentModel` or `PrefixObservationModel`. The `sample` function returns a [FlexiChains](https://github.com/penelopeysm/FlexiChains.jl) chain, which `summarystats` summarises directly.

```julia
using MCMCChains
summarystats(chain)
```

```ansi
[90m╭─[39m[0m[1mFlexiSummary (9 statistics)[22m[90m ─────────────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [37m  iter    collapsed[39m                                                          [90m│[39m
[90m│[39m [37m  chain   collapsed[39m                                                          [90m│[39m
[90m│[39m [38;5;209m↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95][39m          [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (41)[22m[90m ── AbstractPPL.VarName[39m                                       [90m│[39m
[90m│[39m  [32mFloat64[39m  init[1], init[2], φ[1], φ[2], std, ϵ_t[1], ϵ_t[2], ϵ_t[3], …       [90m│[39m
[90m│[39m           ϵ_t[30], ϵ_t[31], ϵ_t[32], ϵ_t[33], ϵ_t[34], init_incidence        [90m│[39m
[90m│[39m           cluster_factor                                                     [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std     …  rhat    q5       q50      q95             [90m│[39m
[90m│[39m  init[1]       0.0227   0.2062     1.0051  -0.3107  0.0210   0.3686          [90m│[39m
[90m│[39m  init[2]       -0.0010  0.1972     0.9988  -0.3334  -0.0018  0.3160          [90m│[39m
[90m│[39m  φ[1]          0.8118   0.0416     1.0017  0.7372   0.8138   0.8772          [90m│[39m
[90m│[39m  φ[2]          0.0819   0.0364     1.0160  0.0270   0.0798   0.1473          [90m│[39m
[90m│[39m  std           0.4232   0.0487  …  1.0100  0.3460   0.4214   0.5064          [90m│[39m
[90m│[39m  ϵ_t[1]        0.3619   0.7625     1.0051  -0.9344  0.4016   1.4797          [90m│[39m
[90m│[39m  ϵ_t[2]        0.9969   0.8281     1.0016  -0.5548  1.0111   2.3704          [90m│[39m
[90m│[39m  ϵ_t[3]        1.1736   0.8618     1.0026  -0.3195  1.2084   2.4831          [90m│[39m
[90m│[39m  ϵ_t[4]        1.2875   0.8459     1.0130  -0.1761  1.2625   2.6799          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[28]       -0.0328  0.4240     0.9991  -0.6785  -0.0313  0.6574          [90m│[39m
[90m│[39m  ϵ_t[29]       0.1718   0.4091     1.0005  -0.5227  0.1615   0.8334          [90m│[39m
[90m│[39m  ϵ_t[30]       -0.3549  0.4381  …  1.0024  -1.0775  -0.3731  0.3426          [90m│[39m
[90m│[39m  ϵ_t[31]       0.1810   0.4449     1.0039  -0.5366  0.1887   0.9418          [90m│[39m
[90m│[39m  ϵ_t[32]       0.5273   0.4348     1.0028  -0.1708  0.5426   1.2722          [90m│[39m
[90m│[39m  ϵ_t[33]       0.6220   0.4566     1.0113  -0.1104  0.6189   1.3165          [90m│[39m
[90m│[39m  ϵ_t[34]       1.3002   0.4554     1.0000  0.5659   1.3055   2.0376          [90m│[39m
[90m│[39m  init_incide…  -0.0288  0.0903  …  1.0079  -0.1885  -0.0293  0.1146          [90m│[39m
[90m│[39m  cluster_fac…  0.0821   0.0707     1.0653  0.0016   0.0627   0.2146          [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

## Prior versus posterior

Sampling the _same_ model with [`Prior`](https://turinglang.org/), ignoring the observations, gives a prior draw over the same parameters. Overlaying it on the posterior shows which parameters moved. We load a [Makie](https://docs.makie.org) backend and [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/). The FlexiChains PairPlots extension turns a chain subset to a few keys with `chain[[...]]` into a `PairPlots.Series`, so prior and posterior overlay on one corner plot.

```julia
using PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(φ), @varname(std),
    @varname(cluster_factor), @varname(init_incidence)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](wdzbxdp.png){width=1035px height=962px}

The innovation scale $\sigma$ (`std`) is sharply updated away from its prior, so the data are informative about how much $\log R_t$ moves. The autoregressive damping (`φ`), the cluster factor and the initial infections stay closer to their priors on this short window.

## Posterior trajectories

`predict` on the model with `missing` observations draws new reports for each posterior sample. `returned` then gives everything the model computed for each draw, including `Rt`, the infections `I_t` and the predicted reports `generated_y_t`.

One helper draws the posterior median with 50% and 95% bands from a `time × draws` matrix.

```julia
function ci_ribbon!(ax, ts, paths; color, label)
    qs = [0.025, 0.25, 0.5, 0.75, 0.975]
    b = mapslices(row -> quantile(row, qs), paths; dims = 2)
    band!(ax, ts, b[:, 1], b[:, 5]; color = (color, 0.15))
    band!(ax, ts, b[:, 2], b[:, 4]; color = (color, 0.3))
    lines!(ax, ts, b[:, 3]; color = color, linewidth = 2, label = label)
end
```

```julia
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

![](wyvmpwr.png){width=760px height=620px}

The posterior-predictive band tracks the observed South Korean series closely. The $R_t$ path recovers the first-wave turn-over, with an early rise well above one, a fall through $R_t = 1$ as the wave peaks, and a decline below one as cases drop.

## Forecasting the next weeks

The same fitted model forecasts out of sample in one call. The latent autoregression is non-centred, so [`forecast`](/lib/public#ComposableTimeSeries.forecast) carries each posterior draw forward and then draws the future reported cases. It holds the fitted parameters and the in-sample $\log R_t$ path fixed, and continues the process over the horizon with fresh prior innovations. The forecast is read in the same way as the fit, from a blank model that runs over the horizon too. Cases are on a log scale because the forecast interval widens quickly.

```julia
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

![](efhmrac.png){width=760px height=620px}

## Swap a component

The parts share one interface, so an alternative observation assumption is a one-line change. Swapping the negative-binomial reporting for a [`PoissonError`](/lib/public#ComposableTuringIDModels.PoissonError) leaves the renewal infection process and its latent $R_t$ process untouched.

```julia
using ComposableTuringIDModels: swap
poisson_model = swap(
    err -> err isa NegativeBinomialError ? PoissonError() : err, model)
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(AR)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: PoissonError
```

[`swap`](/lib/public#ComposableTuringIDModels.swap) walks the observation chain, replaces every component matching the predicate and rebuilds each wrapper around its replacement. See [Inspecting and updating an observation chain](/explanation/design#obs-traversal) for the general form, which also targets a single stream of a [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations).

## References
1. A. Cori, N. M. Ferguson, C. Fraser and S. Cauchemez. _A new framework and software to estimate time-varying              reproduction numbers during epidemics_. [American Journal of Epidemiology **178**, 1505–1512](https://doi.org/10.1093/aje/kwt133) (2013).

2. S. Mishra, T. Berah, T. A. Mellan, H. J. Unwin, M. A. Vollmer, K. V. Parag, A. Gandy, S. Flaxman and S. Bhatt. _On the derivation of the renewal equation from an age-dependent              branching process: an epidemic modelling perspective_, arXiv preprint arXiv:2006.16487 (2020).

3. K. Charniga, S. W. Park, A. R. Akhmetzhanov, A. Cori, J. Dushoff, S. Funk and others. _Best practices for estimating and reporting epidemiological delay              distributions of infectious diseases_. [PLoS Computational Biology **20**, e1012520](https://doi.org/10.1371/journal.pcbi.1012520) (2024).
