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

![](fkigdpw.png){width=760px height=300px}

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

![](cdcpngt.png){width=760px height=300px}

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

![](rpebugb.png){width=760px height=300px}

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
[36m[1m└ [22m[39m  ϵ = 0.003125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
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
[90m│[39m  init[1]       0.0232   0.1944     1.0033  -0.3103  0.0214   0.3374          [90m│[39m
[90m│[39m  init[2]       -0.0023  0.1956     1.0001  -0.3145  0.0004   0.2924          [90m│[39m
[90m│[39m  φ[1]          0.8206   0.0426     1.0068  0.7486   0.8254   0.8874          [90m│[39m
[90m│[39m  φ[2]          0.0794   0.0411     1.0120  0.0105   0.0786   0.1495          [90m│[39m
[90m│[39m  std           0.4183   0.0460  …  1.0054  0.3408   0.4179   0.4872          [90m│[39m
[90m│[39m  ϵ_t[1]        0.4432   0.8455     1.0092  -0.8112  0.3777   1.8462          [90m│[39m
[90m│[39m  ϵ_t[2]        1.0147   0.8447     1.0205  -0.3569  1.0088   2.4960          [90m│[39m
[90m│[39m  ϵ_t[3]        1.1889   0.9307     1.0140  -0.3203  1.1928   2.7281          [90m│[39m
[90m│[39m  ϵ_t[4]        1.3099   0.8071     0.9993  -0.0806  1.2782   2.6981          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[28]       -0.0110  0.4411     1.0210  -0.8263  0.0031   0.6723          [90m│[39m
[90m│[39m  ϵ_t[29]       0.1874   0.4261     1.0056  -0.5580  0.2045   0.8563          [90m│[39m
[90m│[39m  ϵ_t[30]       -0.3484  0.4750  …  1.0113  -1.0593  -0.3729  0.4369          [90m│[39m
[90m│[39m  ϵ_t[31]       0.2025   0.4551     1.0016  -0.5491  0.2026   0.9590          [90m│[39m
[90m│[39m  ϵ_t[32]       0.5215   0.4448     1.0213  -0.2073  0.5067   1.2306          [90m│[39m
[90m│[39m  ϵ_t[33]       0.6704   0.4052     1.0083  -0.0009  0.6711   1.3242          [90m│[39m
[90m│[39m  ϵ_t[34]       1.2847   0.4390     1.0188  0.5761   1.3027   1.9896          [90m│[39m
[90m│[39m  init_incide…  -0.0381  0.0942  …  1.0010  -0.1839  -0.0386  0.1085          [90m│[39m
[90m│[39m  cluster_fac…  0.0946   0.0584     1.0635  0.0215   0.0821   0.2068          [90m│[39m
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

![](xwedxtm.png){width=1035px height=963px}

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

![](wbcfgya.png){width=760px height=620px}

The posterior-predictive band tracks the observed South Korean series closely. The $R_t$ path recovers the first-wave turn-over, with an early rise well above one, a fall through $R_t = 1$ as the wave peaks, and a decline below one as cases drop.

## Forecasting the next weeks

The same fitted model forecasts out of sample in one call. The latent autoregression is non-centred, so [`forecast`](/lib/public#ComposableTimeSeries.forecast-Tuple{IDModel,%20Any,%20Any,%20Integer}) carries each posterior draw forward and then draws the future reported cases. It holds the fitted parameters and the in-sample $\log R_t$ path fixed, and continues the process over the horizon with fresh prior innovations. The forecast is read in the same way as the fit, from a blank model that runs over the horizon too. Cases are on a log scale because the forecast interval widens quickly.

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

![](xpodimj.png){width=760px height=620px}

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
