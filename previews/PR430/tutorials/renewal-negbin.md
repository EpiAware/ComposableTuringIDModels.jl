# Renewal model with negative-binomial reporting

The renewal equation expresses new infections as a function of past infections weighted by the generation interval, scaled by a time-varying reproduction number $R_t$ [[1](/reference/references#cori2013new)]. [Mishra _et al._ [2]](/reference/references#mishra2020derivation) showed that this construction follows from an age-dependent branching process and pairs with a negative-binomial observation model to give a Bayesian hierarchical model for reported case counts.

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

The latent process is a second-order autoregressive model on $\log R_t$ with a [`HierarchicalNormal`](/lib/public#ComposableTuringIDModels.HierarchicalNormal) innovation term, matching [Mishra _et al._ [2]](/reference/references#mishra2020derivation). Strong autocorrelation in the reproduction number is encoded by a first damping prior concentrated near one, $\rho_1 \sim \mathrm{Normal}(0.8, 0.05)$ on $[0,1]$, with a weaker second lag.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: forecast
using ADTypes: AutoMooncake
Random.seed!(1234)

latent = AR(
    damp = [truncated(Normal(0.8, 0.05), 0, 1),
        truncated(Normal(0.1, 0.05), 0, 1)],
    init = [Normal(0.0, 0.2), Normal(0.0, 0.2)],
    ϵ_t = HierarchicalNormal(std = HalfNormal(0.1)))
```

```ansi
AR
└─ ϵ_t: HierarchicalNormal
```

The infection process needs a discrete generation interval. [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) takes a continuous distribution and discretises it with double interval censoring [[9](/reference/references#charniga2024best)], using [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl). Following [Mishra _et al._ [2]](/reference/references#mishra2020derivation) we use a $\mathrm{Gamma}(6.5, 0.62)$ serial interval as a proxy for the generation interval. [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) is the only infection model that carries a generation interval, because it is the only one that uses one. It couples that interval to the latent $\log R_t$ process in its `rt` slot and a prior for the initial infections.

```julia
renewal = Renewal(; generation_time = Gamma(6.5, 0.62),
    rt = latent, initialisation = Normal(log(1.0), 0.1))
renewal.gen_int
```

```ansi
8-element Vector{Float64}:
 0.02666313409560092
 0.14059778064943765
 0.2502660305615847
 0.24789569560506866
 0.17317511634177873
 0.09635404000022178
 0.04573437575216379
 0.019313826994143694
```

The stored `gen_int` is a probability vector, the continuous serial interval binned into daily weights that sum to one. Double interval censoring is not the same as evaluating the continuous density at integer days. It accounts for both the primary and secondary events falling anywhere within their days [[9](/reference/references#charniga2024best)]. The lag-0 bin is dropped and the weights renormalised over the days kept, so the discrete interval is a little shorter and a little tighter than the $\mathrm{Gamma}$ behind it.

```julia
using Statistics
lags = 1:length(renewal.gen_int)
discrete_mean = sum(lags .* renewal.gen_int)
discrete_sd = sqrt(sum((lags .- discrete_mean) .^ 2 .* renewal.gen_int))
serial_interval = Gamma(6.5, 0.62)
(discrete = round.((discrete_mean, discrete_sd), digits = 2),
    continuous = round.((mean(serial_interval), std(serial_interval)), digits = 2))
```

```ansi
(discrete = (3.97, 1.53), continuous = (4.03, 1.58))
```

## The infection process in isolation

The renewal model is a model in its own right, so it can be exercised without an observation model. Pinning its reproduction-number process to a known trajectory isolates the contribution of the renewal equation. With the latent folded in, that means building a renewal model whose `rt` slot is a deterministic [`FixedIntercept`](/lib/public#ComposableTuringIDModels.FixedIntercept) latent, giving a constant $\log R_t$, and fixing the initial-infections parameter. The same [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model) call that composes into the full model then runs the infection process standalone, returning its infections `I_t` and the internal latent draw `Z_t`.

```julia
fixed_logR = log(1.4)
renewal_fixed = Renewal(; generation_time = renewal.gen_int,
    rt = FixedIntercept(fixed_logR), initialisation = Normal())
demo = fix(as_turing_model(renewal_fixed, 60), (init_incidence = 0.0,))()
(constant_Rt = round(exp(first(demo.Z_t)), digits = 2),
    grows = demo.I_t[end] > demo.I_t[1])
```

```ansi
(constant_Rt = 1.4, grows = true)
```

A constant $R_t > 1$ grows incidence. A $\log R_t$ path that declined through zero would instead produce the textbook turn-over, with incidence growing, decelerating as $R_t \to 1$, and falling once $R_t < 1$. Driving the renewal model with a richer fixed path means swapping the [`FixedIntercept`](/lib/public#ComposableTuringIDModels.FixedIntercept) latent for a deterministic latent of the desired shape.

Reported cases are overdispersed counts of the latent infections. The prior is placed on the cluster factor $\sqrt{1/\phi}$, which is roughly the coefficient of variation of the observation noise and so easier to reason about a priori.

```julia
obs = NegativeBinomialError(cluster_factor = HalfNormal(0.1))
```

The renewal infection process already carries the latent $R_t$ process, so [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel) needs only it and the observation model.

```julia
model = IDModel(renewal, obs)
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: AR
│     └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

The composed model is also a prior simulator. Passing `missing` observations makes [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model) return generated quantities instead of conditioning on data: the reported cases `generated_y_t`, the latent infections `I_t`, and the latent process `Z_t`. Here we go straight to real data.

## The data

[Mishra _et al._ [2]](/reference/references#mishra2020derivation) fit this model to daily test-confirmed COVID-19 cases in South Korea over the first wave of 2020. The series is stored with the docs and read with [CSV](https://csv.juliadata.org) and [DataFrames](https://dataframes.juliadata.org).

```julia
using CSV, DataFrames
datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "south_korea_data.csv")
south_korea = CSV.read(datapath, DataFrame)
first(south_korea, 5)
```

We fit the growth-and-decline window of the first wave, matching the span used by [Mishra _et al._ [2]](/reference/references#mishra2020derivation), and take the reported cases over it as the observed series.

```julia
tspan = (45, 80)
y_obs = south_korea.cases_new[first(tspan):last(tspan)]
n = length(y_obs)
(n = n, total_cases = sum(y_obs),
    from = south_korea.date[first(tspan)], to = south_korea.date[last(tspan)])
```

```ansi
(n = 36, total_cases = 8537, from = Dates.Date("2020-02-13"), to = Dates.Date("2020-03-19"))
```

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
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 17 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 4 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 21 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

Sampling returns a chain whose parameter names are flat. Composition does not namespace by default, so a component's own parameter keeps its plain name however deeply it is nested, and `damp` and `std` below belong to the AR process folded into the renewal model. A few components deliberately prefix their children, and two components that would otherwise use the same name are separated by wrapping one in `PrefixLatentModel` or `PrefixObservationModel`. `sample` returns a [FlexiChains](https://github.com/penelopeysm/FlexiChains.jl) chain, which `summarystats` summarises directly.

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
[90m│[39m  [32mFloat64[39m  init[1], init[2], damp[1], damp[2], std, ϵ_t[1], ϵ_t[2], ϵ_t[3], … [90m│[39m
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
[90m│[39m  init[1]       0.0189   0.1903     1.0209  -0.2988  0.0162   0.3267          [90m│[39m
[90m│[39m  init[2]       -0.0077  0.1919     1.0002  -0.3014  -0.0074  0.3109          [90m│[39m
[90m│[39m  damp[1]       0.8135   0.0396     1.0073  0.7445   0.8148   0.8732          [90m│[39m
[90m│[39m  damp[2]       0.0827   0.0366     1.0010  0.0269   0.0800   0.1412          [90m│[39m
[90m│[39m  std           0.4270   0.0463  …  1.0064  0.3484   0.4268   0.5049          [90m│[39m
[90m│[39m  ϵ_t[1]        0.4365   0.8044     1.0418  -0.7692  0.4129   1.8502          [90m│[39m
[90m│[39m  ϵ_t[2]        1.0259   0.7769     0.9983  -0.2356  0.9959   2.2666          [90m│[39m
[90m│[39m  ϵ_t[3]        0.9856   0.8975     1.0374  -0.5733  0.9852   2.4203          [90m│[39m
[90m│[39m  ϵ_t[4]        1.1358   0.8893     1.0141  -0.2927  1.1786   2.6568          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[28]       0.0192   0.3958     1.0004  -0.6389  0.0305   0.6596          [90m│[39m
[90m│[39m  ϵ_t[29]       0.1637   0.4076     1.0080  -0.5364  0.1641   0.8186          [90m│[39m
[90m│[39m  ϵ_t[30]       -0.3363  0.4061  …  1.0031  -0.9404  -0.3513  0.3636          [90m│[39m
[90m│[39m  ϵ_t[31]       0.1878   0.4171     0.9989  -0.4684  0.1945   0.8393          [90m│[39m
[90m│[39m  ϵ_t[32]       0.5879   0.4313     1.0002  -0.1055  0.6062   1.2579          [90m│[39m
[90m│[39m  ϵ_t[33]       0.5971   0.3746     1.0041  0.0522   0.5816   1.1946          [90m│[39m
[90m│[39m  ϵ_t[34]       1.3032   0.3937     0.9989  0.6981   1.3203   1.8775          [90m│[39m
[90m│[39m  init_incide…  -0.0323  0.0998  …  1.0022  -0.1979  -0.0331  0.1256          [90m│[39m
[90m│[39m  cluster_fac…  0.0825   0.0554     1.0235  0.0083   0.0722   0.1941          [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

## Prior versus posterior

Sampling the _same_ model with [`Prior`](https://turinglang.org/), ignoring the observations, gives a prior draw over the same parameters. Overlaying it on the posterior shows which parameters moved. We load a [Makie](https://docs.makie.org) backend and [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/). The FlexiChains PairPlots extension turns a chain subset to a few keys with `chain[[...]]` into a `PairPlots.Series`, so prior and posterior overlay on one corner plot.

```julia
using CairoMakie, PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(damp), @varname(std),
    @varname(cluster_factor), @varname(init_incidence)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](farsbdm.png){width=1035px height=962px}

The innovation scale $\sigma$ (`std`) is sharply updated away from its prior, so the data are informative about how much $\log R_t$ moves. The autoregressive damping $\rho$ (`damp`), the cluster factor and the initial infections stay closer to their priors on this short window.

## Posterior trajectories

The reproduction number $R_t = \exp(Z_t)$ is a _generated quantity_ rather than a sampled parameter. `returned` re-runs the fitted model over the chain to recover the latent $Z_t$ and infection $I_t$ trajectories per draw. The reported counts $y_t$ are scored element-wise, so their posterior _predictive_ distribution comes from `predict` on the same model with the observations set to `missing`.

A couple of small helpers reduce the per-draw trajectories to credible bands and draw a median line with 50% and 95% ribbons.

Stack the per-draw $Z_t$ into an $R_t$ band, draw the posterior-predictive $y_t$ from the unconditioned model, and plot both against the observed series.

```julia
gens = vec(returned(posterior, chain))
Rt = credible_bands(reduce(hcat, (exp.(g.Z_t) for g in gens)))

pred = predict(as_turing_model(model, fill(missing, n), n), chain)
yt = predictive_bands(pred, n)

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
ci_ribbon!(ax1, 1:size(Rt, 1), Rt; color = :purple, label = "posterior median")
hlines!(ax1, [1.0]; color = :grey, linestyle = :dash)
axislegend(ax1; position = :rt)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Reported cases")
ci_ribbon!(ax2, 1:size(yt, 1), yt; color = :teal,
    label = "posterior predictive")
scatter!(ax2, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax2; position = :lt)
fig
```

![](zzuvwgm.png){width=760px height=620px}

The posterior-predictive band tracks the observed South Korean series closely. The $R_t$ path recovers the first-wave turn-over, with an early rise well above one, a fall through $R_t = 1$ as the wave peaks, and a decline below one as cases drop.

## Forecasting the next weeks

The same fitted model forecasts out of sample in one call. The latent [`AR`](/lib/public#ComposableTuringIDModels.AR) process is non-centred, so [`forecast`](@ref) carries each posterior draw forward and then draws the future reported cases. It holds the fitted parameters and the in-sample $\log R_t$ path fixed, and continues the process over the horizon with fresh prior innovations.

```julia
h = 14
fc = forecast(model, y_obs, chain, h)
round.(quantile(Float64.(vec(fc[@varname(y_t[n + h])])), [0.05, 0.5, 0.95]),
    digits = 1)
```

```ansi
3-element Vector{Float64}:
     6.0
   311.0
 79333.7
```

The returned chain carries the predicted $y_t$ over $t = n+1, \dots, n+h$.

```julia
# Multi-level CI band quantiles: 90%, 60%, 30% + median
FC_CI_QS = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]

# Draw three nested CI ribbons with the median line
function multi_ci_ribbon!(ax, ts, bands; color, label)
    # 90% CI (cols 1, 7)
    band!(ax, ts, bands[:, 1], bands[:, 7]; color = (color, 0.1))
    # 60% CI (cols 2, 6)
    band!(ax, ts, bands[:, 2], bands[:, 6]; color = (color, 0.25))
    # 30% CI (cols 3, 5)
    band!(ax, ts, bands[:, 3], bands[:, 5]; color = (color, 0.5))
    # median (col 4)
    lines!(ax, ts, bands[:, 4]; color = color, linewidth = 2, label = label)
end

# Multi-level credible bands for the forecast
fc_bands = credible_bands(reduce(vcat,
    (permutedims(vec(fc[@varname(y_t[i])])) for i in (n + 1):(n + h)));
    qs = FC_CI_QS)

# Sample 100 random forecast trajectories
n_draws = length(vec(fc[@varname(y_t[n + 1])]))
ntraj = min(100, n_draws)
sample_idx = rand(1:n_draws, ntraj)
trajectories = reduce(hcat,
    [[vec(fc[@varname(y_t[i])])[idx] for i in (n + 1):(n + h)] for idx in sample_idx])

fig_fc = Figure(; size = (760, 360))
axf = Axis(fig_fc[1, 1]; xlabel = "Day", ylabel = "Reported cases",
    yscale = log10)
scatter!(axf, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
# Faint individual forecast trajectories
for idx in 1:ntraj
    lines!(axf, (n + 1):(n + h), max.(trajectories[:, idx], 1);
        color = (:teal, 0.08), linewidth = 0.5)
end
# Multi-level CI bands (offset to keep log10 scale safe at zero)
multi_ci_ribbon!(axf, (n + 1):(n + h), max.(fc_bands, 1); color = :teal,
    label = "forecast")
vlines!(axf, [n + 0.5]; color = :grey, linestyle = :dash)
axislegend(axf; position = :lt)
fig_fc
```

![](lgpfoez.png){width=760px height=360px}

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
│  └─ rt: AR
│     └─ ϵ_t: HierarchicalNormal
└─ observation: PoissonError
```

[`swap`](@ref) walks the observation chain, replaces every component matching the predicate and rebuilds each wrapper around its replacement. See [Inspecting and updating an observation chain](/explanation/design#obs-traversal) for the general form, which also targets a single stream of a [`Split`](/lib/public#ComposableTuringIDModels.Split).

## References
1. A. Cori, N. M. Ferguson, C. Fraser and S. Cauchemez. _A new framework and software to estimate time-varying              reproduction numbers during epidemics_. [American Journal of Epidemiology **178**, 1505–1512](https://doi.org/10.1093/aje/kwt133) (2013).

2. S. Mishra, T. Berah, T. A. Mellan, H. J. Unwin, M. A. Vollmer, K. V. Parag, A. Gandy, S. Flaxman and S. Bhatt. _On the derivation of the renewal equation from an age-dependent              branching process: an epidemic modelling perspective_, arXiv preprint arXiv:2006.16487 (2020).

3. K. Charniga, S. W. Park, A. R. Akhmetzhanov, A. Cori, J. Dushoff, S. Funk and others. _Best practices for estimating and reporting epidemiological delay              distributions of infectious diseases_. [PLoS Computational Biology **20**, e1012520](https://doi.org/10.1371/journal.pcbi.1012520) (2024).
