# Real-time nowcasting: right-truncation vs the reporting triangle

In real time the most recent days of a surveillance series are **incomplete**. A case with reference day $t$ is only counted after a reporting delay, so on day $\text{now}$ we have seen a fraction of the cases that will eventually be attributed to recent days. Fitting a renewal model to this _right-truncated_ tail without correction produces the familiar artefact of real-time estimation, an apparent late down-turn in $R_t$ that is really the not-yet-reported counts [[3](/reference/references#abbott2020estimating)].

This package corrects right-truncation two ways, and this tutorial fits and compares both on the same simulated data. The [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) is the **marginal** correction. It keeps only each reference day's observed-so-far _total_ and scales the expected count by the reporting-delay CDF, the EpiNow2-style CDF-scaling nowcast. The [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) is the **joint** correction. It keeps the full reference-day × reporting-delay triangle and scores it cell by cell, the epinowcast-style nowcast. The two share one reporting-delay kernel, so the triangle's observed row-sums are exactly the observed-so-far totals the marginal correction conditions on. Both leave the renewal infection process and its latent $R_t$ untouched. Both keep the model's $Y_t$ as the eventual total, so the nowcast is $Y_t$ read back out.

## The two corrections

The infection pipeline produces $Y_t = \mu_t$, the expected _eventual_ total for reference day $t$. Write $p$ for the reporting-delay PMF (delay $d = 0, 1, \dots$) and $F[a+1] = \sum_{d=0}^{a} p[d+1]$ for its CDF. A reference day of age $a = \text{now} - t$ has reported a fraction $F[a+1]$ of its eventual total.

$$\begin{aligned}
R_t &= \exp(Z_t), & Z_t &= \rho\, Z_{t-1} + \epsilon_t, \\
I_t &= R_t \sum_{s \ge 1} g_s\, I_{t-s}, & Y_t &= I_t, \\[2pt]
\text{marginal:} \quad y_t &\sim \mathrm{NegBinomial}\!\big(Y_t\, F[(\text{now}-t)+1],\ \phi\big), \\
\text{joint:} \quad N_{t,d} &\sim \mathrm{NegBinomial}\!\big(Y_t\, p[d+1],\ \phi\big), \quad t + d \le \text{now}.
\end{aligned}$$

Summing the joint model's observed cells over $d$ recovers the marginal mean $Y_t\, F[(\text{now}-t)+1]$, so the two are consistent by construction. A naive fit drops the delay factor (equivalently $F \equiv 1$).

## The renewal model

Both corrections wrap the same composed renewal model as the [renewal tutorial](/tutorials/renewal-negbin#tutorial-renewal), an autoregressive $\log R_t$ process folded into a [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) infection process observed with a [`NegativeBinomialError`](/lib/public#ComposableTuringIDModels.NegativeBinomialError).

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: AR, Renewal
using ComposableTuringIDModels: define_y_t
using ADTypes: AutoMooncake
using CSV, DataFrames
Random.seed!(20240625)

adt = AutoMooncake(; config = nothing)

latent = AR(
    damp = [truncated(Normal(0.8, 0.05), 0, 1)],
    init = [Normal(0.0, 0.25)],
    ϵ_t = HierarchicalNormal(std = truncated(Normal(0, 0.1); lower = 0)))
renewal = Renewal(; generation_time = Gamma(1.4, 1 / 0.38),
    rt = latent, initialisation = Normal(log(1.0), 1.0))
error = NegativeBinomialError(cluster_factor = truncated(Normal(0, 0.1); lower = 0))
```

## Simulate a reporting triangle

We take the fully-reported Italy confirmed-case series as the _eventual_ totals, split each day's total across reporting delays with the delay PMF, then mask the cells not yet reported at $\text{now} = n$. The [`ReportingPMF`](/lib/public#ComposableTuringIDModels.ReportingPMF) discretises the reporting delay with the same [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl) path the rest of the package uses.

```julia
datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "italy_data.csv")
italy = CSV.read(datapath, DataFrame)
n = 45
eventual = italy.confirm[1:n]                 # eventual (complete) totals

reporting_delay = LogNormal(1.6, 0.5)         # mean ≈ 5.6 days
delay_pmf = ReportingPMF(reporting_delay; D = 10)
pmf = delay_pmf.pmf                            # delays 0 … Dmax
Dmax = length(pmf) - 1
```

SplitObservations each reference day's eventual total across delays with a multinomial draw, then keep only the cells reported by $\text{now} = n$ ($t + d \le n$). The observed-so-far total per reference day is the row-sum of the reported cells, the marginal the CDF-scaling correction sees.

```julia
full_triangle = reduce(vcat,
    (permutedims(rand(Multinomial(eventual[t], pmf))) for t in 1:n))
mask = [t + d <= n for t in 1:n, d in 0:Dmax]
reported_triangle = full_triangle .* mask
observed_so_far = vec(sum(reported_triangle, dims = 2))
(complete_tail = eventual[(end - 4):end],
    truncated_tail = observed_so_far[(end - 4):end])
```

```ansi
(complete_tail = [4782, 4668, 4585, 4805, 4316], truncated_tail = [2245, 1249, 432, 58, 0])
```

The recent days are visibly thinned, the most recent day showing only a fraction of its eventual count.

## Visualise the data

The reporting triangle is the native data object. Plotting it with [AlgebraOfGraphics](https://aog.makie.org), the not-yet-reported cells blanked, shows the staircase of missing counts in the recent corner.

```julia
using AlgebraOfGraphics, CairoMakie, DataFrames

tri_df = DataFrame(
    reference = repeat(1:n, outer = Dmax + 1),
    delay = repeat(0:Dmax, inner = n),
    count = vec(full_triangle),
    reported = vec(mask))
tri_df.shown = ifelse.(tri_df.reported, Float64.(tri_df.count), NaN)

draw(data(tri_df) *
     mapping(:reference, :delay, :shown => "Reported cases") * visual(Heatmap);
    axis = (xlabel = "Reference day", ylabel = "Reporting delay (days)"))
```

![](dpwyvmp.png){width=600px height=450px}

The same truncation reads as a shortfall in the tail when the observed-so-far row-sums are drawn against the eventual totals.

```julia
comp_df = DataFrame(
    reference = repeat(1:n, 2),
    count = vcat(eventual, observed_so_far),
    series = repeat(["eventual total", "observed so far"], inner = n))

draw(data(comp_df) * mapping(:reference, :count, color = :series) *
     visual(Lines); axis = (xlabel = "Reference day", ylabel = "Cases"))
```

![](wrefhmr.png){width=600px height=450px}

## Three fits

We fit the plain renewal model three ways with NUTS, drawing **two chains** with **1000 warmup** iterations each so the cross-chain $\hat R$ diagnostic is available, differentiating with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/) (see [Automatic differentiation backend](/benchmarks/ad-comparison#ad-backends)). The naive fit treats the truncated totals as complete, and motivates the problem. The [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) applies the marginal correction to the same observed-so-far totals. The [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) applies the joint correction to the reporting triangle, built through the shared [`define_y_t`](/lib/public#ComposableTuringIDModels.define_y_t) hook.

A fourth fit takes the plain model to the **complete** (untruncated) series, what the analyst would eventually see, as a reference.

The corrections differ from the plain model only in their observation model, so each is derived from it with `Accessors.@set` rather than rebuilt.

```julia
using Accessors

naive_model = IDModel(renewal, error)
rt_obs = RightTruncate(error, ReportingCDF(reporting_delay; D = 10))
rt_model = @set naive_model.observation_model = rt_obs
tri_obs = ReportTriangle(error, delay_pmf)
tri_model = @set naive_model.observation_model = tri_obs
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: AR
│     └─ ϵ_t: HierarchicalNormal
└─ observation: ReportTriangle
   ├─ error: NegativeBinomialError
   └─ delay: ReportingPMF
```

A fit is a model and the data it is scored against. The four are a table of pairs, so the sampler call is written once.

```julia
specs = (
    naive = (model = naive_model, data = observed_so_far),
    right_truncate = (model = rt_model, data = observed_so_far),
    report_triangle = (model = tri_model,
        data = define_y_t(tri_obs, reported_triangle, eventual)),
    complete = (model = naive_model, data = eventual))

fits = map(specs) do spec
    post = as_turing_model(spec.model, spec.data, n)
    chain = sample(post, NUTS(1000, 0.95; adtype = adt), MCMCThreads(), 250, 2;
        progress = false)
    (; post, chain)
end

naive_post, naive_chain = fits.naive
rt_post, rt_chain = fits.right_truncate
tri_post, tri_chain = fits.report_triangle
complete_post, complete_chain = fits.complete
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 86 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 86 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.003125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.003125
```

## Recent Rt

$R_t = \exp(Z_t)$ is a generated quantity, recovered per draw by re-running the fitted model over the chain with `returned`. Averaging it over the most recent window shows the bias and its removal. Right-truncation biases the naive recent $R_t$ _downward_, so the naive value sits below the two corrections, which lift it back up towards the complete-data reference. The exact numbers carry Monte Carlo noise on this short run, but the direction repeats.

```julia
using Statistics

function recent_Rt(post, chain; window = 7)
    gens = vec(returned(post, chain))
    Rt_mean = mean(exp.(g.Z_t) for g in gens)
    round(mean(Rt_mean[(end - window + 1):end]), digits = 2)
end

map(fit -> recent_Rt(fit.post, fit.chain), fits)
```

```ansi
(naive = 0.3, right_truncate = 0.9, report_triangle = 0.89, complete = 0.92)
```

## Posterior prediction, nowcast, and Rt

Three views of the fits share the reference-day axis with the recent window shaded. The **$R_t$** panel plots the $\exp(Z_t)$ bands of all four fits. The **nowcast** panel plots the reconstructed eventual totals $Y_t = I_t$ for the two corrections against the true eventual totals and the truncated observed-so-far. The **posterior prediction** panel plots the [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) model's posterior-predictive observed-so-far, recovered with `predict` on the same model with the observations set to `missing`, against the data it was fit to.

```julia
ts = 1:n
Rt_complete = gen_bands(complete_post, complete_chain, g -> exp.(g.Z_t))
Rt_naive = gen_bands(naive_post, naive_chain, g -> exp.(g.Z_t))
Rt_rt = gen_bands(rt_post, rt_chain, g -> exp.(g.Z_t))
Rt_tri = gen_bands(tri_post, tri_chain, g -> exp.(g.Z_t))

now_rt = gen_bands(rt_post, rt_chain, g -> g.I_t)
now_tri = gen_bands(tri_post, tri_chain, g -> g.I_t)

rt_pred = predict(as_turing_model(rt_model, fill(missing, n), n), rt_chain)
yt = predictive_bands(rt_pred, n)

fig = Figure(; size = (780, 820))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
vspan!(ax1, n - 6, n; color = (:grey, 0.15))
ci_ribbon!(ax1, ts, Rt_complete; color = :black, label = "complete (reference)")
ci_ribbon!(ax1, ts, Rt_naive; color = :crimson, label = "naive")
ci_ribbon!(ax1, ts, Rt_rt; color = :seagreen, label = "right-truncate")
ci_ribbon!(ax1, ts, Rt_tri; color = :steelblue, label = "report-triangle")
hlines!(ax1, [1.0]; color = :grey, linestyle = :dash)
axislegend(ax1; position = :lb, nbanks = 2)

ax2 = Axis(fig[2, 1]; ylabel = "Eventual cases (nowcast)")
vspan!(ax2, n - 6, n; color = (:grey, 0.15))
ci_ribbon!(ax2, ts, now_rt; color = :seagreen, label = "right-truncate")
ci_ribbon!(ax2, ts, now_tri; color = :steelblue, label = "report-triangle")
lines!(ax2, ts, Float64.(eventual); color = :black, linewidth = 2,
    label = "true eventual")
scatter!(ax2, ts, observed_so_far; color = :grey, markersize = 6,
    label = "observed so far")
axislegend(ax2; position = :lt)

ax3 = Axis(fig[3, 1]; xlabel = "Reference day", ylabel = "Observed-so-far")
vspan!(ax3, n - 6, n; color = (:grey, 0.15))
ci_ribbon!(ax3, ts, yt; color = :teal, label = "posterior predictive")
scatter!(ax3, ts, observed_so_far; color = :black, markersize = 6,
    label = "observed")
axislegend(ax3; position = :lt)
fig
```

![](acisszl.png){width=780px height=820px}

In the shaded recent window the naive $R_t$ (crimson) dips below the complete-data reference (black), while the two corrections lift the recent $R_t$ back up off that spurious decline. The nowcast panel shows the same story on the count scale, the corrections lifting the reconstructed eventual totals above the truncated observed-so-far towards the true eventual line. The posterior-predictive panel confirms the [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) fit reproduces the observed-so-far series it saw.

## Shared parameters

Neither correction touches the renewal process, so both recover the _same_ shared parameters. These are the autoregressive damping $\rho$ (`damp[1]`), the innovation scale $\sigma$ (`std`), the observation overdispersion (`cluster_factor`) and the initial infections (`init_incidence`).

```julia
using MCMCChains
summarystats(tri_chain)
```

```ansi
[90m╭─[39m[0m[1mFlexiSummary (9 statistics)[22m[90m ─────────────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [37m  iter    collapsed[39m                                                          [90m│[39m
[90m│[39m [37m  chain   collapsed[39m                                                          [90m│[39m
[90m│[39m [38;5;209m↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95][39m          [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (50)[22m[90m ── AbstractPPL.VarName[39m                                       [90m│[39m
[90m│[39m  [32mFloat64[39m  init[1], damp, ρ, std, ϵ_t[1], ϵ_t[2], ϵ_t[3], ϵ_t[4], …, ϵ_t[40]  [90m│[39m
[90m│[39m           ϵ_t[41], ϵ_t[42], ϵ_t[43], ϵ_t[44], init_incidence, cluster_factor [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std     …  rhat    q5       q50      q95             [90m│[39m
[90m│[39m  init[1]       0.0853   0.2695     1.0236  -0.3171  0.0553   0.5773          [90m│[39m
[90m│[39m  damp          0.7885   0.0460     1.1676  0.7032   0.7895   0.8608          [90m│[39m
[90m│[39m  ρ             0.7885   0.0460     1.1676  0.7032   0.7895   0.8608          [90m│[39m
[90m│[39m  std           0.3002   0.0244     1.2166  0.2662   0.2979   0.3422          [90m│[39m
[90m│[39m  ϵ_t[1]        2.8737   0.6072  …  1.0463  1.9098   2.8842   3.8702          [90m│[39m
[90m│[39m  ϵ_t[2]        0.0652   0.5242     1.0358  -0.8234  0.0797   0.8690          [90m│[39m
[90m│[39m  ϵ_t[3]        1.2238   0.5465     1.0598  0.3631   1.2302   2.1242          [90m│[39m
[90m│[39m  ϵ_t[4]        -0.2883  0.4627     1.0603  -1.0150  -0.2932  0.4172          [90m│[39m
[90m│[39m  ϵ_t[5]        -0.3429  0.4472     1.0069  -1.0533  -0.3417  0.4447          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[38]       -0.9231  0.1030     1.0631  -1.0992  -0.9182  -0.7560         [90m│[39m
[90m│[39m  ϵ_t[39]       -0.0123  0.1012     1.0874  -0.1731  -0.0174  0.1617          [90m│[39m
[90m│[39m  ϵ_t[40]       0.5948   0.1039     1.0083  0.4256   0.5996   0.7631          [90m│[39m
[90m│[39m  ϵ_t[41]       -0.1236  0.1254  …  1.0553  -0.3270  -0.1201  0.0743          [90m│[39m
[90m│[39m  ϵ_t[42]       -0.1308  0.1866     1.0398  -0.4367  -0.1238  0.1778          [90m│[39m
[90m│[39m  ϵ_t[43]       0.0789   0.4802     1.0456  -0.6904  0.0887   0.8765          [90m│[39m
[90m│[39m  ϵ_t[44]       -0.1900  0.9754     1.0304  -1.8621  -0.2073  1.4743          [90m│[39m
[90m│[39m  init_incide…  3.0349   0.1883     1.0584  2.7406   3.0257   3.3454          [90m│[39m
[90m│[39m  cluster_fac…  0.0101   0.0061  …  0.9994  0.0016   0.0098   0.0200          [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

## Prior versus posterior

Sampling the reporting-triangle model with [`Prior`](https://turinglang.org/) and overlaying it on the posterior with [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/) confirms the joint correction still identifies the shared parameters from the thinned triangle.

```julia
using PairPlots

prior_chain = sample(tri_post, Prior(), 1000; progress = false)
pp_keys = [@varname(damp), @varname(std),
    @varname(cluster_factor), @varname(init_incidence)]
pairplot(
    PairPlots.Series(tri_chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](ylipqep.png){width=861px height=788px}

## References
1. S. Abbott, J. Hellewell, R. N. Thompson, K. Sherratt, H. P. Gibbs, N. I. Bosse, J. D. Munday, S. Meakin, E. L. Doughty, J. Y. Chun and others. _Estimating the time-varying reproduction number of SARS-CoV-2              using national and subnational case counts_. [Wellcome Open Research **5**, 112](https://doi.org/10.12688/wellcomeopenres.16006.2) (2020).
