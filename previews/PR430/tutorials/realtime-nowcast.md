# Real-time nowcasting: right-truncation vs the reporting triangle

In real time the most recent days of a surveillance series are **incomplete**. A case with reference day $t$ is only counted after a reporting delay, so on day $\text{now}$ we have seen a fraction of the cases that will eventually be attributed to recent days. Fitting a renewal model to this _right-truncated_ tail without correction produces the familiar artefact of real-time estimation, an apparent late down-turn in $R_t$ that is really the not-yet-reported counts [[3](/reference/references#abbott2020estimating)].

This package corrects right-truncation two ways, and this tutorial fits and compares both on the same simulated data. The [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) is the **marginal** correction. It keeps only each reference day's observed-so-far _total_ and scales the expected count by the reporting-delay CDF, the EpiNow2-style CDF-scaling nowcast. The [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) is the **joint** correction. It keeps the full reference-day × reporting-delay triangle and scores it cell by cell, the epinowcast-style nowcast. The two share one reporting-delay kernel, so the triangle's observed row-sums are exactly the observed-so-far totals the marginal correction conditions on. Both leave the renewal infection process and its latent $R_t$ untouched. Both keep the model's $Y_t$ as the expected eventual total. The nowcast is a count, so it is what has been reported plus a draw of what has not.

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
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: AR
using ComposableTuringIDModels: define_y_t
using ADTypes: AutoMooncake
using CSV, DataFrames
Random.seed!(20240625)

adt = AutoMooncake(; config = nothing)

scale_prior = truncated(Normal(0, 0.125); lower = 0)
latent = LatentSeries(
    AR(1); φ = [truncated(Normal(0.8, 0.05), 0, 1)],
    init = [Normal(0.0, 0.25)],
    ϵ_t = HierarchicalNormal(std = scale_prior))
renewal = Renewal(; generation_time = Gamma(1.4, 1 / 0.38),
    rt = latent, initialisation = Normal(log(1.0), 1.0))
error = NegativeBinomialError(cluster_factor = scale_prior)
```

## Simulate a reporting triangle

We take the fully-reported Italy confirmed-case series as the _eventual_ totals, split each day's total across reporting delays with the delay PMF, then mask the cells not yet reported at $\text{now} = n$. The [`ReportingPMF`](/lib/public#ComposableTuringIDModels.ReportingPMF) discretises the reporting delay with the same [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl) path the rest of the package uses.

```julia
datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "italy_data.csv")
italy = CSV.read(datapath, DataFrame)
n = 45
eventual = italy.confirm[1:n]                 # eventual (complete) totals

# A log-normal delay with every report in by day 10.
reporting_delay = truncated(LogNormal(1.6, 0.5); upper = 10)
delay_pmf = ReportingPMF(reporting_delay)
pmf = delay_pmf.pmf.kernel                     # delays 0 … Dmax
Dmax = length(pmf) - 1
```

Split each reference day's eventual total across delays with a multinomial draw, then keep only the cells reported by $\text{now} = n$ ($t + d \le n$). The observed-so-far total per reference day is the row-sum of the reported cells, the marginal the CDF-scaling correction sees.

```julia
full_triangle = reduce(vcat,
    (permutedims(rand(Multinomial(eventual[t], pmf))) for t in 1:n))
mask = [t + d <= n for t in 1:n, d in 0:Dmax]
reported_triangle = full_triangle .* mask
observed_so_far = vec(sum(reported_triangle, dims = 2))
```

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

![](lztxioo.png){width=600px height=450px}

The same truncation reads as a shortfall in the tail when the observed-so-far row-sums are drawn against the eventual totals.

```julia
comp_df = DataFrame(
    reference = repeat(1:n, 2),
    count = vcat(eventual, observed_so_far),
    series = repeat(["eventual total", "observed so far"], inner = n))

draw(data(comp_df) * mapping(:reference, :count, color = :series) *
     visual(Lines); axis = (xlabel = "Reference day", ylabel = "Cases"))
```

![](unhbvcp.png){width=600px height=450px}

## Three fits

We fit the plain renewal model three ways with NUTS, drawing **two chains** with **1000 warmup** iterations each so the cross-chain $\hat R$ diagnostic is available, differentiating with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/) (see [Automatic differentiation backend](/benchmarks/ad-comparison#ad-backends)). The naive fit treats the truncated totals as complete, and motivates the problem. The [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) applies the marginal correction to the same observed-so-far totals. The [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) applies the joint correction to the reporting triangle, built through the shared [`define_y_t`](/lib/public#ComposableTuringIDModels.define_y_t) hook.

A fourth fit takes the plain model to the **complete** (untruncated) series, what the analyst would eventually see, as a reference.

The corrections differ from the plain model only in their observation model, so each is derived from it with `Accessors.@set` rather than rebuilt.

```julia
using Accessors

naive_model = IDModel(renewal, error)
rt_obs = RightTruncate(error, ReportingCDF(reporting_delay))
rt_model = @set naive_model.observation_model = rt_obs
tri_obs = ReportTriangle(error, delay_pmf)
tri_model = @set naive_model.observation_model = tri_obs
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: LatentSeries(AR)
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

posteriors = map(spec -> as_turing_model(spec.model, spec.data, n), specs)
chains = map(posteriors) do posterior
    sample(posterior, NUTS(1000, 0.95; adtype = adt), MCMCThreads(), 250, 2;
        progress = false)
end
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 40 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 14 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 54 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00078125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.003125
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 3 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 3 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

## Nowcast the counts

The reports to date are known, so a nowcast keeps them and draws the rest for each posterior draw. It can then never fall below what has been reported, and it covers the noise in the counts as well as the uncertainty in $Y_t$.

For the triangle, the cells not yet reported are given as `missing` and every cell is marked as observed. `predict` draws the missing cells and leaves the others as they are, and the sum over delays is the total for each reference day.

```julia
nowcast_data = ReportingTriangle(
    ifelse.(mask, reported_triangle, missing), trues(n, Dmax + 1), Dmax)
nowcast_posterior = as_turing_model(tri_model, nowcast_data, n)
completed = vec(returned(
    nowcast_posterior, predict(nowcast_posterior, chains.report_triangle)))
triangle_nowcast = stack(completed) do draw
    vec(sum(draw.generated_y_t.counts; dims = 2))
end
```

The marginal correction has only a total for each day, so it draws the share not yet reported, $1 - F$, and adds it to the reports to date. That share is zero for a day older than the longest delay. This treats what is still to come as independent of the reports to date, as the triangle does for its cells, although with negative binomial counts the reports to date also say something about the rest.

```julia
unreported = zeros(n)
unreported[1:(Dmax + 1)] = max.(1 .- cumsum(pmf), 0)
rest_model = @set naive_model.observation_model =
    RightTruncate(error, unreported)
rest = as_turing_model(rest_model, missing, n)
drawn_rest = vec(returned(rest, predict(rest, chains.right_truncate)))
truncate_nowcast = observed_so_far .+ stack(d -> d.generated_y_t, drawn_rest)
```

## Posterior prediction, nowcast, and Rt

Three views of the fits share the reference-day axis with the recent window shaded. The **$R_t$** panel plots all four fits. The **nowcast** panel plots the nowcast counts under the two corrections against the true eventual totals and the observed-so-far totals. The **posterior prediction** panel plots the [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) model's predicted observed-so-far totals against the data it was fitted to. `returned` gives `Rt` for each posterior draw, and `predict` on the model with `missing` observations draws the new totals.

One helper draws the posterior median with 50% and 95% bands from a `time × draws` matrix.

```julia
using Statistics

function ci_ribbon!(ax, ts, paths; color, label)
    qs = [0.025, 0.25, 0.5, 0.75, 0.975]
    b = mapslices(row -> quantile(row, qs), paths; dims = 2)
    band!(ax, ts, b[:, 1], b[:, 5]; color = (color, 0.15))
    band!(ax, ts, b[:, 2], b[:, 4]; color = (color, 0.3))
    lines!(ax, ts, b[:, 3]; color = color, linewidth = 2, label = label)
end
```

```julia
ts = 1:n
draws = map((posterior, chain) -> vec(returned(posterior, chain)),
    posteriors, chains)

blank = as_turing_model(rt_model, missing, n)
predicted = vec(returned(blank, predict(blank, chains.right_truncate)))

fig = Figure(; size = (780, 820))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
vspan!(ax1, n - 6, n; color = (:grey, 0.15))
ci_ribbon!(ax1, ts, stack(d -> d.Rt, draws.complete); color = :black,
    label = "complete (reference)")
ci_ribbon!(ax1, ts, stack(d -> d.Rt, draws.naive); color = :crimson,
    label = "naive")
ci_ribbon!(ax1, ts, stack(d -> d.Rt, draws.right_truncate); color = :seagreen,
    label = "right-truncate")
ci_ribbon!(ax1, ts, stack(d -> d.Rt, draws.report_triangle); color = :steelblue,
    label = "report-triangle")
hlines!(ax1, [1.0]; color = :grey, linestyle = :dash)
axislegend(ax1; position = :rt, nbanks = 2)

ax2 = Axis(fig[2, 1]; ylabel = "Eventual cases (nowcast)")
vspan!(ax2, n - 6, n; color = (:grey, 0.15))
ci_ribbon!(ax2, ts, truncate_nowcast; color = :seagreen,
    label = "right-truncate")
ci_ribbon!(ax2, ts, triangle_nowcast; color = :steelblue,
    label = "report-triangle")
lines!(ax2, ts, Float64.(eventual); color = :black, linewidth = 2,
    label = "true eventual")
scatter!(ax2, ts, observed_so_far; color = :grey, markersize = 6,
    label = "observed so far")
axislegend(ax2; position = :lt)

ax3 = Axis(fig[3, 1]; xlabel = "Reference day", ylabel = "Observed-so-far")
vspan!(ax3, n - 6, n; color = (:grey, 0.15))
ci_ribbon!(ax3, ts, stack(d -> d.generated_y_t, predicted); color = :teal,
    label = "posterior predictive")
scatter!(ax3, ts, observed_so_far; color = :black, markersize = 6,
    label = "observed")
axislegend(ax3; position = :lt)
fig
```

![](saxlmzz.png){width=780px height=820px}

In the shaded recent window the naive $R_t$ (crimson) dips below the complete-data reference (black), while the two corrections lift the recent $R_t$ back up off that spurious decline. The nowcast panel shows the same story on the count scale, the corrections adding the cases not yet reported to the observed-so-far totals and so reaching the true eventual line. Older days are fully reported, so their nowcast is the count itself with no spread. The posterior-predictive panel confirms the [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate) fit reproduces the observed-so-far series it saw.

## Shared parameters

Neither correction touches the renewal process, so both recover the _same_ shared parameters. These are the autoregressive damping (`φ[1]`), the innovation scale $\sigma$ (`std`), the observation overdispersion (`cluster_factor`) and the initial infections (`init_incidence`).

Sampling the reporting-triangle model with [`Prior`](https://turinglang.org/) and overlaying it on the posterior with [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/) confirms the joint correction still identifies the shared parameters from the thinned triangle.

```julia
using PairPlots

prior_chain = sample(
    posteriors.report_triangle, Prior(), 1000; progress = false)
pp_keys = [@varname(φ), @varname(std),
    @varname(cluster_factor), @varname(init_incidence)]
pairplot(
    PairPlots.Series(chains.report_triangle[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](qyzoumz.png){width=861px height=789px}

## When reports depend on the day they arrive

Reports are often fewer at weekends, whichever day the cases began. [`ReportEffects`](/lib/public#ComposableTuringIDModels.ReportEffects) adds an effect of the report day to a delay, and both corrections take it in place of the delay.

```julia
weekend_delay = ReportEffects(delay_pmf;
    report_day = broadcast_dayofweek(HierarchicalNormal(); link = identity))
weekend_obs = ReportTriangle(error, weekend_delay)
weekend_model = @set naive_model.observation_model = weekend_obs
weekend_posterior = as_turing_model(
    weekend_model, define_y_t(weekend_obs, reported_triangle, eventual), n)
```

This model is fitted in the same way as the others, and estimates the effects with the rest of its parameters.

## References
1. S. Abbott, J. Hellewell, R. N. Thompson, K. Sherratt, H. P. Gibbs, N. I. Bosse, J. D. Munday, S. Meakin, E. L. Doughty, J. Y. Chun and others. _Estimating the time-varying reproduction number of SARS-CoV-2              using national and subnational case counts_. [Wellcome Open Research **5**, 112](https://doi.org/10.12688/wellcomeopenres.16006.2) (2020).
