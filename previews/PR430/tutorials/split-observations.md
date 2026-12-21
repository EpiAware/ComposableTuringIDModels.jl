# Multiple observation streams: cases, deaths, and strata

Real-time surveillance rarely watches an epidemic through a single lens. The same infections surface as reported cases, hospital admissions, deaths, and often each of these split by age, region, or variant. These streams share one underlying infection process but differ in their reporting delay, ascertainment, and noise [[4](/reference/references#sherratt2021surveillance)]. Fitting them jointly, one infection trajectory and several observation streams, propagates uncertainty correctly and lets a sparse stream (deaths) borrow strength from a dense one (cases).

This tutorial uses one construct, [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations), for every multi-stream shape. The `SplitObservations` observes the expected series arriving at the point where it sits in the pipeline through several named streams, so _where you place it_ chooses the composition.
- **Parallel**, placed high on infections. Every stream observes the _same_ $I_t$, cases and deaths each a delayed, ascertained fraction of $I_t$.

- **Cascade**, placed low after a shared layer. A later stream is observed _downstream_ of an earlier one, deaths as a delayed fraction of the _expected reported cases_.

- **Strata**, one stream per data-defined group such as an age band.

## How `SplitObservations` threads streams

Every observation model in the package returns the uniform pair `(; y_t, expected)`, the sampled observations `y_t` and the pre-error `expected` series the error was scored against. Exposing `expected` is what lets `SplitObservations` do all three shapes with one mechanism. The `SplitObservations` feeds each stream the `expected` series reaching it, and because `SplitObservations` is itself an observation model a shared modifier can run _before_ it. Here, `SplitObservations((cases = …, deaths = …))` on its own splits infections (parallel). Here, `LatentDelay(SplitObservations((cases = …, deaths = …)), pmf)` applies a common delay first and then splits, so a stream nested inside another stream's pipeline sits downstream of it (cascade).

>
> A downstream stream reads its upstream stream's **expected** (pre-error) series, never its realised, sampled counts. So a cascade threads the _mean_ reported cases into deaths, not a noisy draw. The case where an observation depends on another stream's _realised_ observation is not covered here and is out of scope for now.
>

`SplitObservations` also prefixes each stream's sampled variables with the stream name automatically, so the streams stay distinct without any manual prefix layer.

## Parallel: cases and deaths from shared infections

We drive the streams with a renewal infection process, exactly as in the [renewal tutorial](/tutorials/renewal-negbin#tutorial-renewal), and observe it through two pipelines. Cases are a short-delay, high-ascertainment negative-binomial stream. Deaths are a long-delay stream whose ascertainment, the infection-fatality ratio, is itself _estimated_. Each stream is a full observation model, so its ascertainment can be a fixed fraction or, as here, a latent [`Intercept`](/lib/public#ComposableTuringIDModels.Intercept) model with a prior.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: AR, HalfNormal, Renewal
using ComposableTuringIDModels: Intercept
using ADTypes: AutoMooncake
using Accessors
Random.seed!(1234)

latent = AR(
    damp = [truncated(Normal(0.8, 0.05), 0, 1),
        truncated(Normal(0.1, 0.05), 0, 1)],
    init = [Normal(0.0, 0.2), Normal(0.0, 0.2)],
    ϵ_t = HierarchicalNormal(std = HalfNormal(0.1)))
renewal = Renewal(; generation_time = Gamma(6.5, 0.62),
    rt = latent, initialisation = Normal(log(100.0), 0.1))

cases = LatentDelay(
    Ascertainment(NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
        FixedIntercept(log(0.6))),                     # ~60% case ascertainment
    LogNormal(1.6, 0.5))                                # short infection→report delay
deaths = @set cases.model.latent_model = Intercept(Normal(log(0.015), 0.25))  # ~1.5% IFR
deaths = @set deaths.delay = LogNormal(2.8, 0.4)    # long infection→death delay

parallel = SplitObservations((cases = cases, deaths = deaths))
```

```ansi
SplitObservations
├─ cases: LatentDelay
│  └─ model: Ascertainment
│     ├─ model: NegativeBinomialError
│     └─ latent: PrefixLatentModel
│        └─ model: FixedIntercept
└─ deaths: LatentDelay
   └─ model: Ascertainment
      ├─ model: NegativeBinomialError
      └─ latent: PrefixLatentModel
         └─ model: Intercept
```

A multi-stream model is assembled exactly like a single-stream one.

```julia
model = IDModel(renewal, parallel)
```

```ansi
IDModel
├─ infection: Renewal
│  └─ rt: AR
│     └─ ϵ_t: HierarchicalNormal
└─ observation: SplitObservations
   ├─ cases: LatentDelay
   │  └─ model: Ascertainment
   │     ├─ model: NegativeBinomialError
   │     └─ latent: PrefixLatentModel
   │        └─ model: FixedIntercept
   └─ deaths: LatentDelay
      └─ model: Ascertainment
         ├─ model: NegativeBinomialError
         └─ latent: PrefixLatentModel
            └─ model: Intercept
```

Passing `missing` data simulates a synthetic outbreak. The per-stream data contract is a `NamedTuple` keyed by stream name, and the returned `generated_y_t` is a `NamedTuple` of the two simulated series.

```julia
n = 70
sim = as_turing_model(model, (cases = missing, deaths = missing), n)()
y = sim.generated_y_t
(total_cases = sum(y.cases), total_deaths = sum(y.deaths),
    n_cases = length(y.cases), n_deaths = length(y.deaths))
```

```ansi
(total_cases = 16020, total_deaths = 310, n_cases = 96, n_deaths = 70)
```

The two series come back at different lengths. One infection series serves both streams, so it is long enough for the deeper infection→death delay, and the shorter infection→report delay leaves the cases stream with expected values for earlier days too. Both are scored. Pass each stream the observations it has, and [`data_requirements`](/lib/public#ComposableTuringIDModels.data_requirements) reports the two lengths before the model is built.

Fitting conditions on both streams at once. We draw two chains in parallel with `MCMCThreads()`, matching the other tutorials, and differentiate with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/), the recommended backend for this package (see [Automatic differentiation backend](/benchmarks/ad-comparison#ad-backends)).

```julia
ydata = (cases = y.cases, deaths = y.deaths)
posterior = as_turing_model(model, ydata, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.003125
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 4 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 3 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 7 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

The two streams keep their own overdispersion parameters, prefixed by `SplitObservations` as `cases.cluster_factor` and `deaths.cluster_factor`, while sharing the one infection trajectory. The deaths stream's estimated IFR intercept (`deaths.Ascertainment.intercept`) is recovered alongside them. The dense case stream pins the shared $R_t$ process. The sparse death stream is observed jointly rather than fit in isolation.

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
[90m│[39m [0m[1mParameters (118)[22m[90m ── AbstractPPL.VarName[39m                                      [90m│[39m
[90m│[39m  [32mFloat64[39m  init[1], init[2], damp[1], damp[2], std, ϵ_t[1], ϵ_t[2], ϵ_t[3], … [90m│[39m
[90m│[39m           ϵ_t[107], ϵ_t[108], ϵ_t[109], init_incidence, cases.cluster_factor [90m│[39m
[90m│[39m           deaths.Ascertainment.intercept, deaths.cluster_factor              [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std     …  rhat    q5       q50      q95             [90m│[39m
[90m│[39m  init[1]       -0.0159  0.1977     1.0164  -0.3586  -0.0025  0.2982          [90m│[39m
[90m│[39m  init[2]       0.2931   0.1475     1.0014  0.0458   0.2927   0.5275          [90m│[39m
[90m│[39m  damp[1]       0.7868   0.0425     1.0055  0.7151   0.7852   0.8601          [90m│[39m
[90m│[39m  damp[2]       0.0868   0.0408     1.0038  0.0192   0.0873   0.1588          [90m│[39m
[90m│[39m  std           0.0688   0.0255  …  1.0011  0.0354   0.0648   0.1196          [90m│[39m
[90m│[39m  ϵ_t[1]        0.4380   0.9681     1.0058  -1.2298  0.4921   2.0203          [90m│[39m
[90m│[39m  ϵ_t[2]        0.3901   0.9788     0.9991  -1.1432  0.4089   2.0428          [90m│[39m
[90m│[39m  ϵ_t[3]        0.4829   1.0414     1.0030  -1.2328  0.5223   2.1711          [90m│[39m
[90m│[39m  ϵ_t[4]        0.3525   0.9829     1.0007  -1.2013  0.3711   1.9354          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[105]      -0.0656  1.0423  …  1.0123  -1.6825  -0.0712  1.5301          [90m│[39m
[90m│[39m  ϵ_t[106]      -0.0559  0.9570     0.9976  -1.6042  -0.0490  1.5249          [90m│[39m
[90m│[39m  ϵ_t[107]      -0.0127  0.9203     0.9970  -1.5220  -0.0004  1.4720          [90m│[39m
[90m│[39m  ϵ_t[108]      0.0563   1.0486     0.9986  -1.5685  0.0542   1.6666          [90m│[39m
[90m│[39m  ϵ_t[109]      0.0429   1.0067     0.9989  -1.5733  0.0354   1.6346          [90m│[39m
[90m│[39m  init_incide…  4.6505   0.0922  …  1.0004  4.4926   4.6523   4.7995          [90m│[39m
[90m│[39m  cases.clust…  0.1876   0.0157     1.0134  0.1647   0.1860   0.2146          [90m│[39m
[90m│[39m  deaths.Asce…  -4.0865  0.0625     1.0068  -4.1857  -4.0855  -3.9849         [90m│[39m
[90m│[39m  deaths.clus…  0.1141   0.0796     1.0154  0.0092   0.1051   0.2565          [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

Summary statistics confirm the parameters converged, but they do not show whether the fit actually tracks the two simulated series. Posterior-predictive draws from the same fitted chain, plotted against the simulated counts, close that loop. The helpers below turn a `time × draws` matrix into 50% and 95% credible bands and draw a median line with ribbons. The `predictive_bands` function walks a named stream's per-index sampled `y_t`, filling any index a stream's delay leaves unscored with `missing`.

`SplitObservations` prefixes each stream's `y_t`, so `predictive_bands` reads `cases.y_t[i]` and `deaths.y_t[i]` off the `predict` chain, the prefixed equivalent of the bare `y_t[i]` the [renewal tutorial](/tutorials/renewal-negbin#tutorial-renewal) reads from a single-stream model.

```julia
missmodel = as_turing_model(model, (cases = missing, deaths = missing), n)
pred = predict(missmodel, chain)

# Each stream is scored over its own expected series, so read its bands at its
# own length. Both end on the same day, so a shared day axis ending at `n`
# right-aligns them the way the model does.
cases_days = (n - length(y.cases) + 1):n
deaths_days = (n - length(y.deaths) + 1):n
cases_bands = predictive_bands(
    pred, length(y.cases), i -> @varname(cases.y_t[i]))
deaths_bands = predictive_bands(
    pred, length(y.deaths), i -> @varname(deaths.y_t[i]))

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Cases")
ci_ribbon!(ax1, cases_days, cases_bands; color = :teal,
    label = "posterior predictive")
scatter!(ax1, cases_days, y.cases; color = :black, markersize = 6,
    label = "simulated")
axislegend(ax1; position = :lt)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Deaths")
ci_ribbon!(ax2, deaths_days, deaths_bands; color = :firebrick,
    label = "posterior predictive")
scatter!(ax2, deaths_days, y.deaths; color = :black, markersize = 6,
    label = "simulated")
axislegend(ax2; position = :lt)
fig
```

![](ceihgcp.png){width=760px height=620px}

The band covers the simulated series on almost every day for both streams, and both medians track the outbreak's rise and fall rather than sitting flat at the mean. The sparser death series (82 simulated deaths against 6576 cases over the same 70 days) still recovers. Its band is visibly wider, but it moves with the same underlying trajectory rather than needing its own signal to do so.

## Cascade: deaths downstream of reported cases

In the parallel model, cases and deaths both branch off infections, so a reporting artefact in the case series (a weekend dip, an ascertainment change) does _not_ touch deaths. Sometimes we want the opposite, deaths modelled as a delayed fraction of the _reported cases_, so whatever is reflected in cases propagates into deaths. That is a cascade $I_t \to \text{cases} \to \text{deaths}$, and it is the same [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) placed _lower_ in the stack. Share the infection→case-report delay, then split.

```julia
cascade = LatentDelay(                                   # infection→case delay
    SplitObservations((
        cases = NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
        deaths = LatentDelay(                            # case→death delay
            Ascertainment(NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
                FixedIntercept(log(0.02))),
            LogNormal(2.2, 0.3)))),
    LogNormal(1.6, 0.5))
```

```ansi
LatentDelay
└─ model: SplitObservations
   ├─ cases: NegativeBinomialError
   └─ deaths: LatentDelay
      └─ model: Ascertainment
         ├─ model: NegativeBinomialError
         └─ latent: PrefixLatentModel
            └─ model: FixedIntercept
```

The deaths stream's expected input is the delayed-and-ascertained _expected cases_ rather than the raw infections, so it is both scaled by the fatality fraction and shortened by the case delay.

```julia
cascade_model = IDModel(renewal, cascade)
cas = as_turing_model(cascade_model, (cases = missing, deaths = missing), n)()
(cases_expected = length(cas.expected_y_t.cases),
    deaths_expected = length(cas.expected_y_t.deaths),
    deaths_per_case = round(
        sum(cas.expected_y_t.deaths) / sum(cas.expected_y_t.cases), digits = 3))
```

```ansi
(cases_expected = 87, deaths_expected = 70, deaths_per_case = 0.01)
```

## Strata: one stream per age band

A stratified stream, one observation series per age band, region, or variant, is again the same construct, here composed with the renewal infection process and observed by one named stream per band. Each band is a full observation model, so its delay and ascertainment can differ, and its parameters are namespaced by the band name.

```julia
strata_obs = SplitObservations((
    young = LatentDelay(
        Ascertainment(NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
            FixedIntercept(log(0.7))), LogNormal(1.5, 0.4)),
    old = LatentDelay(
        Ascertainment(NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
            FixedIntercept(log(0.4))), LogNormal(1.8, 0.4))))
strata_model = IDModel(renewal, strata_obs)
strata_sim = as_turing_model(
    strata_model, (young = missing, old = missing), n)().generated_y_t
map(s -> sum(skipmissing(s)), strata_sim)                # totals per band
```

```ansi
(young = 10818, old = 5881)
```

The streams above each observe the _same_ infections. When the streams instead draw on a **weighted mix** of infections, one band, another band, and a summed total, the same `SplitObservations` carries an `observation-strata × infection-strata` weight matrix, and a single **template** model is replicated once per data stream. Here, `SplitObservations(template, W)` projects the infection series reaching it through `W`, so it composes inside an `IDModel` like any other observation model. The infections come from the modelled process, not a hand-built series. One weight matrix covers the one-to-one (an identity map), many-to-one (an aggregation row summing infection strata into one stream), and many-to-many (a general matrix) infection → observation cases.

Here the renewal process supplies one infection stratum, and `W` maps it onto a `young` band, an `old` band, and their `total`.

```julia
W = reshape([0.7, 0.3, 1.0], 3, 1)                  # young, old, and their total
weighted = SplitObservations(LatentDelay(PoissonError(), LogNormal(1.6, 0.5)), W)
weighted_model = IDModel(renewal, weighted)
age = as_turing_model(
    weighted_model, (young = missing, old = missing, total = missing), n)()
map(s -> sum(skipmissing(s)), age.generated_y_t)         # simulated total per band
```

```ansi
(young = 684, old = 297, total = 922)
```

The aggregate `total` stream sees the summed expected infections of both bands, so its expected series is exactly `young .+ old`.

Simulating checks that the forward map runs. It does not check that a many-to-one `W` is actually **recoverable** from data. Fitting `weighted_model` to its own simulated streams answers that. The fit conditions on `young`, `old`, and the aggregate `total` together, exactly as [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) conditions on any other named streams.

```julia
weighted_data = (young = age.generated_y_t.young, old = age.generated_y_t.old,
    total = age.generated_y_t.total)
weighted_posterior = as_turing_model(weighted_model, weighted_data, n)
weighted_chain = sample(
    weighted_posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0013671875000000001
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 5 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 2 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 7 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

`young`, `old`, and `total` are not three independent counts. The `total` function is exactly `young + old`, so all three read the same one-stratum $R_t$ path through fixed, unequal weights rather than each pinning it independently. That collinearity makes the $\epsilon_t$ innovations mix more slowly than the two-stream parallel fit above.

```julia
summarystats(weighted_chain)
```

```ansi
[90m╭─[39m[0m[1mFlexiSummary (9 statistics)[22m[90m ─────────────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [37m  iter    collapsed[39m                                                          [90m│[39m
[90m│[39m [37m  chain   collapsed[39m                                                          [90m│[39m
[90m│[39m [38;5;209m↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95][39m          [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (89)[22m[90m ── AbstractPPL.VarName[39m                                       [90m│[39m
[90m│[39m  [32mFloat64[39m  init[1], init[2], damp[1], damp[2], std, ϵ_t[1], ϵ_t[2], ϵ_t[3], … [90m│[39m
[90m│[39m           ϵ_t[78], ϵ_t[79], ϵ_t[80], ϵ_t[81], ϵ_t[82], ϵ_t[83]               [90m│[39m
[90m│[39m           init_incidence                                                     [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std     …  rhat    q5       q50      q95             [90m│[39m
[90m│[39m  init[1]       -0.0014  0.1917     1.0362  -0.3013  0.0085   0.3151          [90m│[39m
[90m│[39m  init[2]       -0.1375  0.1609     0.9980  -0.3997  -0.1483  0.1361          [90m│[39m
[90m│[39m  damp[1]       0.8134   0.0440     0.9999  0.7409   0.8164   0.8787          [90m│[39m
[90m│[39m  damp[2]       0.1151   0.0426     0.9990  0.0472   0.1132   0.1832          [90m│[39m
[90m│[39m  std           0.1602   0.0514  …  0.9990  0.0851   0.1550   0.2541          [90m│[39m
[90m│[39m  ϵ_t[1]        -0.4206  0.9105     1.0005  -1.9679  -0.4095  0.9677          [90m│[39m
[90m│[39m  ϵ_t[2]        -0.3689  0.9355     1.0059  -2.0178  -0.3700  1.2426          [90m│[39m
[90m│[39m  ϵ_t[3]        -0.3212  0.8727     1.0072  -1.7515  -0.3153  1.1602          [90m│[39m
[90m│[39m  ϵ_t[4]        -0.1393  0.8843     1.0005  -1.5594  -0.1597  1.3617          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[76]       -0.0500  1.1192     0.9985  -2.0375  0.0014   1.7326          [90m│[39m
[90m│[39m  ϵ_t[77]       -0.0036  1.1059     1.0000  -1.7164  -0.0437  1.8553          [90m│[39m
[90m│[39m  ϵ_t[78]       0.0491   0.9043     1.0070  -1.4919  0.0416   1.5431          [90m│[39m
[90m│[39m  ϵ_t[79]       -0.0031  0.9885     1.0091  -1.7128  0.0269   1.5841          [90m│[39m
[90m│[39m  ϵ_t[80]       0.0257   0.9357  …  1.0031  -1.5013  -0.0075  1.5549          [90m│[39m
[90m│[39m  ϵ_t[81]       0.0028   0.9764     1.0186  -1.7332  0.0328   1.6283          [90m│[39m
[90m│[39m  ϵ_t[82]       0.0896   0.9868     1.0200  -1.4508  0.1174   1.6187          [90m│[39m
[90m│[39m  ϵ_t[83]       -0.0292  0.9616     0.9988  -1.7450  -0.0210  1.6052          [90m│[39m
[90m│[39m  init_incide…  4.5705   0.0950     0.9989  4.4160   4.5716   4.7300          [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

Posterior-predictive bands per stream, plotted against the simulated counts, show whether the shared infection process and the `W` weights together recover each stratum. That includes `total`, which is nowhere in the infection process itself and only assembled from it by `W`.

```julia
weighted_pred = predict(as_turing_model(
        weighted_model, (young = missing, old = missing, total = missing), n),
    weighted_chain)
young_bands = predictive_bands(weighted_pred, n, i -> @varname(young.y_t[i]))
old_bands = predictive_bands(weighted_pred, n, i -> @varname(old.y_t[i]))
total_bands = predictive_bands(weighted_pred, n, i -> @varname(total.y_t[i]))

fig2 = Figure(; size = (760, 780))
ax_young = Axis(fig2[1, 1]; ylabel = "Young")
ax_old = Axis(fig2[2, 1]; ylabel = "Old")
ax_total = Axis(fig2[3, 1]; ylabel = "Total (young + old)", xlabel = "Day")
for (ax, bands, obs, color) in (
        (ax_young, young_bands, age.generated_y_t.young, :teal),
        (ax_old, old_bands, age.generated_y_t.old, :firebrick),
        (ax_total, total_bands, age.generated_y_t.total, :purple))
    ci_ribbon!(ax, 1:n, bands; color = color, label = "posterior predictive")
    scatter!(ax, 1:n, obs; color = :black, markersize = 6, label = "simulated")
end
axislegend(ax_young; position = :lt)
fig2
```

![](rzwdzbx.png){width=760px height=780px}

Despite the slower mixing, the 95% band covers the simulated counts on almost every day for all three streams, so the many-to-one map is recovered. A single shared $R_t$ path, read through three collinear weighted views of it, is enough to pin that path. The `young` function and `old` need no independent signal of their own, and `total` still lands on its simulated series because `W` ties it to the same shared path.

Here the single renewal process supplied one infection stratum, broadcast through `W`. When the strata are genuinely **separate infection processes**, several distinct regions each with its own latent, swap the single infection model for [`CombineInfections`](/lib/public#ComposableTuringIDModels.CombineInfections). It draws each process independently and stacks the results into the same `infection-strata × time` matrix `SplitObservations`/`StrataMap` already expect, so `IDModel(CombineInfections([...]), SplitObservations(template, W))` maps several distinct infection processes onto streams end-to-end. For one process carried across a strata axis instead, with partially pooled per-stratum deviations, see [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) and [Partial pooling across groups](/tutorials/hierarchy-stacked#tutorial-hierarchy). It also composes with [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal)'s `mixing` slot, see [Coupled patch models](/tutorials/patch-models#tutorial-patches).

## References
1. K. Sherratt, S. Abbott, S. R. Meakin, J. Hellewell, J. D. Munday, N. Bosse, M. Jit and S. Funk. _Exploring surveillance data biases when estimating the reproduction              number: with insights into subpopulation transmission of              COVID-19 in England_. [Philosophical Transactions of the Royal Society B **376**, 20200283](https://doi.org/10.1098/rstb.2020.0283) (2021).
