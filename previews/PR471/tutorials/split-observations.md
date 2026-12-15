# Multiple observation streams: cases, deaths, and strata

Real-time surveillance rarely watches an epidemic through a single lens. The same infections surface as reported cases, hospital admissions, deaths, and often each of these split by age, region, or variant. These streams share one underlying infection process but differ in their reporting delay, ascertainment, and noise [[4](/reference/references#sherratt2021surveillance)]. Fitting them jointly, one infection trajectory and several observation streams, propagates uncertainty correctly and lets a sparse stream (deaths) borrow strength from a dense one (cases).

This tutorial uses one construct, [`Split`](/lib/public#ComposableTuringIDModels.Split), for every multi-stream shape. `Split` observes the expected series arriving at the point where it sits in the pipeline through several named streams, so _where you place it_ chooses the composition.
- **Parallel**, placed high on infections. Every stream observes the _same_ $I_t$, cases and deaths each a delayed, ascertained fraction of $I_t$.

- **Cascade**, placed low after a shared layer. A later stream is observed _downstream_ of an earlier one, deaths as a delayed fraction of the _expected reported cases_.

- **Strata**, one stream per data-defined group such as an age band.

## How `Split` threads streams

Every observation model in the package returns the uniform pair `(; y_t, expected)`, the sampled observations `y_t` and the pre-error `expected` series the error was scored against. Exposing `expected` is what lets `Split` do all three shapes with one mechanism. `Split` feeds each stream the `expected` series reaching it, and because `Split` is itself an observation model a shared modifier can run _before_ it. `Split((cases = …, deaths = …))` on its own splits infections (parallel). `LatentDelay(Split((cases = …, deaths = …)), pmf)` applies a common delay first and then splits, so a stream nested inside another stream's pipeline sits downstream of it (cascade).

>
> A downstream stream reads its upstream stream's **expected** (pre-error) series, never its realised, sampled counts. So a cascade threads the _mean_ reported cases into deaths, not a noisy draw. The case where an observation depends on another stream's _realised_ observation is not covered here and is out of scope for now.
>

`Split` also prefixes each stream's sampled variables with the stream name automatically, so the streams stay distinct without any manual prefix layer.

## Parallel: cases and deaths from shared infections

We drive the streams with a renewal infection process, exactly as in the [renewal tutorial](/tutorials/renewal-negbin#tutorial-renewal), and observe it through two pipelines. Cases are a short-delay, high-ascertainment negative-binomial stream. Deaths are a long-delay stream whose ascertainment, the infection-fatality ratio, is itself _estimated_. Each stream is a full observation model, so its ascertainment can be a fixed fraction or, as here, a latent [`Intercept`](/lib/public#ComposableTuringIDModels.Intercept) model with a prior.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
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

parallel = Split((cases = cases, deaths = deaths))
```

```ansi
Split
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
└─ observation: Split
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
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 8 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/JKeNC/src/mcmc/hmc.jl:496[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/JKeNC/src/mcmc/hmc.jl:496[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 9 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/JKeNC/src/mcmc/hmc.jl:496[39m
```

The two streams keep their own overdispersion parameters, prefixed by `Split` as `cases.cluster_factor` and `deaths.cluster_factor`, while sharing the one infection trajectory. The deaths stream's estimated IFR intercept (`deaths.Ascertainment.intercept`) is recovered alongside them. The dense case stream pins the shared $R_t$ process. The sparse death stream is observed jointly rather than fit in isolation.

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
[90m│[39m  init[1]       -0.0207  0.1910     1.0027  -0.3375  -0.0214  0.3080          [90m│[39m
[90m│[39m  init[2]       0.3012   0.1441     1.0001  0.0530   0.3129   0.5306          [90m│[39m
[90m│[39m  damp[1]       0.7876   0.0443     1.0039  0.7115   0.7894   0.8570          [90m│[39m
[90m│[39m  damp[2]       0.0875   0.0417     1.0134  0.0188   0.0901   0.1563          [90m│[39m
[90m│[39m  std           0.0667   0.0258  …  1.0094  0.0330   0.0620   0.1191          [90m│[39m
[90m│[39m  ϵ_t[1]        0.3565   0.9631     1.0041  -1.2194  0.3659   1.9396          [90m│[39m
[90m│[39m  ϵ_t[2]        0.4348   0.8911     1.0007  -1.0348  0.4098   1.9028          [90m│[39m
[90m│[39m  ϵ_t[3]        0.3791   0.9153     0.9990  -1.1505  0.3757   1.8418          [90m│[39m
[90m│[39m  ϵ_t[4]        0.4426   1.0484     1.0049  -1.2643  0.4452   2.0531          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[105]      -0.0857  0.9688  …  1.0063  -1.7435  -0.0818  1.5092          [90m│[39m
[90m│[39m  ϵ_t[106]      -0.0613  1.0025     1.0146  -1.7519  -0.0622  1.6343          [90m│[39m
[90m│[39m  ϵ_t[107]      0.0266   0.9608     1.0051  -1.5312  0.0330   1.5656          [90m│[39m
[90m│[39m  ϵ_t[108]      0.0424   1.0193     1.0189  -1.6737  0.0485   1.7160          [90m│[39m
[90m│[39m  ϵ_t[109]      0.0409   1.0639     0.9987  -1.6833  0.0311   1.7264          [90m│[39m
[90m│[39m  init_incide…  4.6466   0.1073  …  1.0040  4.4676   4.6466   4.8281          [90m│[39m
[90m│[39m  cases.clust…  0.1863   0.0160     1.0137  0.1616   0.1850   0.2129          [90m│[39m
[90m│[39m  deaths.Asce…  -4.0845  0.0588     1.0087  -4.1781  -4.0834  -3.9902         [90m│[39m
[90m│[39m  deaths.clus…  0.1199   0.0759     1.0062  0.0125   0.1153   0.2530          [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

Summary statistics confirm the parameters converged, but they do not show whether the fit actually tracks the two simulated series. Posterior-predictive draws from the same fitted chain, plotted against the simulated counts, close that loop. The helpers below turn a `time × draws` matrix into 50% and 95% credible bands and draw a median line with ribbons. `predictive_bands` walks a named stream's per-index sampled `y_t`, filling any index a stream's delay leaves unscored with `missing`.

`Split` prefixes each stream's `y_t`, so `predictive_bands` reads `cases.y_t[i]` and `deaths.y_t[i]` off the `predict` chain, the prefixed equivalent of the bare `y_t[i]` the [renewal tutorial](/tutorials/renewal-negbin#tutorial-renewal) reads from a single-stream model.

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

![](uvdkxuj.png){width=760px height=620px}

The band covers the simulated series on almost every day for both streams, and both medians track the outbreak's rise and fall rather than sitting flat at the mean. The sparser death series (82 simulated deaths against 6576 cases over the same 70 days) still recovers. Its band is visibly wider, but it moves with the same underlying trajectory rather than needing its own signal to do so.

## Cascade: deaths downstream of reported cases

In the parallel model, cases and deaths both branch off infections, so a reporting artefact in the case series (a weekend dip, an ascertainment change) does _not_ touch deaths. Sometimes we want the opposite, deaths modelled as a delayed fraction of the _reported cases_, so whatever is reflected in cases propagates into deaths. That is a cascade $I_t \to \text{cases} \to \text{deaths}$, and it is the same [`Split`](/lib/public#ComposableTuringIDModels.Split) placed _lower_ in the stack. Share the infection→case-report delay, then split.

```julia
cascade = LatentDelay(                                   # infection→case delay
    Split((
        cases = NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
        deaths = LatentDelay(                            # case→death delay
            Ascertainment(NegativeBinomialError(cluster_factor = HalfNormal(0.1)),
                FixedIntercept(log(0.02))),
            LogNormal(2.2, 0.3)))),
    LogNormal(1.6, 0.5))
```

```ansi
LatentDelay
└─ model: Split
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
(cases_expected = 87, deaths_expected = 70, deaths_per_case = 0.015)
```

## Strata: one stream per age band

A stratified stream, one observation series per age band, region, or variant, is again the same construct, here composed with the renewal infection process and observed through one named stream per band. Each band is a full observation model, so its delay and ascertainment can differ, and its parameters are namespaced by the band name.

```julia
strata_obs = Split((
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
(young = 1641, old = 916)
```

The streams above each observe the _same_ infections. When the streams instead draw on a **weighted mix** of infections, one band, another band, and a summed total, the same `Split` carries an `observation-strata × infection-strata` weight matrix, and a single **template** model is replicated once per data stream. `Split(template, W)` projects the infection series reaching it through `W`, so it composes inside an `IDModel` like any other observation model. The infections come from the modelled process, not a hand-built series. One weight matrix covers the one-to-one (an identity map), many-to-one (an aggregation row summing infection strata into one stream), and many-to-many (a general matrix) infection → observation cases.

Here the renewal process supplies one infection stratum, and `W` maps it onto a `young` band, an `old` band, and their `total`.

```julia
W = reshape([0.7, 0.3, 1.0], 3, 1)                  # young, old, and their total
weighted = Split(LatentDelay(PoissonError(), LogNormal(1.6, 0.5)), W)
weighted_model = IDModel(renewal, weighted)
age = as_turing_model(
    weighted_model, (young = missing, old = missing, total = missing), n)()
map(s -> sum(skipmissing(s)), age.generated_y_t)         # simulated total per band
```

```ansi
(young = 3590, old = 1589, total = 5234)
```

The aggregate `total` stream sees the summed expected infections of both bands, so its expected series is exactly `young .+ old`.

Simulating checks that the forward map runs. It does not check that a many-to-one `W` is actually **recoverable** from data. Fitting `weighted_model` to its own simulated streams answers that. The fit conditions on `young`, `old`, and the aggregate `total` together, exactly as [`Split`](/lib/public#ComposableTuringIDModels.Split) conditions on any other named streams.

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
[36m[1m└ [22m[39m  ϵ = 0.003125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 9.5367431640625e-8
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 4 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/JKeNC/src/mcmc/hmc.jl:496[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 4 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/JKeNC/src/mcmc/hmc.jl:496[39m
```

`young`, `old`, and `total` are not three independent counts. `total` is exactly `young + old`, so all three read the same one-stratum $R_t$ path through fixed, unequal weights rather than each pinning it independently. That collinearity makes the $\epsilon_t$ innovations mix more slowly than the two-stream parallel fit above.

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
[90m│[39m  init[1]       0.0013   0.2042     1.0012  -0.3488  0.0129   0.3322          [90m│[39m
[90m│[39m  init[2]       -0.0537  0.1406     1.0113  -0.2734  -0.0664  0.1793          [90m│[39m
[90m│[39m  damp[1]       0.7748   0.0435     1.0061  0.6981   0.7774   0.8413          [90m│[39m
[90m│[39m  damp[2]       0.0755   0.0380     1.0284  0.0184   0.0733   0.1372          [90m│[39m
[90m│[39m  std           0.1045   0.0252  …  1.0051  0.0662   0.1022   0.1465          [90m│[39m
[90m│[39m  ϵ_t[1]        -0.2319  0.9957     1.0211  -2.0151  -0.1353  1.2963          [90m│[39m
[90m│[39m  ϵ_t[2]        -0.1751  0.9922     1.0715  -1.8119  -0.1668  1.3014          [90m│[39m
[90m│[39m  ϵ_t[3]        0.0734   0.8739     1.0071  -1.2584  0.0434   1.4693          [90m│[39m
[90m│[39m  ϵ_t[4]        0.1263   0.9539     1.0209  -1.4792  0.1505   1.6203          [90m│[39m
[90m│[39m  ⋮                              ⋱                                            [90m│[39m
[90m│[39m  ϵ_t[76]       -0.3116  0.8432     1.0422  -1.7367  -0.3194  1.1571          [90m│[39m
[90m│[39m  ϵ_t[77]       -0.7526  0.9620     1.1638  -2.3574  -0.7579  0.7256          [90m│[39m
[90m│[39m  ϵ_t[78]       -0.1532  0.9213     1.0664  -1.6351  -0.2122  1.4386          [90m│[39m
[90m│[39m  ϵ_t[79]       -0.3147  0.9359     1.1402  -2.0355  -0.2757  1.1069          [90m│[39m
[90m│[39m  ϵ_t[80]       -0.3077  0.8995  …  1.0479  -1.7240  -0.3660  1.2768          [90m│[39m
[90m│[39m  ϵ_t[81]       0.0382   1.0088     1.0018  -1.7237  0.0909   1.5894          [90m│[39m
[90m│[39m  ϵ_t[82]       -0.1158  0.9621     1.0092  -1.6307  -0.1473  1.5539          [90m│[39m
[90m│[39m  ϵ_t[83]       0.2357   0.9234     1.1056  -1.2067  0.1703   1.7072          [90m│[39m
[90m│[39m  init_incide…  4.5820   0.1014     1.0039  4.4150   4.5814   4.7500          [90m│[39m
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

![](zwazmxf.png){width=760px height=780px}

Despite the slower mixing, the 95% band covers the simulated counts on almost every day for all three streams, so the many-to-one map is recovered. A single shared $R_t$ path, read through three collinear weighted views of it, is enough to pin that path. `young` and `old` need no independent signal of their own, and `total` still lands on its simulated series because `W` ties it to the same shared path.

Here the single renewal process supplied one infection stratum, broadcast through `W`. When the strata are genuinely **separate infection processes**, several distinct regions each with its own latent, swap the single infection model for [`CombineInfections`](/lib/public#ComposableTuringIDModels.CombineInfections). It draws each process independently and stacks the results into the same `infection-strata × time` matrix `Split`/`StrataMap` already expect, so `IDModel(CombineInfections([...]), Split(template, W))` maps several distinct infection processes onto streams end-to-end. For one process carried across a strata axis instead, with partially pooled per-stratum deviations, see [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) and [Partial pooling across groups](/tutorials/hierarchy-stacked#tutorial-hierarchy). It also composes with [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal)'s `mixing` slot, see [Coupled patch models](/tutorials/patch-models#tutorial-patches).

## References
1. K. Sherratt, S. Abbott, S. R. Meakin, J. Hellewell, J. D. Munday, N. Bosse, M. Jit and S. Funk. _Exploring surveillance data biases when estimating the reproduction              number: with insights into subpopulation transmission of              COVID-19 in England_. [Philosophical Transactions of the Royal Society B **376**, 20200283](https://doi.org/10.1098/rstb.2020.0283) (2021).
