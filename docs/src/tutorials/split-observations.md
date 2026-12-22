```@meta
CurrentModule = ComposableTuringIDModels
```

# [Multiple observation streams: cases, deaths, and strata](@id tutorial-split)

Real-time surveillance rarely watches an epidemic through a single lens.
The same infections surface as reported cases, hospital admissions, deaths, and often each of these split by age, region, or variant.
These streams share one underlying infection process but differ in their reporting delay, ascertainment, and noise [sherratt2021surveillance](@citep).
Fitting them jointly, one infection trajectory and several observation streams, propagates uncertainty correctly and lets a sparse stream (deaths) borrow strength from a dense one (cases).

This tutorial uses one construct, [`SplitObservations`](@ref), for every multi-stream shape.
The `SplitObservations` observes the expected series arriving at the point where it sits in the pipeline through several named streams, so *where you place it* chooses the composition.

  - **Parallel**, placed high on infections.
    Every stream observes the *same* ``I_t``, cases and deaths each a delayed, ascertained fraction of ``I_t``.
  - **Cascade**, placed low after a shared layer.
    A later stream is observed *downstream* of an earlier one, deaths as a delayed fraction of the *expected reported cases*.
  - **Strata**, one stream per data-defined group such as an age band.

## How `SplitObservations` threads streams

Every observation model in the package returns the uniform pair `(; y_t, expected)`, the sampled observations `y_t` and the pre-error `expected` series the error was scored against.
Exposing `expected` is what lets `SplitObservations` do all three shapes with one mechanism.
The `SplitObservations` feeds each stream the `expected` series reaching it, and because `SplitObservations` is itself an observation model a shared modifier can run *before* it.
Here, `SplitObservations((cases = …, deaths = …))` on its own splits infections (parallel).
Here, `LatentDelay(SplitObservations((cases = …, deaths = …)), pmf)` applies a common delay first and then splits, so a stream nested inside another stream's pipeline sits downstream of it (cascade).

!!! note "The threaded quantity is the expected, not the realised, series"
    A downstream stream reads its upstream stream's **expected** (pre-error) series, never its realised, sampled counts.
    So a cascade threads the *mean* reported cases into deaths, not a noisy draw.
    The case where an observation depends on another stream's *realised* observation is not covered here and is out of scope for now.

`SplitObservations` also prefixes each stream's sampled variables with the stream name automatically, so the streams stay distinct without any manual prefix layer.

## Parallel: cases and deaths from shared infections

We drive the streams with a renewal infection process, exactly as in the [renewal tutorial](@ref tutorial-renewal), and observe it through two pipelines.
Cases are a short-delay, high-ascertainment negative-binomial stream.
Deaths are a long-delay stream whose ascertainment, the infection-fatality ratio, is itself *estimated*.
Each stream is a full observation model, so its ascertainment can be a fixed fraction or, as here, a latent [`Intercept`](@ref) model with a prior.

```@example split
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using ComposableTuringIDModels: AR, Renewal
using ComposableTuringIDModels: Intercept
using ADTypes: AutoMooncake
using Accessors
Random.seed!(1234)

latent = AR(
    damp = [truncated(Normal(0.8, 0.05), 0, 1),
        truncated(Normal(0.1, 0.05), 0, 1)],
    init = [Normal(0.0, 0.2), Normal(0.0, 0.2)],
    ϵ_t = HierarchicalNormal(std = truncated(Normal(0, 0.125); lower = 0)))
renewal = Renewal(; generation_time = Gamma(6.5, 0.62),
    rt = latent, initialisation = Normal(log(100.0), 0.1))

cases = LatentDelay(
    Ascertainment(NegativeBinomialError(cluster_factor = truncated(Normal(0, 0.125); lower = 0)),
        FixedIntercept(log(0.6))),                     # ~60% case ascertainment
    LogNormal(1.6, 0.5))                                # short infection→report delay
deaths = @set cases.model.latent_model = Intercept(Normal(log(0.015), 0.25))  # ~1.5% IFR
deaths = @set deaths.delay = LogNormal(2.8, 0.4)    # long infection→death delay

parallel = SplitObservations((cases = cases, deaths = deaths))
```

A multi-stream model is assembled exactly like a single-stream one.

```@example split
model = IDModel(renewal, parallel)
```

Passing `missing` data simulates a synthetic outbreak.
The per-stream data contract is a `NamedTuple` keyed by stream name, and the returned `generated_y_t` is a `NamedTuple` of the two simulated series.

```@example split
n = 70
sim = as_turing_model(model, (cases = missing, deaths = missing), n)()
y = sim.generated_y_t

using CairoMakie, Statistics

# Every stream ends on day `n`.
days(series) = (n - length(series) + 1):n

fig = Figure(; size = (760, 420))
ax1 = Axis(fig[1, 1]; ylabel = "Cases")
scatter!(ax1, days(y.cases), y.cases; color = :teal)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Deaths")
scatter!(ax2, days(y.deaths), y.deaths; color = :firebrick)
linkxaxes!(ax1, ax2)
fig
```

The two series come back at different lengths.
One infection series serves both streams, so it is long enough for the deeper infection→death delay, and the shorter infection→report delay leaves the cases stream with expected values for earlier days too.
Both are scored.
Pass each stream the observations it has, and [`data_requirements`](@ref) reports the two lengths before the model is built.

Fitting conditions on both streams at once.
We draw two chains in parallel with `MCMCThreads()`, matching the other tutorials, and differentiate with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/), the recommended backend for this package (see [Automatic differentiation backend](@ref ad-backends)).

```@example split
posterior = as_turing_model(model, y, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
nothing # hide
```

The two streams keep their own overdispersion parameters, prefixed by `SplitObservations` as `cases.cluster_factor` and `deaths.cluster_factor`, while sharing the one infection trajectory.
The deaths stream's estimated IFR intercept (`deaths.Ascertainment.intercept`) is recovered alongside them.
The dense case stream pins the shared ``R_t`` process.
The sparse death stream is observed jointly rather than fit in isolation.

`predict` on the model with `missing` streams draws new counts for each posterior sample, and `returned` gives each draw's series by stream name.

One helper draws the posterior median with 50% and 95% bands from a `time × draws` matrix.

```@example split
function ci_ribbon!(ax, ts, paths; color, label)
    qs = [0.025, 0.25, 0.5, 0.75, 0.975]
    b = mapslices(row -> quantile(row, qs), paths; dims = 2)
    band!(ax, ts, b[:, 1], b[:, 5]; color = (color, 0.15))
    band!(ax, ts, b[:, 2], b[:, 4]; color = (color, 0.3))
    lines!(ax, ts, b[:, 3]; color = color, linewidth = 2, label = label)
end
nothing # hide
```

```@example split
blank = as_turing_model(model, (cases = missing, deaths = missing), n)
draws = vec(returned(blank, predict(blank, chain)))

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Cases")
ci_ribbon!(ax1, days(y.cases), stack(d -> d.generated_y_t.cases, draws);
    color = :teal, label = "posterior predictive")
scatter!(ax1, days(y.cases), y.cases; color = :black, markersize = 6,
    label = "simulated")
axislegend(ax1; position = :lt)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Deaths")
ci_ribbon!(ax2, days(y.deaths), stack(d -> d.generated_y_t.deaths, draws);
    color = :firebrick, label = "posterior predictive")
scatter!(ax2, days(y.deaths), y.deaths; color = :black, markersize = 6,
    label = "simulated")
axislegend(ax2; position = :lt)
linkxaxes!(ax1, ax2)
fig
```

Both medians follow the simulated series.
The relative uncertainty is larger for deaths, which are far fewer than cases.

## Cascade: deaths downstream of reported cases

In the parallel model, cases and deaths both branch off infections, so a reporting artefact in the case series (a weekend dip, an ascertainment change) does *not* touch deaths.
Sometimes we want the opposite, deaths modelled as a delayed fraction of the *reported cases*, so whatever is reflected in cases propagates into deaths.
That is a cascade ``I_t \to \text{cases} \to \text{deaths}``, and it is the same [`SplitObservations`](@ref) placed *lower* in the stack.
Share the infection→case-report delay, then split.

```@example split
cascade = LatentDelay(                                   # infection→case delay
    SplitObservations((
        cases = NegativeBinomialError(cluster_factor = truncated(Normal(0, 0.125); lower = 0)),
        deaths = LatentDelay(                            # case→death delay
            Ascertainment(NegativeBinomialError(cluster_factor = truncated(Normal(0, 0.125); lower = 0)),
                FixedIntercept(log(0.02))),
            LogNormal(2.2, 0.3)))),
    LogNormal(1.6, 0.5))
```

The deaths stream's expected input is the delayed-and-ascertained *expected cases* rather than the raw infections, so it is both scaled by the fatality fraction and shortened by the case delay.

```@example split
cascade_model = IDModel(renewal, cascade)
cas = as_turing_model(cascade_model, (cases = missing, deaths = missing), n)()

fig = Figure(; size = (760, 420))
ax1 = Axis(fig[1, 1]; ylabel = "Cases")
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Deaths")
for (ax, stream, color) in (
    (ax1, :cases, :teal), (ax2, :deaths, :firebrick))
    expected, reported = cas.expected_y_t[stream], cas.generated_y_t[stream]
    lines!(ax, days(expected), expected; color, linewidth = 2,
        label = "expected")
    scatter!(ax, days(reported), reported; color = :black, markersize = 6,
        label = "simulated")
    axislegend(ax; position = :lt)
end
linkxaxes!(ax1, ax2)
fig
```

## Strata: one stream per age band

A stratified stream, one observation series per age band, region, or variant, is again the same construct, here composed with the renewal infection process and observed by one named stream per band.
Each band is a full observation model, so its delay and ascertainment can differ, and its parameters are namespaced by the band name.

```@example split
strata_obs = SplitObservations((
    young = LatentDelay(
        Ascertainment(NegativeBinomialError(cluster_factor = truncated(Normal(0, 0.125); lower = 0)),
            FixedIntercept(log(0.7))), LogNormal(1.5, 0.4)),
    old = LatentDelay(
        Ascertainment(NegativeBinomialError(cluster_factor = truncated(Normal(0, 0.125); lower = 0)),
            FixedIntercept(log(0.4))), LogNormal(1.8, 0.4))))
strata_model = IDModel(renewal, strata_obs)
strata_sim = as_turing_model(
    strata_model, (young = missing, old = missing), n)().generated_y_t

fig = Figure(; size = (760, 320))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Cases")
for (band, color) in (:young => :teal, :old => :firebrick)
    scatter!(ax, days(strata_sim[band]), strata_sim[band]; color,
        label = string(band))
end
axislegend(ax; position = :lt)
fig
```

The streams above each observe the *same* infections.
When the streams instead draw on a **weighted mix** of infections, one band, another band, and a summed total, the same `SplitObservations` carries an `observation-strata × infection-strata` weight matrix, and a single **template** model is replicated once per data stream.
Here, `SplitObservations(template, W)` projects the infection series reaching it through `W`, so it composes inside an `IDModel` like any other observation model.
The infections come from the modelled process, not a hand-built series.
One weight matrix covers the one-to-one (an identity map), many-to-one (an aggregation row summing infection strata into one stream), and many-to-many (a general matrix) infection → observation cases.

Here the renewal process supplies one infection stratum, and `W` maps it onto a `young` band, an `old` band, and their `total`.

```@example split
W = reshape([0.7, 0.3, 1.0], 3, 1)                  # young, old, and their total
weighted = SplitObservations(LatentDelay(PoissonError(), LogNormal(1.6, 0.5)), W)
weighted_model = IDModel(renewal, weighted)
age = as_turing_model(
    weighted_model, (young = missing, old = missing, total = missing), n)()
nothing # hide
```

The aggregate `total` stream sees the summed expected infections of both bands, so its expected series is exactly `young .+ old`.

Simulating checks that the forward map runs.
It does not check that a many-to-one `W` is actually **recoverable** from data.
Fitting `weighted_model` to its own simulated streams answers that.
The fit conditions on `young`, `old`, and the aggregate `total` together, exactly as [`SplitObservations`](@ref) conditions on any other named streams.

```@example split
weighted_posterior = as_turing_model(weighted_model, age.generated_y_t, n)
weighted_chain = sample(
    weighted_posterior, NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false)
nothing # hide
```

`young`, `old`, and `total` all read the same ``R_t`` path through fixed weights.

Posterior-predictive bands per stream, plotted against the simulated counts, show whether the shared infection process and the `W` weights together recover each stratum.
That includes `total`, which is nowhere in the infection process itself and only assembled from it by `W`.

```@example split
weighted_blank = as_turing_model(
    weighted_model, (young = missing, old = missing, total = missing), n)
weighted_draws = vec(
    returned(weighted_blank, predict(weighted_blank, weighted_chain)))

fig2 = Figure(; size = (760, 780))
ax_young = Axis(fig2[1, 1]; ylabel = "Young")
ax_old = Axis(fig2[2, 1]; ylabel = "Old")
ax_total = Axis(fig2[3, 1]; ylabel = "Total (young + old)", xlabel = "Day")
for (ax, stream, color) in ((ax_young, :young, :teal),
    (ax_old, :old, :firebrick), (ax_total, :total, :purple))
    obs = age.generated_y_t[stream]
    ci_ribbon!(ax, days(obs),
        stack(d -> d.generated_y_t[stream], weighted_draws);
        color = color, label = "posterior predictive")
    scatter!(ax, days(obs), obs; color = :black, markersize = 6,
        label = "simulated")
end
axislegend(ax_young; position = :lt)
fig2
```

The fit recovers all three streams from one shared ``R_t`` path.

Here the single renewal process supplied one infection stratum, broadcast through `W`.
When the strata are genuinely **separate infection processes**, several distinct regions each with its own latent, swap the single infection model for [`CombineInfections`](@ref).
It draws each process independently and stacks the results into the same `infection-strata × time` matrix `SplitObservations`/`StrataMap` already expect, so `IDModel(CombineInfections([...]), SplitObservations(template, W))` maps several distinct infection processes onto streams end-to-end.
For one process carried across a strata axis instead, with partially pooled per-stratum deviations, see [`Stratify`](@ref) and [Partial pooling across groups](@ref tutorial-hierarchy).
It also composes with [`Renewal`](@ref)'s `mixing` slot, see [Coupled patch models](@ref tutorial-patches).

## References

```@bibliography
Pages = ["split-observations.md"]
Canonical = false
```
