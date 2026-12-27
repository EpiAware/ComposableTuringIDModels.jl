# Time-varying damping in an AR process

Every parameter slot of a component takes a raw prior. Which _kind_ of prior you put in the slot decides whether the parameter is **constant** or **time-varying**, by one mechanism any component can use.
- A bare `Distribution` gives a **constant** parameter, one scalar draw shared across the series with no length-`n` allocation.

- A **process**, a latent model such as a random walk, gives a **time-varying** parameter, a whole path with one value per step.

The component reads the parameter the same way at every step whichever it holds. The damping coefficient of an autoregressive process is the worked example here, but the same widening applies to any scalar parameter.

## Constant versus time-varying damping

A [`LatentSeries`](/lib/public#ComposableTuringIDModels.LatentSeries) of an `AR(1)` with a `Distribution` for its coefficient `φ` is an ordinary constant-coefficient autoregression, with one number for the whole series.

```julia
using ComposableTuringIDModels, Distributions, Turing, Random, Statistics
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: AR, ARIMA, RandomWalk
using Accessors: @set
using Mooncake
using ADTypes: AutoMooncake
Random.seed!(80)

constant = LatentSeries(AR(1); φ = Normal(0.4, 0.1))
```

```ansi
LatentSeries(AR)
└─ ϵ_t: HierarchicalNormal
```

Swapping the `Distribution` for a **process** turns the same slot into a time-varying coefficient path $\rho_t$.

$$z_t = \rho_t\, z_{t-1} + \epsilon_t, \qquad \rho_t = \tanh(u_t),$$

where the unconstrained path $u_t$ is drawn from the process, a random walk here, and `tanh` maps it into the stationary band $(-1, 1)$. This changes the prior for `φ` and leaves the recursion untouched.

```julia
damping = RecordExpectedLatent(
    TransformLatentModel(LatentSeries(RandomWalk()), u -> tanh.(u)))
tv = @set constant.priors.φ = damping
```

```ansi
LatentSeries(AR)
└─ ϵ_t: HierarchicalNormal
```

A process is used as drawn, so the map belongs to the process rather than to the autoregression. [`TransformLatentModel`](/lib/public#ComposableTuringIDModels.TransformLatentModel) applies it and [`RecordExpectedLatent`](/lib/public#ComposableTuringIDModels.RecordExpectedLatent) keeps the mapped path $\rho_t$ in the chain, as `φ.exp_latent`.

Built with `as_turing_model(m, n)` it returns the numeric length-`n` path, as every other latent model does.

```julia
using CairoMakie

fig = Figure(; size = (760, 300))
for (i, (title, latent)) in enumerate((
    "Constant damping" => constant, "Time-varying damping" => tv))
    ax = Axis(fig[1, i]; title, xlabel = "Time step", ylabel = "zₜ")
    for _ in 1:10
        lines!(ax, as_turing_model(latent, 50)(); color = (:seagreen, 0.5))
    end
end
fig
```

![](gembkgd.png){width=760px height=300px}

It returns a plain path, so it drops directly into any latent slot. Here that is the $r_t$ process of a [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) inside a composed [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel).

```julia
generation_time = [0.2, 0.3, 0.5]
nested = IDModel(
    Renewal(; generation_time, rt = tv,
        initialisation = Normal()),
    PoissonError())
```

## Recovering a known damping path

[`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) with `transformation = identity` and a fixed zero `initialisation` passes the autoregressive path through as the expected series. A [`NormalError`](/lib/public#ComposableTuringIDModels.NormalError) with a fixed standard deviation observes it.

```julia
model = IDModel(
    DirectInfections(;
        Z = tv, transformation = identity,
        initialisation = FixedIntercept(0.0)),
    NormalError(; std = FixedIntercept(0.01)))
```

We simulate one series whose true damping ramps from strong positive persistence through zero to mild anti-persistence, then recover it. The same model does the simulating, with the damping held at the known path and the innovations given a fixed standard deviation.

```julia
n = 100
ρ_true = 0.85 .- 1.15 .* range(0, 1; length = n - 1)  # 0.85 → −0.30
known = LatentSeries(AR(1);
    φ = TransformLatentModel(FixedIntercept(0.0), _ -> ρ_true),
    ϵ_t = HierarchicalNormal(; std = FixedIntercept(0.3)))
truth = @set model.infection_model.Z = known
y = as_turing_model(truth, missing, n)().generated_y_t

fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Time step", ylabel = "yₜ")
lines!(ax, 1:n, y; color = :black)
fig
```

![](hyzzeky.png){width=760px height=300px}

A single series informs each $\rho_t$ by one transition, so recovery leans on the smoothness of the random walk prior. A panel of series sharing one $\rho_t$ draw would sharpen it further.

Fitting under NUTS recovers $\rho_t$ from the chain. We draw two chains in parallel with `MCMCThreads()` and differentiate with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/).

```julia
posterior = as_turing_model(model, y, n)
# Seed here, not only at the top: the simulation above consumes the stream, so
# an unrelated edit would otherwise move this fit's numbers.
Random.seed!(180)
fit = sample(
    posterior, NUTS(0.85; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 300, 2; progress = false)
ρ_draws = reduce(hcat, vec(fit[@varname(φ.exp_latent)]))     # (n-1) × draws
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.000390625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0001953125
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 1 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 3 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 4 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

The posterior median falls with the true damping.

```julia
qs = [quantile(ρ_draws[t, :], [0.1, 0.5, 0.9]) for t in 1:(n - 1)]
lo = getindex.(qs, 1)
md = getindex.(qs, 2)
hi = getindex.(qs, 3)

fig = Figure(; size = (760, 420))
ax = Axis(fig[1, 1]; xlabel = "Time step", ylabel = "Damping ρₜ")
band!(ax, 1:(n - 1), lo, hi; color = (:seagreen, 0.25))
lines!(ax, 1:(n - 1), md; color = :seagreen, linewidth = 2,
    label = "posterior median")
lines!(ax, 1:(n - 1), ρ_true; color = :black, linestyle = :dash, linewidth = 2,
    label = "true ρₜ")
hlines!(ax, [0.0]; color = :grey, linestyle = :dot)
axislegend(ax; position = :lb)
fig
```

![](yzkfiwe.png){width=760px height=420px}

The prior starts the damping near zero, so the early values are pulled below the truth. A time-varying coefficient applies to an order-1 process.

Nothing about this is specific to an autoregression alone. An ARIMA takes the same prior for its `φ`.

```julia
arima_tv = LatentSeries(ARIMA(1, 1, 1);
    φ = damping, init = ([Normal()], [Normal(0.3, 0.3)]))
```

```ansi
LatentSeries(MA, AR, Differencing)
└─ ϵ_t: HierarchicalNormal
```
