# Partial pooling across groups in a composed model

A multi-group epidemic is a panel, one shared infection process seen by several groups, each reporting it at its own level. The [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) expresses this panel directly. A shared process is drawn once over time, and a per-group deviation is drawn once over the group axis. The two combine into one `groups × time` latent matrix. The [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) then observes every group through the same observation model, namespaced by group. See the [Composable design](/explanation/design#Composable-design) page for how the two compose.

This page drives a per-group reporting level with a [`Hierarchy`](/lib/public#ComposableTuringIDModels.Hierarchy) inside a [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify). It simulates from that model and fits it end-to-end under NUTS, recovering the per-group levels. The group dimension threads from the data and the group prior is namespaced by the component, so the panel composes with no hand-orchestration.

## The composed model

The shared epidemic is a [`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) process carrying a random walk, observed with a [`PoissonError`](/lib/public#ComposableTuringIDModels.PoissonError). The [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) puts a per-group level on that latent. Every group shares the same random walk, offset by its own log-level $\ell_g$, so each group's infection curve is the shared curve scaled by $e^{\ell_g}$. Those per-group levels are partially pooled with a [`Hierarchy`](/lib/public#ComposableTuringIDModels.Hierarchy), supplied as `Stratify`'s `across` slot.

```julia
using ComposableTuringIDModels, Distributions, Turing, Random, Statistics
using ComposableTuringIDModels: Hierarchy, IID, Stratify
using ComposableTimeSeries: RandomWalk
using Turing: returned
Random.seed!(77)

hierarchy = Hierarchy(; mean = Normal(0.0, 0.5), across = IID(Normal(0.0, 0.5)))
model = IDModel(
    DirectInfections(; Z = Stratify(LatentSeries(RandomWalk()), hierarchy),
        initialisation = Normal(log(50.0), 0.2)),
    SplitObservations(PoissonError()))
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: Stratify
│     ├─ shared: LatentSeries(RandomWalk)
│     │  └─ ϵ_t: HierarchicalNormal
│     └─ across: Hierarchy
│        └─ across: IID
└─ observation: SplitObservations
   └─ template: PoissonError
```

The grouping dimension is **not** a field of any component. Passing `as_turing_model(model, Y)` reads `n_groups` and `n_time` from the shape of the data matrix `Y`, where rows are groups and columns are time. `n_groups` goes to the [`Hierarchy`](/lib/public#ComposableTuringIDModels.Hierarchy) through `Stratify`'s `across` slot, and `n_time` to the shared random walk, the same way a series length is passed to `as_turing_model(latent, n)`.

The group prior carries its own innovations (the [`IID`](/lib/public#ComposableTuringIDModels.IID) `across` process samples an `ϵ_t`), which under the prefix-off submodel convention would collide with the infection `RandomWalk`'s own `ϵ_t`. The [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) prefixes its `across` slot automatically so the two never collide, and [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) prefixes each group's observation with `group<g>`. The `Stratify`'s `combine` argument maps a group's level and the shared path onto that group's row of the latent matrix. By default this is additive, $Z_{g,t} = \text{shared}_t + \ell_g$. Swap `combine` for a different mapping the way [`Ascertainment`](/lib/public#ComposableTuringIDModels.Ascertainment) swaps its `transform`.

## Simulate

Passing an all-`missing` matrix makes the model a prior simulator. We simulate eight groups over 24 time steps. Only the _relative_ group levels are identified. Adding a constant to every group's level and subtracting it from the shared path gives the same $Z_t$, so the two are confounded. We therefore compare relative levels.

```julia
n_time, n_groups = 24, 8
Ymiss = Matrix{Union{Missing, Float64}}(missing, n_groups, n_time)
sim = as_turing_model(model, Ymiss)()
Ydata = Float64.(reduce(vcat,
    [permutedims(sim.generated_y_t[Symbol(:group, g)]) for g in 1:n_groups]))
group_level(Z) = vec(mean(Z; dims = 2)) .- mean(Z)
true_levels = group_level(sim.Z_t)

using CairoMakie
fig = Figure(; size = (760, 320))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Cases")
series!(ax, 1:n_time, Ydata; labels = ["Group $g" for g in 1:n_groups],
    color = :tab10)
Legend(fig[1, 2], ax)
fig
```

![](icafhtp.png){width=760px height=320px}

The groups share one shape and differ only through their level and Poisson noise.

## Fit

Conditioning on the simulated counts and sampling with NUTS recovers the posterior end-to-end. We draw two chains in parallel with `MCMCThreads()` and differentiate with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/), the recommended backend for this package (see [Automatic differentiation backend](/benchmarks/ad-comparison#ad-backends)).

```julia
using Mooncake
using ADTypes: AutoMooncake

posterior = as_turing_model(model, Ydata)
chain = sample(
    posterior, NUTS(0.85; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 300, 2; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 1.220703125e-5
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
```

`returned` gives the generated `Z_t` for each posterior draw, and from it the relative level of each group.

```julia
level_draws = reduce(hcat,
    [group_level(g.Z_t) for g in vec(returned(posterior, chain))])
qs = [quantile(level_draws[g, :], [0.1, 0.5, 0.9]) for g in 1:n_groups]
lo = getindex.(qs, 1)
md = getindex.(qs, 2)
hi = getindex.(qs, 3)

fig = Figure(; size = (620, 460))
ax = Axis(fig[1, 1]; xlabel = "True group level ℓ_g",
    ylabel = "Posterior level ℓ_g")
lims = (minimum(true_levels) - 0.4, maximum(true_levels) + 0.4)
lines!(ax, [lims...], [lims...]; color = :grey, linestyle = :dash)
rangebars!(ax, true_levels, lo, hi; color = :seagreen, whiskerwidth = 10)
scatter!(ax, true_levels, md; color = :seagreen, markersize = 12)
fig
```

![](bqdnevd.png){width=620px height=460px}

The intervals are 80% credible intervals, and most cross the $y = x$ line. Swapping `across = LatentSeries(RandomWalk())` in the [`Hierarchy`](/lib/public#ComposableTuringIDModels.Hierarchy) would instead pool _neighbouring_ groups (correlated ordered strata). Swapping `Stratify`'s `across` slot for a bare [`IID`](/lib/public#ComposableTuringIDModels.IID) or a `Distribution` would drop the shared level for independent per-group levels, each with no other change.

When the groups are genuinely **separate** infection processes rather than one shared curve, several distinct regions each with its own latent, see [`CombineInfections`](/lib/public#ComposableTuringIDModels.CombineInfections) instead. That is described on the [Multiple observation streams](/tutorials/split-observations#tutorial-split) page.
