# Renewal modifiers: susceptible depletion and importation

A [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) process can be extended by _modifiers_ that change how the next incidence is formed. This page takes one delayed renewal process and adds two of them, so the contribution of each is visible against the same baseline. [`SusceptibleDepletion`](/lib/public#ComposableTuringIDModels.SusceptibleDepletion) bounds the epidemic by a finite population, and [`ImportedCases`](/lib/public#ComposableTuringIDModels.ImportedCases) seeds infections from outside it.

Everything else is held fixed: the same generation interval, the same reproduction number, the same reporting delay, and the same initial incidence. Only the modifier list changes.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, Mooncake
using CairoMakie
using ADTypes: AutoMooncake
using DynamicPPL: fix
using Statistics: quantile

Random.seed!(20260727)
```

## A delayed renewal process

The infection process is a renewal equation with a discretised generation interval and a constant $R_t = 1.3$. Fixing $\log R_t$ with a [`FixedIntercept`](/lib/public#ComposableTuringIDModels.FixedIntercept) keeps the comparison clean. Any difference between the runs below is the modifiers' doing rather than a different draw of the reproduction number.

```julia
gen_int = [0.2, 0.3, 0.3, 0.2]
n = 60
pop_size = 2_000.0

function renewal(modifiers...)
    return Renewal(
        gen_int, modifiers...;
        rt = FixedIntercept(log(1.3)), initialisation = Normal()
    )
end
```

Reported cases are the infections convolved with a reporting delay and observed with negative-binomial noise. That is a [`LatentDelay`](/lib/public#ComposableTuringIDModels.LatentDelay) wrapped around a [`NegativeBinomialError`](/lib/public#ComposableTuringIDModels.NegativeBinomialError).

```julia
delay = [0.1, 0.4, 0.3, 0.2]
obs = LatentDelay(
    NegativeBinomialError(cluster_factor = HalfNormal(0.1)), delay
)
```

```ansi
LatentDelay
└─ model: NegativeBinomialError
```

## Three models

The three models differ only in the modifiers composed onto the renewal step. Modifiers apply in the order given, so importation here is added _after_ depletion. Imported infections are therefore not scaled by the susceptible fraction and do not themselves deplete the pool.

```julia
models = (
    plain = IDModel(renewal(), obs),
    depleting = IDModel(renewal(SusceptibleDepletion(pop_size)), obs),
    seeded = IDModel(
        renewal(
            SusceptibleDepletion(pop_size),
            ImportedCases(FixedIntercept(log(2.0)))
        ),
        obs
    ),
)
```

Simulating from each model with `missing` observations and the same fixed initial incidence returns its infections and reported cases.

```julia
simulate(model) = fix(
    as_turing_model(model, missing, n),
    (init_incidence = log(1.0),)
)()

sims = map(simulate, models)
```

## What each modifier does

Both panels use a log scale. The reported counts in the lower panel are floored at one so zero-report days stay visible. The reporting delay leaves the first `length(delay) - 1` days without a reported count, so the lower panel starts on day `length(delay)`. `n` is the number of reports, and the infection process is run over the delay's lead-in on top of it, so the two panels share a day axis once that is added.

```julia
lead = observation_lead_in(obs)
inf_days = 1:(n + lead)
obs_days = (lead + 1):(n + lead)

fig = Figure(; size = (760, 560))
ax1 = Axis(fig[1, 1]; ylabel = "Infections Iₜ", yscale = log10)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Reported cases", yscale = log10)
colours = (plain = :grey30, depleting = :purple, seeded = :teal)
labels = (
    plain = "renewal", depleting = "+ susceptible depletion",
    seeded = "+ importation",
)
for k in keys(sims)
    lines!(
        ax1, inf_days, sims[k].I_t; color = colours[k], linewidth = 2,
        label = labels[k]
    )
    scatter!(
        ax2, obs_days, max.(sims[k].generated_y_t, 1);
        color = colours[k], markersize = 7
    )
end
axislegend(ax1; position = :lt)
fig
```

![](xhrsrjs.png){width=760px height=560px}

The plain renewal grows exponentially without bound. Susceptible depletion turns that growth over, because as susceptibles are used up the effective reproduction number falls below one and incidence peaks and declines. Importation keeps seeding the epidemic instead of leaving it to grow from the initial incidence alone. That front-loads it, so it peaks earlier and higher and spends the susceptible pool sooner.

```julia
function summarise(sim)
    return (;
        peak_day = argmax(sim.I_t),
        peak = round(maximum(sim.I_t); digits = 1),
        final = round(last(sim.I_t); digits = 1),
    )
end
map(summarise, (depleting = sims.depleting, seeded = sims.seeded))
```

```ansi
(depleting = (peak_day = 41, peak = 25.0, final = 6.9), seeded = (peak_day = 24, peak = 44.7, final = 5.1))
```

Late incidence in the seeded run is therefore the lower of the two, its epidemic already past.

Importation also stops a process from dying out altogether. With $R_t = 0.8$ and no susceptible depletion the plain process decays away, while a seeded one levels off where importation and decay balance, at $\iota / (1 - R_t) = 10$ infections per day here.

```julia
function subcritical(modifiers...)
    return fix(
        as_turing_model(
            IDModel(
                Renewal(
                    gen_int, modifiers...; rt = FixedIntercept(log(0.8)),
                    initialisation = Normal()
                ),
                obs
            ),
            missing, n
        ),
        (init_incidence = log(50.0),)
    )()
end

sub_plain = subcritical()
sub_seeded = subcritical(ImportedCases(FixedIntercept(log(2.0))))

fig2 = Figure(; size = (760, 300))
ax3 = Axis(
    fig2[1, 1]; xlabel = "Day", ylabel = "Infections Iₜ",
    yscale = log10
)
lines!(
    ax3, inf_days, sub_plain.I_t; color = :grey30, linewidth = 2,
    label = "Rₜ = 0.8"
)
lines!(
    ax3, inf_days, sub_seeded.I_t; color = :teal, linewidth = 2,
    label = "Rₜ = 0.8 + importation"
)
axislegend(ax3; position = :rt)
fig2
```

![](ocsbzjp.png){width=760px height=300px}

## Fitting a model with modifiers

Modifiers are part of the model, so a model carrying them is fitted like any other. An [`ImportedCases`](/lib/public#ComposableTuringIDModels.ImportedCases) rate is a prior slot, so it is _estimated_ rather than assumed. Here it is a single unknown constant on the log scale, drawn once before the renewal recursion runs. We fit that model to the reported cases simulated above. The reproduction number is still held at its simulated value, so the importation rate is what is being learned. With $R_t$ free as well the two compete to explain the same growth and the fit is much less sharp. Every simulated report is conditioned on. The model runs the infection process over the delay's lead-in itself, so nothing is dropped from the head.

```julia
model = IDModel(
    renewal(
        SusceptibleDepletion(pop_size),
        ImportedCases(Normal(0.0, 1.0))
    ),
    obs
)
y_obs = sims.seeded.generated_y_t
chain = sample(
    as_turing_model(model, y_obs, n),
    NUTS(0.95; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 250, 2; progress = false
)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.05
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.2
```

The rate is namespaced by the modifier's position on the renewal step, so several modifiers carrying priors can never collide. Exponentiating the draws puts it back on the scale of infections per day, where the true value was two.

```julia
import_draws = exp.(vec(chain[@varname(modifier_2.import_rates)]))
(
    posterior = round.(quantile(import_draws, [0.05, 0.5, 0.95]), digits = 2),
    truth = 2.0,
)
```

```ansi
(posterior = [1.53, 1.95, 2.33], truth = 2.0)
```

The posterior predictive then tracks the simulated series. `y_t` is indexed on the reported series, which runs `1:n`. `obs_days` puts those reports back on the infection process's day axis for the plot.

```julia
pred = predict(as_turing_model(model, fill(missing, n), n), chain)
y_draws(i) = Float64.(vec(pred[@varname(y_t[i])]))
quantiles(i) = quantile(y_draws(i), [0.05, 0.5, 0.95])
bands = reduce(hcat, map(quantiles, 1:n))

fig3 = Figure(; size = (760, 300))
ax4 = Axis(
    fig3[1, 1]; xlabel = "Day", ylabel = "Reported cases",
    yscale = log10
)
band!(
    ax4, obs_days, max.(bands[1, :], 1), max.(bands[3, :], 1);
    color = (:teal, 0.25)
)
lines!(
    ax4, obs_days, max.(bands[2, :], 1); color = :teal, linewidth = 2,
    label = "posterior predictive"
)
scatter!(
    ax4, obs_days, max.(y_obs, 1); color = :black,
    markersize = 7, label = "simulated"
)
axislegend(ax4; position = :lt)
fig3
```

![](yeblalw.png){width=760px height=300px}

## Summary

Both extensions are one positional argument on [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal), and neither changes the observation model, the latent process, or the fitting code. Each draws whatever it does not know through the same seam every other component uses. The importation rate can therefore be a fixed constant, an unknown constant, or a time-varying process such as a [`RandomWalk`](/lib/public#ComposableTuringIDModels.RandomWalk). In every case the prior is on the log scale.
