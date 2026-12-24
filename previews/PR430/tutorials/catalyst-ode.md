# Declarative compartmental models with Catalyst

The [SIR tutorial](/tutorials/sir-ode#tutorial-sir) builds its dynamics from a hand-written vector field, and the package hand-writes that model's Jacobian too so the stiff/auto solver stays fast and stable. A hand-written Jacobian has to be re-derived, and kept in sync, for every new compartmental model.

[Catalyst.jl](https://github.com/SciML/Catalyst.jl) [[7](/reference/references#loman2023catalyst)] removes that step. You _declare_ a reaction network, and Catalyst together with [ModelingToolkit.jl](https://github.com/SciML/ModelingToolkit.jl) generate the ODE system **and a symbolic Jacobian** for you, kept consistent by construction.

The extension's [`CatalystODEParams`](/lib/public#ComposableTuringIDModels.CatalystODEParams) is **model-agnostic**. It takes _any_ Catalyst `ReactionSystem`, reads off its species and rate parameters symbolically, and asks only for a prior per species and per rate. The same type builds an SIR model, an SEIR model, or a network with a vaccinated class or a second strain. Only the reactions change. This page fits the SIR network to a real outbreak, then swaps in SEIR without touching the rest of the model to show the API is generic.

>
> The Catalyst path lives in an optional package extension. It loads only when you add and import `Catalyst` (and `ModelingToolkit`) alongside `ComposableTuringIDModels`, which keeps the heavy symbolic stack out of the default install. The hand-coded [`SIRParams`](/lib/public#ComposableTuringIDModels.SIRParams) / [`SEIRParams`](/lib/public#ComposableTuringIDModels.SEIRParams) remain the zero-latency default. The declarative path is opt-in for users building new or more complex compartmental models.
>

## Declaring and inspecting a network

We declare SIR as two reactions. Each reads like the transmission diagram, a rate constant then the species that react.

$$\begin{aligned}
S + I &\xrightarrow{\beta} 2I & &\text{infection (}I\text{ catalytic)} \\
I &\xrightarrow{\gamma} R & &\text{recovery}
\end{aligned}$$

Catalyst expands these into the SIR drift and generates its Jacobian symbolically, so there is no vector field or Jacobian to write or maintain.

```julia
using ComposableTuringIDModels, Catalyst, ModelingToolkit, OrdinaryDiffEq
using Distributions, Random, Turing, LogExpFunctions, ADTypes
using CSV, DataFrames
Random.seed!(1978)

sir = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end
```

Catalyst reads off the species and rate parameters we then attach priors to.

```julia
(species = species(sir), parameters = parameters(sir))
```

```ansi
(species = SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}[S(t), I(t), R(t)], parameters = SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}[β, γ])
```

## Building the parameter component

Loading `Catalyst` activates the extension that backs [`CatalystODEParams`](/lib/public#ComposableTuringIDModels.CatalystODEParams), though the type itself is a normal, exported `ComposableTuringIDModels` component. We hand it the network, a solver time span, and a prior per species and per rate, as symbolic-handle ⇒ spec pairs. A spec is either a `Distribution` (sampled, and named after its symbol in the chain, `β`, `γ`) or a plain number (a fixed value, not sampled, here the empty recovered class `R(0)`). The `(u0, p)` sampling contract is the same as the hand-coded parameter models, so it drops directly into an [`ODEProcess`](/lib/public#ComposableTuringIDModels.ODEProcess).

We fit the classic influenza outbreak in an English boarding school [[6](/reference/references#chatzilena2019contemporary)], taking the children confined to bed each day as a proxy for the infectious compartment.

```julia
N = 763          # children in the school

datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "influenza_england_1978_school.csv")
influenza = CSV.read(datapath, DataFrame)
y_obs = influenza.in_bed            # children confined to bed each day
ts = collect(1.0:length(y_obs))     # observation times (days)
n = length(y_obs)

sir_params = CatalystODEParams(sir;
    tspan = (0.0, ts[end]),
    u0_priors = [sir.S => 0.99, sir.I => Beta(2, 200), sir.R => 0.0],
    p_priors = [sir.β => LogNormal(-0.5, 0.5), sir.γ => Gamma(8, 0.03125)])
```

### A note on species ordering

Catalyst **sorts** the species and parameters when it builds the problem, so the internal layout is generally not the order you wrote the network in. We never rely on that order. The [`CatalystODEParams`](/lib/public#ComposableTuringIDModels.CatalystODEParams) samples into **symbolic** `symbol => value` maps that `remake` places by name, and the `sol2infs` link indexes the solution **symbolically** with the network's own handle, so it pulls the infectious compartment out by identity rather than by a hard-coded position.

```julia
sir_process = ODEProcess(
    params = sir_params,
    sol2infs = sol -> sol[sir.I, :],
    solver_options = Dict(:saveat => ts))
```

## Composing and fitting

From here nothing is Catalyst-specific. We scale the infectious proportion to expected counts with a population [`TransformObservationModel`](/lib/public#ComposableTuringIDModels.TransformObservationModel) and a [`PoissonError`](/lib/public#ComposableTuringIDModels.PoissonError), assemble with [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel), and fit.

```julia
observation = TransformObservationModel(PoissonError(), x -> softplus.(N .* x))
model = IDModel(sir_process, observation)
```

>
> The rest of these docs recommend Mooncake as the default AD backend, but the Catalyst ODE model samples under **ForwardDiff** today. The hand-coded ODE models sample under the reverse-mode backends once SciMLSensitivity.jl is loaded. The Catalyst extension does not yet, because it remakes the problem with symbolic parameter maps and indexes the solution symbolically, which the reverse backends cannot differentiate. We therefore pass `AutoForwardDiff()` to NUTS explicitly.
>

Each chain starts from a draw of the prior, because a chain started far from it can get stuck at a much worse fit.

```julia
posterior = as_turing_model(model, y_obs, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoForwardDiff()),
    MCMCThreads(), 250, 2;
    initial_params = fill(InitFromPrior(), 2), progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mVerbosity toggle: dt_epsilon
[33m[1m│ [22m[39m Initial timestep too small (near machine epsilon), using default: dt = 1.0e-6
[33m[1m└ [22m[39m[90m@ OrdinaryDiffEqCore ~/.julia/packages/OrdinaryDiffEqCore/qtqBu/src/initdt.jl:23[39m
```

## Prior versus posterior

Sampling the same model with [`Prior`](https://turinglang.org/) gives prior draws over the transmission and recovery rates. Overlaying them on the posterior with [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/) shows how sharply the boarding-school outbreak identifies the mechanistic rates.

```julia
using CairoMakie, PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(β), @varname(γ)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](blalwki.png){width=525px height=455px}

Both rates collapse from broad priors onto tight, correlated posteriors. $\beta$ and $\gamma$ trade off along the $R_0 = \beta/\gamma$ ridge that the 14 days of data constrain.

## Posterior trajectories

A compartmental model has no time-varying $R_t$, so the infection signal is the infectious proportion $I(t)$ solved from the ODE. `predict` on the model with `missing` observations draws new counts for each posterior sample, and `returned` gives the infections and the predicted counts for each.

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
blank = as_turing_model(model, missing, n)
draws = vec(returned(blank, predict(blank, chain)))

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Infectious proportion I(t)")
ci_ribbon!(ax1, ts, stack(d -> d.I_t, draws); color = :purple,
    label = "posterior median")
axislegend(ax1; position = :rt)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Children in bed")
ci_ribbon!(ax2, ts, stack(d -> d.generated_y_t, draws); color = :teal,
    label = "posterior predictive")
scatter!(ax2, ts, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax2; position = :rt)
fig
```

![](sprmrjb.png){width=760px height=620px}

The declarative SIR dynamics, scaled by the population and Poisson observation model, reproduce the boarding-school outbreak.

## The same API on a different network

The payoff of the generic path is that a different compartmental model is a different reaction network passed to the _same_ [`CatalystODEParams`](/lib/public#ComposableTuringIDModels.CatalystODEParams). We add an exposed class $E$ to make SEIR, read it the same way, and fit it with no change to the observation model or the composition.

$$\begin{aligned}
S + I &\xrightarrow{\beta} E + I & &\text{infection} \\
E &\xrightarrow{\alpha} I & &\text{incubation} \\
I &\xrightarrow{\gamma} R & &\text{recovery}
\end{aligned}$$

```julia
seir = @reaction_network begin
    β, S + I --> E + I
    α, E --> I
    γ, I --> R
end
(species = species(seir), parameters = parameters(seir))
```

```ansi
(species = SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}[S(t), I(t), E(t), R(t)], parameters = SymbolicUtils.BasicSymbolicImpl.var"typeof(BasicSymbolicImpl)"{SymbolicUtils.SymReal}[β, α, γ])
```

The network now has four species and three rates, and Catalyst regenerates the drift and Jacobian for us. We attach a prior per species and per rate exactly as before, index the same infectious compartment symbolically, and reuse the same observation model.

```julia
seir_params = CatalystODEParams(seir;
    tspan = (0.0, ts[end]),
    u0_priors = [seir.S => 0.99, seir.E => Beta(2, 200),
        seir.I => Beta(2, 200), seir.R => 0.0],
    p_priors = [seir.β => LogNormal(-0.5, 0.4),
        seir.α => Gamma(8, 0.05), seir.γ => Gamma(8, 0.03125)])

seir_model = IDModel(
    ODEProcess(params = seir_params, sol2infs = sol -> sol[seir.I, :],
        solver_options = Dict(:saveat => ts)),
    observation)

seir_chain = sample(
    as_turing_model(seir_model, y_obs, n),
    NUTS(0.95; adtype = AutoForwardDiff()),
    MCMCThreads(), 200, 2;
    initial_params = fill(InitFromPrior(), 2), progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
```

```julia
seir_blank = as_turing_model(seir_model, missing, n)
seir_draws = vec(returned(seir_blank, predict(seir_blank, seir_chain)))

fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Children in bed")
ci_ribbon!(ax, ts, stack(d -> d.generated_y_t, seir_draws); color = :teal,
    label = "SEIR posterior predictive")
scatter!(ax, ts, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax; position = :rt)
fig
```

![](mzsceuv.png){width=760px height=300px}

Adding a fourth compartment, a vaccinated class, or a second strain is a matter of writing a different reaction network and passing it to the same type, and the vector field and Jacobian follow automatically. The Catalyst extension trades a one-off symbolic-compilation cost and a heavier dependency tree for declarative, model-agnostic dynamics.

## References
1. A. Chatzilena, E. van Leeuwen, O. Ratmann, M. Baguelin and N. Demiris. _Contemporary statistical inference for infectious disease models              using Stan_. [Epidemics **29**, 100367](https://doi.org/10.1016/j.epidem.2019.100367) (2019).

2. T. E. Loman, Y. Ma, V. Ilin, S. Gowda, N. Korsbo, N. Yewale, C. Rackauckas and S. A. Isaacson. _Catalyst: Fast and flexible modeling of reaction networks_. [PLoS Computational Biology **19**, e1011530](https://doi.org/10.1371/journal.pcbi.1011530) (2023).
