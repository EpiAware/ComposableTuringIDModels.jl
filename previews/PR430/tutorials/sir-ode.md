# An SIR compartmental model

The renewal equation is one way to generate infections, but it is not the only one. Mechanistic compartmental models describe transmission with a system of ordinary differential equations (ODEs). Work by [Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary) showed how to embed such an ODE in a Bayesian model and infer its parameters, using a classic influenza outbreak in an English boarding school as their example.

This tutorial swaps the renewal infection process for an [`ODEProcess`](/lib/public#ComposableTuringIDModels.ODEProcess) built from [`SIRParams`](/lib/public#ComposableTuringIDModels.SIRParams), keeping the same composable observation machinery. Infections come from solving the SIR equations with the [SciML](https://sciml.ai) stack [[5](/reference/references#rackauckas2017differentialequations)] rather than from a bespoke solver.

## The model

$$\begin{aligned}
\frac{dS}{dt} &= -\beta S I, &
\frac{dI}{dt} &= \beta S I - \gamma I, &
\frac{dR}{dt} &= \gamma I, \\
R_0 &= \beta / \gamma, &
\lambda_t &= \mathrm{softplus}\!\big(N\, I(t)\big), &
y_t &\sim \mathrm{Poisson}(\lambda_t).
\end{aligned}$$

$S$, $I$, $R$ are population proportions. $\beta$ is the transmission rate, $\gamma$ the recovery rate, and $N$ the population size. The softplus link smoothly scales the infected proportion to expected counts while staying positive even if the solver returns a small negative value near zero.

## The infection process

[`SIRParams`](/lib/public#ComposableTuringIDModels.SIRParams) declares priors for the transmission rate, recovery rate, and initial infected proportion, over a solver time span. We use weakly informative priors that keep the basic reproduction number $R_0 = \beta/\gamma$ in a plausible range for influenza and bounded away from the $\gamma \to 0$ ($R_0 \to \infty$) singularity.

```julia
using ComposableTuringIDModels, Distributions, Random, Turing, LogExpFunctions
using ComposableTimeSeries: AR
using ADTypes: AutoForwardDiff
using CSV, DataFrames
Random.seed!(1978)

N = 763          # children in the school

datapath = joinpath(pkgdir(ComposableTuringIDModels),
    "docs", "src", "tutorials", "data", "influenza_england_1978_school.csv")
influenza = CSV.read(datapath, DataFrame)
y_obs = influenza.in_bed            # children confined to bed each day
ts = collect(1.0:length(y_obs))     # observation times (days)
n = length(y_obs)

using CairoMakie, Statistics
fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "Day", ylabel = "Children in bed")
scatter!(ax, ts, y_obs; color = :black)
fig
```

![](xywuoip.png){width=760px height=300px}

```julia
sir_params = SIRParams(
    tspan = (0.0, ts[end]),
    infectiousness = LogNormal(-0.5, 0.5),
    recovery_rate = Gamma(8, 0.03125),
    initial_prop_infected = Beta(2, 200))
```

[Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary) fit this to a 1978 influenza outbreak in an English boarding school, taking the number of children "in bed" each day as a proxy for the infected compartment. Of the 763 children, 512 fell ill over 14 days.

[`ODEProcess`](/lib/public#ComposableTuringIDModels.ODEProcess) composes those parameters with a solver and a `sol2infs` link that pulls the infected compartment out of the ODE solution. This is the standard SciML pattern, a problem definition composed with a solution method, specialised to probabilistically sampled parameters. The default solver switches between explicit and implicit methods, which keeps the solve stable when the sampler proposes stiff parameter values.

```julia
# Pull the infected compartment from the ODE solution. A solve that fails under
# an extreme sampler proposal returns fewer than `n` saved points; map that to a
# series the observation likelihood rejects, so the sampler steps away rather
# than erroring on the shortened series.
function infected(sol)
    infs = sol[2, :]
    length(infs) == n ? infs : fill(eltype(infs)(Inf), n)
end

sir_process = ODEProcess(
    params = sir_params,
    sol2infs = infected,
    solver_options = Dict(:saveat => ts))
```

## The observation model

The ODE returns the infected proportion $I(t)$. We scale it to counts with the population size and a softplus transform using [`TransformObservationModel`](/lib/public#ComposableTuringIDModels.TransformObservationModel), then link to data with a [`PoissonError`](/lib/public#ComposableTuringIDModels.PoissonError).

```julia
observation = TransformObservationModel(PoissonError(), x -> softplus.(N .* x))
```

A compartmental model needs no time-varying latent $R_t$ process, because the dynamics are fully determined by the ODE parameters. The [`ODEProcess`](/lib/public#ComposableTuringIDModels.ODEProcess) carries no latent process at all, and its `Z_t` generated quantity is `nothing`. The [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel) assembles the infection and observation parts exactly as in the renewal examples.

```julia
model = IDModel(sir_process, observation)
```

```ansi
IDModel
├─ infection: ODEProcess
│  └─ params: SIRParams
└─ observation: TransformObservationModel
   └─ model: PoissonError
```

## Fit

Fitting recovers the SIR parameters from the observed "in bed" counts. This page differentiates with **ForwardDiff**, not the package's recommended [Mooncake](https://chalk-lab.github.io/Mooncake.jl/) default. The hand-coded ODE models also sample under the reverse-mode backends once [SciMLSensitivity.jl](https://docs.sciml.ai/SciMLSensitivity/stable/) is loaded. Forward-mode autodiff suits a system this small, so this page uses it. We draw two chains in parallel with `MCMCThreads()` so a cross-chain $\hat R$ is available. Each chain starts from a draw of the prior, because a chain started far from it can get stuck at a much worse fit.

```julia
posterior = as_turing_model(model, y_obs, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoForwardDiff()),
    MCMCThreads(), 250, 2;
    initial_params = fill(InitFromPrior(), 2), progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.025
```

The posterior gives the transmission and recovery rates directly, and the basic reproduction number $R_0 = \beta / \gamma$ is a deterministic function of them. The outbreak was explosive: each case infected several others early on.

```julia
R0 = vec(chain[@varname(β)]) ./ vec(chain[@varname(γ)])

fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "R₀", ylabel = "Density")
density!(ax, R0; color = (:purple, 0.4))
fig
```

![](uuifqdp.png){width=760px height=300px}

## Prior versus posterior

Sampling the same model with [`Prior`](https://turinglang.org/) gives a prior draw over the transmission rate $\beta$, recovery rate $\gamma$ and initial infected proportion $I_0$. Overlaying it on the posterior with [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/) shows how sharply the boarding-school outbreak identifies the mechanistic parameters.

```julia
using PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(β), @varname(γ), @varname(I₀)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](uomlmfa.png){width=699px height=628px}

All three parameters collapse from broad priors onto tight, correlated posteriors. $\beta$ and $\gamma$ trade off along the $R_0 = \beta/\gamma$ ridge that the 14 days of data constrain.

## Posterior trajectories

A compartmental model has no time-varying $R_t$, so the infection signal is the infectious proportion $I(t)$ solved from the ODE. `predict` on the model with `missing` observations draws new counts for each posterior sample, and `returned` gives the infections and the predicted counts for each.

One helper draws the posterior median with 50% and 95% bands from a `time × draws` matrix.

```julia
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

![](rsbdmzz.png){width=760px height=620px}

The mechanistic infectious-proportion curve peaks mid-outbreak, and the posterior-predictive in-bed counts bracket the observed epidemic curve.

## Adding a stochastic ascertainment process

The deterministic model assumes the SIR equations describe the data exactly up to Poisson counting noise. Real outbreaks rarely oblige, because the compartmental model is an approximation and reporting intensity drifts over time. Work by [Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary) therefore also consider a stochastic variant in which a latent autoregressive process on the log scale modulates the expected counts, absorbing variation the mechanistic part cannot explain.

$$\begin{aligned}
\kappa_t &= \rho\, \kappa_{t-1} + \epsilon_t, & \epsilon_t &\sim \mathrm{Normal}(0, \sigma), \\
\lambda_t &= \mathrm{softplus}\!\big(N\, I(t)\big)\,\exp(\kappa_t), &
y_t &\sim \mathrm{Poisson}(\lambda_t).
\end{aligned}$$

Setting $\kappa_t = 0$ for all $t$ recovers the deterministic model, so the two are nested. In this package the $\kappa_t$ process is the same autoregression already used for $\log R_t$ in the renewal examples, here modulating the observation process rather than infections. An [`Ascertainment`](/lib/public#ComposableTuringIDModels.Ascertainment) modifier wraps the Poisson link and carries that latent process, and the population [`TransformObservationModel`](/lib/public#ComposableTuringIDModels.TransformObservationModel) is re-applied on the outside. No part of the infection model changes. The priors are weakly informative, damping near zero (each day's adjustment is almost independent of the day before), an initial state near zero (no baseline adjustment), and a small innovation standard deviation.

```julia
using Accessors

ascertainment = LatentSeries(
    AR(1); φ = [truncated(Normal(0, 0.00627), 0, 1)],
    init = [Normal(0, 0.001)],
    ϵ_t = HierarchicalNormal(std = truncated(Normal(0, 0.0251); lower = 0)))

stochastic_obs = TransformObservationModel(
    Ascertainment(model = PoissonError(), latent_model = ascertainment),
    x -> softplus.(N .* x))

stochastic_model = @set model.observation_model = stochastic_obs
```

```ansi
IDModel
├─ infection: ODEProcess
│  └─ params: SIRParams
└─ observation: TransformObservationModel
   └─ model: Ascertainment
      ├─ model: PoissonError
      └─ latent: PrefixLatentModel
         └─ model: LatentSeries(AR)
            └─ ϵ_t: HierarchicalNormal
```

The ascertainment process adds latent parameters, so we raise the NUTS target acceptance rate a little to keep the sampler stable through the ODE solve.

```julia
stochastic_chain = sample(
    as_turing_model(stochastic_model, y_obs, n),
    NUTS(0.95; adtype = AutoForwardDiff()),
    MCMCThreads(), 250, 2;
    initial_params = fill(InitFromPrior(), 2), progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00078125
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
```

The SIR parameters keep their flat names (`β`, `γ`, `I₀`). The ascertainment process contributes its own block, prefixed `Ascertainment.` because modifiers that introduce a named sub-process prefix their variables to keep them distinct.

Setting $\kappa_t = 0$ gives the deterministic model, so the two estimates of $R_0$ can be compared directly.

```julia
R0_stochastic = vec(stochastic_chain[@varname(β)]) ./
    vec(stochastic_chain[@varname(γ)])

fig = Figure(; size = (760, 300))
ax = Axis(fig[1, 1]; xlabel = "R₀", ylabel = "Density")
density!(ax, R0; color = (:purple, 0.4), label = "deterministic")
density!(ax, R0_stochastic; color = (:teal, 0.4), label = "stochastic")
axislegend(ax)
fig
```

![](uvwgmlg.png){width=760px height=300px}

The two estimates agree here, so allowing for drift in reporting changes little for this outbreak.

## References
1. C. Rackauckas and Q. Nie. _DifferentialEquations.jl – a performant and feature-rich              ecosystem for solving differential equations in Julia_. [Journal of Open Research Software **5**](https://doi.org/10.5334/jors.151) (2017).

2. A. Chatzilena, E. van Leeuwen, O. Ratmann, M. Baguelin and N. Demiris. _Contemporary statistical inference for infectious disease models              using Stan_. [Epidemics **29**, 100367](https://doi.org/10.1016/j.epidem.2019.100367) (2019).
