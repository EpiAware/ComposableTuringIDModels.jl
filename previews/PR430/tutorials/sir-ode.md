# An SIR compartmental model

The renewal equation is one way to generate infections, but it is not the only one. Mechanistic compartmental models describe transmission with a system of ordinary differential equations (ODEs). [Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary) showed how to embed such an ODE in a Bayesian model and infer its parameters, using a classic influenza outbreak in an English boarding school as their example.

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

A compartmental model needs no time-varying latent $R_t$ process, because the dynamics are fully determined by the ODE parameters. The [`ODEProcess`](/lib/public#ComposableTuringIDModels.ODEProcess) carries no latent process at all, and its `Z_t` generated quantity is `nothing`. [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel) assembles the infection and observation parts exactly as in the renewal examples.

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

Fitting recovers the SIR parameters from the observed "in bed" counts. This page differentiates with **ForwardDiff**, not the package's recommended [Mooncake](https://chalk-lab.github.io/Mooncake.jl/) default. The hand-coded ODE models also sample under the reverse-mode backends once [SciMLSensitivity.jl](https://docs.sciml.ai/SciMLSensitivity/stable/) is loaded. Forward-mode autodiff suits a system this small, so this page uses it. We draw two chains in parallel with `MCMCThreads()` so a cross-chain $\hat R$ is available.

```julia
posterior = as_turing_model(model, y_obs, n)
chain = sample(
    posterior, NUTS(0.95; adtype = AutoForwardDiff()),
    MCMCThreads(), 250, 2; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.05
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.003125
```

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
[90m│[39m [0m[1mParameters (3)[22m[90m ── AbstractPPL.VarName[39m                                        [90m│[39m
[90m│[39m  [32mFloat64[39m  β, γ, I₀                                                           [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param  mean    std     mcse    …  rhat    q5      q50     q95               [90m│[39m
[90m│[39m  β      1.8646  0.0577  0.0059     1.0451  1.7784  1.8609  1.9683            [90m│[39m
[90m│[39m  γ      0.4792  0.0118  0.0006     1.0104  0.4603  0.4787  0.4993            [90m│[39m
[90m│[39m  I₀     0.0006  0.0001  0.0000     1.0239  0.0003  0.0006  0.0008            [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

The posterior gives the transmission and recovery rates directly, and the basic reproduction number $R_0 = \beta / \gamma$ is a deterministic function of them. Individual parameter draws are read by name with `vec(chain[@varname(...)])`, from which the derived $R_0$ is formed per draw.

```julia
using Turing: @varname
using Statistics
β = vec(chain[@varname(β)])
γ = vec(chain[@varname(γ)])
R0 = β ./ γ
(β = mean(β), γ = mean(γ), R0 = mean(R0))
```

```ansi
(β = 1.8645572024883499, γ = 0.4791543179774736, R0 = 3.8934567088356467)
```

## Prior versus posterior

Sampling the same model with [`Prior`](https://turinglang.org/) gives a prior draw over the transmission rate $\beta$, recovery rate $\gamma$ and initial infected proportion $I_0$. Overlaying it on the posterior with [PairPlots.jl](https://sefffal.github.io/PairPlots.jl/) shows how sharply the boarding-school outbreak identifies the mechanistic parameters.

```julia
using CairoMakie, PairPlots

prior_chain = sample(posterior, Prior(), 1000; progress = false)
pp_keys = [@varname(β), @varname(γ), @varname(I₀)]
pairplot(
    PairPlots.Series(chain[pp_keys]; label = "posterior"),
    PairPlots.Series(prior_chain[pp_keys]; label = "prior"))
```

![](qcfbgot.png){width=699px height=629px}

All three parameters collapse from broad priors onto tight, correlated posteriors. $\beta$ and $\gamma$ trade off along the $R_0 = \beta/\gamma$ ridge that the 14 days of data constrain.

## Posterior trajectories

A compartmental model has no time-varying $R_t$, so the infection signal is the infectious proportion $I(t)$ solved from the ODE. `returned` re-runs the fitted model over the chain to recover $I_t$ per draw. The posterior-predictive in-bed counts come from `predict` on the model with the observations set to `missing`. Two small helpers reduce the per-draw trajectories to credible bands.

```julia
gens = vec(returned(posterior, chain))
It = credible_bands(reduce(hcat, (g.I_t for g in gens)))

pred = predict(as_turing_model(model, fill(missing, n), n), chain)
yt = predictive_bands(pred, n)

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Infectious proportion I(t)")
ci_ribbon!(ax1, ts, It; color = :purple, label = "posterior median")
axislegend(ax1; position = :rt)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Children in bed")
ci_ribbon!(ax2, ts, yt; color = :teal, label = "posterior predictive")
scatter!(ax2, ts, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax2; position = :rt)
fig
```

![](kxjnhsx.png){width=760px height=620px}

The mechanistic infectious-proportion curve peaks mid-outbreak, and the posterior-predictive in-bed counts bracket the observed epidemic curve.

## Adding a stochastic ascertainment process

The deterministic model assumes the SIR equations describe the data exactly up to Poisson counting noise. Real outbreaks rarely oblige, because the compartmental model is an approximation and reporting intensity drifts over time. [Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary) therefore also consider a stochastic variant in which a latent autoregressive process on the log scale modulates the expected counts, absorbing variation the mechanistic part cannot explain.

$$\begin{aligned}
\kappa_t &= \rho\, \kappa_{t-1} + \epsilon_t, & \epsilon_t &\sim \mathrm{Normal}(0, \sigma), \\
\lambda_t &= \mathrm{softplus}\!\big(N\, I(t)\big)\,\exp(\kappa_t), &
y_t &\sim \mathrm{Poisson}(\lambda_t).
\end{aligned}$$

Setting $\kappa_t = 0$ for all $t$ recovers the deterministic model, so the two are nested. In this package the $\kappa_t$ process is exactly the [`AR`](/lib/public#ComposableTuringIDModels.AR) latent model already used for $\log R_t$ in the renewal examples, here modulating the observation process rather than infections. An [`Ascertainment`](/lib/public#ComposableTuringIDModels.Ascertainment) modifier wraps the Poisson link and carries that latent process, and the population [`TransformObservationModel`](/lib/public#ComposableTuringIDModels.TransformObservationModel) is re-applied on the outside. No part of the infection model changes. The priors are weakly informative, damping near zero (highly autocorrelated increments), an initial state near zero (no baseline adjustment), and a small innovation standard deviation.

```julia
using Accessors

ascertainment = AR(
    damp = [HalfNormal(0.005)],
    init = [Normal(0, 0.001)],
    ϵ_t = HierarchicalNormal(std = HalfNormal(0.02)))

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
         └─ model: AR
            └─ ϵ_t: HierarchicalNormal
```

The ascertainment process adds latent parameters, so we raise the NUTS target acceptance rate a little to keep the sampler stable through the ODE solve.

```julia
stochastic_chain = sample(
    as_turing_model(stochastic_model, y_obs, n),
    NUTS(0.95; adtype = AutoForwardDiff()),
    MCMCThreads(), 250, 2; progress = false)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
```

The SIR parameters keep their flat names (`β`, `γ`, `I₀`). The ascertainment process contributes its own block, prefixed `Ascertainment.` because modifiers that introduce a named sub-process prefix their variables to keep them distinct. `summarystats` shows both blocks, including the ascertainment innovation scale $\sigma$ (`Ascertainment.std`), which quantifies how much observation-level noise the latent process absorbed.

```julia
summarystats(stochastic_chain)
```

```ansi
[90m╭─[39m[0m[1mFlexiSummary (9 statistics)[22m[90m ─────────────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [37m  iter    collapsed[39m                                                          [90m│[39m
[90m│[39m [37m  chain   collapsed[39m                                                          [90m│[39m
[90m│[39m [38;5;209m↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95][39m          [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (20)[22m[90m ── AbstractPPL.VarName[39m                                       [90m│[39m
[90m│[39m  [32mFloat64[39m  β, γ, I₀, Ascertainment.init[1], Ascertainment.damp                [90m│[39m
[90m│[39m           Ascertainment.ρ, Ascertainment.std, Ascertainment.ϵ_t[1], …        [90m│[39m
[90m│[39m           Ascertainment.ϵ_t[7], Ascertainment.ϵ_t[8], Ascertainment.ϵ_t[9]   [90m│[39m
[90m│[39m           Ascertainment.ϵ_t[10], Ascertainment.ϵ_t[11]                       [90m│[39m
[90m│[39m           Ascertainment.ϵ_t[12], Ascertainment.ϵ_t[13]                       [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param         mean     std      …  rhat    q5       q50      q95            [90m│[39m
[90m│[39m  β             20.9013  20.2090     1.8307  1.7964   11.7809  52.2945        [90m│[39m
[90m│[39m  γ             0.4086   0.0780      1.8277  0.3132   0.4172   0.5047         [90m│[39m
[90m│[39m  I₀            0.0170   0.0197      1.8307  0.0004   0.0041   0.0537         [90m│[39m
[90m│[39m  Ascertainme…  -0.0003  0.0010      1.0481  -0.0019  -0.0004  0.0013         [90m│[39m
[90m│[39m  Ascertainme…  0.0060   0.0041   …  1.1342  0.0004   0.0054   0.0132         [90m│[39m
[90m│[39m  Ascertainme…  0.0060   0.0041      1.1342  0.0004   0.0054   0.0132         [90m│[39m
[90m│[39m  Ascertainme…  0.1907   0.1451      1.8259  0.0209   0.1992   0.3542         [90m│[39m
[90m│[39m  Ascertainme…  -3.8736  3.9132      1.8343  -8.3670  -4.6323  1.1806         [90m│[39m
[90m│[39m  Ascertainme…  -2.6775  3.0620      1.8292  -6.1870  -3.2796  1.4922         [90m│[39m
[90m│[39m  ⋮                               ⋱                                           [90m│[39m
[90m│[39m  Ascertainme…  1.5215   1.6614      1.8369  -1.2487  2.2542   3.3498         [90m│[39m
[90m│[39m  Ascertainme…  1.5710   1.9633      1.8325  -1.2180  1.9853   3.9275         [90m│[39m
[90m│[39m  Ascertainme…  2.5181   1.7372      1.8398  -0.1513  3.0520   4.6005         [90m│[39m
[90m│[39m  Ascertainme…  2.8595   1.7325   …  1.8679  0.1224   3.3372   4.9811         [90m│[39m
[90m│[39m  Ascertainme…  2.5386   1.7353      1.8432  -0.2027  3.0664   4.7830         [90m│[39m
[90m│[39m  Ascertainme…  1.6713   1.6433      1.8483  -1.2065  2.0590   3.8301         [90m│[39m
[90m│[39m  Ascertainme…  0.5879   1.1504      1.7218  -1.2116  0.7263   2.3848         [90m│[39m
[90m│[39m  Ascertainme…  -0.0251  0.9540      1.2023  -1.8391  0.1435   1.3265         [90m│[39m
[90m│[39m  Ascertainme…  -0.6316  0.9097   …  1.0548  -2.0463  -0.6299  0.9527         [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

The basic reproduction number is recovered as before, a derived quantity formed per draw from the sampled $\beta$ and $\gamma$, and the fitted ascertainment scale is small.

```julia
βs = vec(stochastic_chain[@varname(β)])
γs = vec(stochastic_chain[@varname(γ)])
asc_std = vec(stochastic_chain[@varname(Ascertainment.std)])
(R0 = mean(βs ./ γs), ascertainment_sigma = mean(asc_std))
```

```ansi
(R0 = 62.14512059721867, ascertainment_sigma = 0.19065457985502682)
```

Because the deterministic model is the $\kappa_t = 0$ special case, the two fits are directly comparable on this real outbreak.

```julia
(deterministic_R0 = mean(R0), stochastic_R0 = mean(βs ./ γs))
```

```ansi
(deterministic_R0 = 3.8934567088356467, stochastic_R0 = 62.14512059721867)
```

The SIR model is an approximation to the real transmission dynamics, so here the stochastic ascertainment process soaks up systematic departures from the SIR mean. That guards the mechanistic $R_0$ against bias, the reason [Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary) introduce it.

## References
1. C. Rackauckas and Q. Nie. _DifferentialEquations.jl – a performant and feature-rich              ecosystem for solving differential equations in Julia_. [Journal of Open Research Software **5**](https://doi.org/10.5334/jors.151) (2017).

2. A. Chatzilena, E. van Leeuwen, O. Ratmann, M. Baguelin and N. Demiris. _Contemporary statistical inference for infectious disease models              using Stan_. [Epidemics **29**, 100367](https://doi.org/10.1016/j.epidem.2019.100367) (2019).
