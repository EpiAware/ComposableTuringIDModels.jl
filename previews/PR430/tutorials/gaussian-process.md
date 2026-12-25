# A Gaussian-process latent process

Any latent process that implements `as_turing_model(model, n)` and returns a length-`n` path can drive an infection model. A Gaussian process (GP) is a prior over functions, so it lets the data pick the shape of a smoothly varying quantity such as $\log R_t$ subject only to the smoothness the kernel implies. Reach for one when the roughness of the path should be learned rather than fixed in advance. An autoregression or a random walk in a [`LatentSeries`](/lib/public#ComposableTuringIDModels.LatentSeries) is cheaper and usually enough for local smoothing.

The package ships two GP latent models built on the same kernels.
- [`ExactGP`](/lib/public#ComposableTuringIDModels.ExactGP) forms the full $n \times n$ covariance and factorises it. It is accurate but $O(n^3)$ per log-density evaluation, so use it on short series and as the accuracy reference.

- [`HilbertSpaceGP`](/lib/public#ComposableTuringIDModels.HilbertSpaceGP) is the basis-function approximation of [Riutort-Mayol _et al._ [8]](/reference/references#riutortmayol2023practical), building on [[10](/reference/references#solin2020hilbert)]. A fixed basis makes each evaluation an $n \times m$ matrix-vector product, so use it for anything longer.

## Two GP latent models

Both are latent models in their own right, so giving one a series length returns a draw from its prior like any other component.

```julia
using ComposableTuringIDModels, Distributions, Random
using ComposableTuringIDModels: Renewal
using ComposableTuringIDModels: kernel_matrix, SqExponentialKernel
Random.seed!(202)

length_scale = truncated(Normal(0, 14); lower = 1)
hsgp = HilbertSpaceGP(; length_scale)
exact = ExactGP(; length_scale)

using CairoMakie
fig = Figure(; size = (760, 300))
for (i, (title, gp)) in enumerate((
    "HilbertSpaceGP" => hsgp, "ExactGP" => exact))
    ax = Axis(fig[1, i]; title, xlabel = "Day")
    for _ in 1:10
        lines!(ax, as_turing_model(gp, 60)(); color = (:purple, 0.5))
    end
end
fig
```

![](xwedxtm.png){width=760px height=300px}

Both sample a length scale $\ell$ and a marginal standard deviation $\sigma$. The length scale is in time steps, days here, and is about how long the path takes to change direction. It has no default, because it depends on the setting. This prior expects $R_t$ to change over one to three weeks, as behaviour and control measures do, and rules out changes from one day to the next. [`HilbertSpaceGP`](/lib/public#ComposableTuringIDModels.HilbertSpaceGP) then draws $m$ standard-normal basis weights $\beta$, and [`ExactGP`](/lib/public#ComposableTuringIDModels.ExactGP) draws $n$ weights $z$ that it pushes through the Cholesky factor of the full covariance. Both are non-centred parameterisations, which NUTS handles well.

The basis depends on no parameter, so only the matrix-vector product is differentiated. The exact GP rebuilds and differentiates its covariance and Cholesky factor on every evaluation, which is why it is slower.

## Kernels and accuracy

A kernel enters [`ExactGP`](/lib/public#ComposableTuringIDModels.ExactGP) through its Gram matrix and [`HilbertSpaceGP`](/lib/public#ComposableTuringIDModels.HilbertSpaceGP) only through its spectral density, so either model takes `SqExponentialKernel` (the default), `Matern32Kernel` or `Matern52Kernel`, in order from smoothest paths to roughest.

How close the approximation is to the kernel depends on the length scale and on `m`. The model is linear in its basis weights, so unit weights trace out that map and give the covariance it implies, which can be compared with the kernel's own.

```julia
using LinearAlgebra
using Turing: fix

function covariance_error(ℓ, m; n = 40)
    K_true = kernel_matrix(SqExponentialKernel(), 1:n, ℓ)
    basis = as_turing_model(HilbertSpaceGP(; length_scale, m), n)
    paths = stack(β -> fix(basis, (ℓ = ℓ, σ = 1.0, β = β))(),
        eachcol(Matrix(1.0I, m, m)))
    return norm(paths * paths' - K_true) / norm(K_true)
end

ℓs = 1:0.25:15
fig = Figure(; size = (760, 320))
ax = Axis(fig[1, 1]; xlabel = "Length scale ℓ (days)",
    ylabel = "Relative covariance error", yscale = log10)
for (m, color) in zip((10, 20, 60), (:teal, :purple, :darkorange))
    lines!(ax, ℓs, covariance_error.(ℓs, m); color, linewidth = 2,
        label = "m = $m")
end
axislegend(ax; position = :rt)
fig
```

![](wbcfgya.png){width=760px height=320px}

A short length scale needs more basis functions, because the basis cannot resolve wiggles finer than $2L/m$. A long one feels the $[-L, L]$ boundary and needs a wider `c`, which more basis functions do not fix. A series of 40 days with a length scale below 3 days wants more than the default 20 functions.

## Simulate from an exact GP

Handing a GP to a [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) as its `rt` process makes it the reproduction number. The generation interval is a $\mathrm{Gamma}(6.5, 0.62)$ serial interval discretised by [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal), and reported cases are overdispersed counts from [`NegativeBinomialError`](/lib/public#ComposableTuringIDModels.NegativeBinomialError).

Passing `missing` observations makes the composed model a prior simulator, `fix` pins the GP hyperparameters to a known length scale, and one seeded draw gives the data. The returned quantities include the reported cases `generated_y_t` and the reproduction number `Rt`. Seeding at around fifty infections keeps the early counts informative about $R_t$. From a handful, both fits would sit on the prior for the first fortnight and the comparison would measure the seed size.

```julia
si = Gamma(6.5, 0.62)
obs = NegativeBinomialError(
    cluster_factor = truncated(Normal(0, 0.125); lower = 0))
n = 50

id_model(latent) = IDModel(Renewal(; generation_time = si, rt = latent,
        initialisation = Normal(log(50), 0.1)), obs)

Random.seed!(10)
sim = fix(as_turing_model(id_model(exact), fill(missing, n), n),
    (ℓ = 11.0, σ = 0.55))()
y_obs = sim.generated_y_t

fig_sim = Figure(; size = (760, 480))
ax_rt = Axis(fig_sim[1, 1]; ylabel = "Reproduction number Rₜ")
lines!(ax_rt, 1:n, sim.Rt; color = :black, linewidth = 2,
    label = "simulated truth")
hlines!(ax_rt, [1.0]; color = :grey, linestyle = :dash)
axislegend(ax_rt; position = :lb)
ax_y = Axis(fig_sim[2, 1]; xlabel = "Day", ylabel = "Reported cases")
scatter!(ax_y, 1:n, y_obs; color = :black, markersize = 7,
    label = "simulated observations")
axislegend(ax_y; position = :lt)
fig_sim
```

![](xpodimj.png){width=760px height=480px}

## Fit both GPs and compare

Conditioning on the counts and sampling with NUTS recovers the posterior, differentiated with [Mooncake](https://chalk-lab.github.io/Mooncake.jl/), the recommended backend for this package. The exact GP is fitted to the first 40 days only, because its cost grows with the cube of the series length.

```julia
using Turing, Mooncake, Statistics
using ADTypes: AutoMooncake

function fit_gp(latent, n_fit)
    posterior = as_turing_model(id_model(latent), y_obs[1:n_fit], n_fit)
    return sample(posterior,
        NUTS(0.9; adtype = AutoMooncake(; config = nothing)),
        MCMCThreads(), 200, 2;
        initial_params = fill(InitFromPrior(), 2), progress = false)
end

Random.seed!(1)
n_exact = 40
hsgp_chain = fit_gp(hsgp, n)
exact_chain = fit_gp(exact, n_exact)
```

```ansi
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.0015625
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 7 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 8 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 15 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[36m[1m┌ [22m[39m[36m[1mInfo: [22m[39mFound initial step size
[36m[1m└ [22m[39m  ϵ = 0.00625
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 11 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 7 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
[33m[1m┌ [22m[39m[33m[1mWarning: [22m[39mThere were 18 divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`.
[33m[1m└ [22m[39m[90m@ Turing.Inference ~/.julia/packages/Turing/8gsLv/src/mcmc/hmc.jl:515[39m
```

## Posterior trajectories

`predict` on the model with `missing` observations draws new counts for each posterior sample, and `returned` gives `Rt` and the predicted counts for each.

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
function posterior_draws(latent, chain, n)
    blank = as_turing_model(id_model(latent), missing, n)
    return vec(returned(blank, predict(blank, chain)))
end
hsgp_draws = posterior_draws(hsgp, hsgp_chain, n)
exact_draws = posterior_draws(exact, exact_chain, n_exact)

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
ci_ribbon!(ax1, 1:n, stack(d -> d.Rt, hsgp_draws); color = :teal,
    label = "HilbertSpaceGP")
ci_ribbon!(ax1, 1:n_exact, stack(d -> d.Rt, exact_draws); color = :purple,
    label = "ExactGP (first $n_exact days)")
lines!(ax1, 1:n, sim.Rt; color = :black, linewidth = 2, linestyle = :dash,
    label = "truth")
hlines!(ax1, [1.0]; color = :grey, linestyle = :dash)
axislegend(ax1; position = :lb)

ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Reported cases")
ci_ribbon!(ax2, 1:n, stack(d -> d.generated_y_t, hsgp_draws); color = :teal,
    label = "HilbertSpaceGP posterior predictive")
scatter!(ax2, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax2; position = :lt)
fig
```

![](mgfqfyc.png){width=760px height=620px}

The two fits agree where they overlap, and both follow the simulated $R_t$.

## Forecast

The exact GP was fitted to the first 40 days, so [`forecast`](/lib/public#ComposableTimeSeries.forecast-Tuple{IDModel,%20Any,%20Any,%20Integer}) can be compared with the 10 days that followed. It keeps each fitted path and draws the days after it from the process given that path.

```julia
using ComposableTuringIDModels: forecast

fc = forecast(id_model(exact), y_obs[1:n_exact], exact_chain, n - n_exact)
fc_draws = vec(returned(as_turing_model(id_model(exact), missing, n), fc))
ahead = (n_exact + 1):n

fig = Figure(; size = (760, 620))
ax1 = Axis(fig[1, 1]; ylabel = "Reproduction number Rₜ")
ci_ribbon!(ax1, 1:n, stack(d -> d.Rt, fc_draws); color = :purple,
    label = "ExactGP")
lines!(ax1, 1:n, sim.Rt; color = :black, linewidth = 2, linestyle = :dash,
    label = "truth")
vlines!(ax1, [n_exact + 0.5]; color = :grey, linestyle = :dash)
axislegend(ax1; position = :lb)
ax2 = Axis(fig[2, 1]; xlabel = "Day", ylabel = "Reported cases",
    yscale = Makie.pseudolog10, yticks = [0, 100, 1_000, 10_000, 100_000])
ci_ribbon!(ax2, ahead, stack(d -> d.generated_y_t[ahead], fc_draws);
    color = :purple, label = "forecast")
scatter!(ax2, 1:n, y_obs; color = :black, markersize = 7, label = "observed")
axislegend(ax2; position = :lt)
fig
```

![](wxficuu.png){width=760px height=620px}

The reproduction number turns down just after the fit ends, which the counts up to then do not show. The forecast expects growth to go on, and its interval widens enough to hold what followed.

The basis functions of [`HilbertSpaceGP`](/lib/public#ComposableTuringIDModels.HilbertSpaceGP) depend on how many days they cover, so to forecast it, fit it with `steps` set to the fitted days plus the horizon.

## Cost

The sampler pays for one gradient of the log density per leapfrog step. That gradient costs more under the exact GP, and the gap widens with series length.

```julia
using Chairmarks: @b
using DynamicPPL: LogDensityFunction, VarInfo
using LogDensityProblems: logdensity_and_gradient

function gradient_time(latent, n)
    model = as_turing_model(id_model(latent), fill(100, n), n)
    ldf = LogDensityFunction(model; adtype = AutoMooncake(; config = nothing))
    θ = VarInfo(model)[:]
    return (@b logdensity_and_gradient(ldf, θ)).time
end

lengths = [20, 40, 80, 160]
fig = Figure(; size = (760, 320))
ax = Axis(fig[1, 1]; xlabel = "Series length (days)",
    ylabel = "Gradient time (ms)", xscale = log2, yscale = log10,
    xticks = lengths)
for (latent, color, label) in (
    (hsgp, :teal, "HilbertSpaceGP"), (exact, :purple, "ExactGP"))
    scatterlines!(ax, lengths, 1e3 .* gradient_time.(Ref(latent), lengths);
        color, label)
end
axislegend(ax; position = :lt)
fig
```

![](zleugik.png){width=760px height=320px}

>
> This example uses a short sampler run and simulated data to stay fast to build. For a real analysis you would use more iterations, check convergence diagnostics, tune the number of basis functions `m` to the expected smoothness, and supply observed data.
>

## References
1. G. Riutort-Mayol, P.-C. Bürkner, M. R. Andersen, A. Solin and A. Vehtari. _Practical Hilbert space approximate Bayesian Gaussian              processes for probabilistic programming_. [Statistics and Computing **33**, 17](https://doi.org/10.1007/s11222-022-10167-2) (2023).

2. A. Solin and S. Särkkä. _Hilbert space methods for reduced-rank Gaussian process              regression_. [Statistics and Computing **30**, 419–446](https://doi.org/10.1007/s11222-019-09886-w) (2020).
