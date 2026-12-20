# ARIMA(p, d, q) latent process combination.

@doc raw"""
Build an ARIMA(p, d, q) latent process: an [`arma`](@ref) wrapped in a
`d`-fold [`DiffLatentModel`](@ref).

# Arguments

  - `ar_init`: prior(s) for the AR initial conditions.
  - `diff_init`: prior(s) for the differencing initial conditions (sets `d`).
  - `damp`: prior(s) for the AR damping coefficients.
  - `θ`: prior(s) for the MA coefficients.
  - `ϵ_t`: the innovation model (default [`HierarchicalNormal`](@ref)).

The differencing is the outer layer, so the ARMA parameters are namespaced
under `diff` (`diff.damp`, `diff.θ`, `diff.init`) and the bare `init` is the
differencing initial conditions. See [`DiffLatentModel`](@ref).

# Examples
```jldoctest arima; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: arima
model = arima()
rand(as_turing_model(model, 10))
nothing
# output
```

```jldoctest arima; output = false
using DynamicPPL: VarInfo
keys(VarInfo(as_turing_model(model, 10)))
nothing
# output
```
"""
function arima(;
        ar_init = [Normal()], diff_init = [Normal()],
        damp = [truncated(Normal(0.0, 0.05), 0, 1)],
        θ = [truncated(Normal(0.0, 0.05), -1, 1)], ϵ_t = HierarchicalNormal()
    )
    arma_model = arma(; init = ar_init, damp = damp, θ = θ, ϵ_t = ϵ_t)
    return DiffLatentModel(; model = arma_model, init = diff_init)
end
