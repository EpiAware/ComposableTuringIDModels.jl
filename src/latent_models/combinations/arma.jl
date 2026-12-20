# ARMA(p, q) latent process combination.

@doc raw"""
Build an ARMA(p, q) latent process: an [`AR`](@ref) whose innovation model is an
[`MA`](@ref).

# Arguments

  - `init`: prior(s) for the AR initial conditions.
  - `damp`: prior(s) for the AR damping coefficients.
  - `θ`: prior(s) for the MA coefficients.
  - `ϵ_t`: the innovation model (default [`HierarchicalNormal`](@ref)).

# Examples
```jldoctest arma; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: arma
model = arma(; θ = [truncated(Normal(0.0, 0.02), -1, 1)],
    damp = [truncated(Normal(0.0, 0.02), 0, 1)])
rand(as_turing_model(model, 10))
nothing
# output
```
"""
function arma(;
        init = [Normal()], damp = [truncated(Normal(0.0, 0.05), 0, 1)],
        θ = [truncated(Normal(0.0, 0.05), -1, 1)], ϵ_t = HierarchicalNormal()
    )
    ma = MA(; θ = θ, ϵ_t = ϵ_t)
    return AR(; damp = damp, init = init, ϵ_t = ma)
end
