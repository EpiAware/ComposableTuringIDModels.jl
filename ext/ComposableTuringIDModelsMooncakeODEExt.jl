# Forward-mode Mooncake through an ODE solve.
# Mooncake has no forward rule for the stiff solver's linear algebra, which the
# default composite solver reaches whenever a draw is stiff, so the solve is
# differentiated by ForwardDiff instead.
module ComposableTuringIDModelsMooncakeODEExt

using ComposableTuringIDModels: ComposableTuringIDModels
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake, Dual, ForwardMode, MinimalCtx

Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(ComposableTuringIDModels._ode_incidence), Any, Vector{Float64},
    Vector{Float64},
}

function Mooncake.frule!!(
        ::Dual{typeof(ComposableTuringIDModels._ode_incidence)},
        infection::Dual, u0::Dual{Vector{Float64}}, p::Dual{Vector{Float64}}
    )
    incidence = ComposableTuringIDModels._ode_incidence
    inf = Mooncake.primal(infection)
    u, du = Mooncake.primal(u0), Mooncake.tangent(u0)
    q, dq = Mooncake.primal(p), Mooncake.tangent(p)
    along(t) = incidence(inf, u .+ t .* du, q .+ t .* dq)
    return Dual(incidence(inf, u, q), ForwardDiff.derivative(along, 0.0))
end

end
