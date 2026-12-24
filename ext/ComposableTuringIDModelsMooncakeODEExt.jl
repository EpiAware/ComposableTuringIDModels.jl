# Mooncake through an ODE solve.
# Mooncake has no forward rule for the stiff solver's linear algebra, which the
# default composite solver reaches whenever a draw is stiff, and its reverse
# mode needs SciMLSensitivity, which takes longer to compile and to run.
# ForwardDiff differentiates the solve in both.
module ComposableTuringIDModelsMooncakeODEExt

using ComposableTuringIDModels: ComposableTuringIDModels
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake, CoDual, Dual, ForwardMode, MinimalCtx, NoRData,
    ReverseMode

Mooncake.@is_primitive MinimalCtx ForwardMode Tuple{
    typeof(ComposableTuringIDModels._solve_incidence), Any, Vector{Float64},
    Vector{Float64},
}

function Mooncake.frule!!(
        ::Dual{typeof(ComposableTuringIDModels._solve_incidence)},
        infection::Dual, u0::Dual{Vector{Float64}}, p::Dual{Vector{Float64}}
    )
    incidence = ComposableTuringIDModels._solve_incidence
    inf = Mooncake.primal(infection)
    u, du = Mooncake.primal(u0), Mooncake.tangent(u0)
    q, dq = Mooncake.primal(p), Mooncake.tangent(p)
    along(t) = incidence(inf, u .+ t .* du, q .+ t .* dq)
    return Dual(incidence(inf, u, q), ForwardDiff.derivative(along, 0.0))
end

Mooncake.@is_primitive MinimalCtx ReverseMode Tuple{
    typeof(ComposableTuringIDModels._ode_incidence), Any, Vector{Float64},
    Vector{Float64},
}

function Mooncake.rrule!!(
        ::CoDual{typeof(ComposableTuringIDModels._ode_incidence)},
        infection::CoDual, u0::CoDual{Vector{Float64}},
        p::CoDual{Vector{Float64}}
    )
    incidence = ComposableTuringIDModels._ode_incidence
    inf = Mooncake.primal(infection)
    u, q = Mooncake.primal(u0), Mooncake.primal(p)
    k = length(u)
    I_t = Mooncake.zero_fcodual(incidence(inf, u, q))
    slope = ForwardDiff.jacobian(vcat(u, q)) do z
        incidence(inf, z[1:k], z[(k + 1):end])
    end
    none = Mooncake.zero_rdata(inf)
    function incidence_pullback(::NoRData)
        dz = slope' * vec(Mooncake.tangent(I_t))
        Mooncake.tangent(u0) .+= @view dz[1:k]
        Mooncake.tangent(p) .+= @view dz[(k + 1):end]
        return NoRData(), none, NoRData(), NoRData()
    end
    return I_t, incidence_pullback
end

end
