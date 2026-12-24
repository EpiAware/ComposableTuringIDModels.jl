# Mooncake through an ODE solve.
# Mooncake has no forward rule for the stiff solver's linear algebra, which the
# default composite solver reaches whenever a draw is stiff, and its reverse
# mode needs SciMLSensitivity, which takes longer to compile and to run.
# ForwardDiff differentiates the solve in both.
module ComposableTuringIDModelsMooncakeODEExt

using ComposableTuringIDModels: _ode_slope, _ode_states
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake, CoDual, Dual, MinimalCtx, NoRData, primal, tangent,
    zero_fcodual, zero_tangent

Mooncake.@is_primitive MinimalCtx Tuple{
    typeof(_ode_states), Ref, Vector{Float64}, Int, Dims,
}

function Mooncake.frule!!(
        ::Dual{typeof(_ode_states)}, process::Dual,
        inputs::Dual{Vector{Float64}}, k::Dual{Int}, dims::Dual{<:Dims}
    )
    args = primal(process), primal(inputs), primal(k), primal(dims)
    out = _ode_states(args...)
    moved = zero_tangent(out)
    slope = _ode_slope(ForwardDiff.jacobian, args...)
    copyto!(first(moved), slope * tangent(inputs))
    return Dual(out, moved)
end

function Mooncake.rrule!!(
        ::CoDual{typeof(_ode_states)}, process::CoDual,
        inputs::CoDual{Vector{Float64}}, k::CoDual{Int}, dims::CoDual{<:Dims}
    )
    args = primal(process), primal(inputs), primal(k), primal(dims)
    out = zero_fcodual(_ode_states(args...))
    slope = _ode_slope(ForwardDiff.jacobian, args...)
    function states_pullback(_)
        tangent(inputs) .+= slope' * vec(first(tangent(out)))
        return ntuple(_ -> NoRData(), Val(5))
    end
    return out, states_pullback
end

end
