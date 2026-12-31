# Mooncake through an ODE solve.
# Mooncake has no forward rule for the stiff solver's linear algebra, which the
# default composite solver reaches whenever a draw is stiff, and its reverse
# mode needs SciMLSensitivity, which takes longer to compile and to run.
# ForwardDiff differentiates the solve in both.
module ComposableTuringIDModelsMooncakeODEExt

using ComposableTuringIDModels: _differentiable_states, _ode_states,
    _species_place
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
    x, dx = primal(inputs), tangent(inputs)
    out = _ode_states(primal(process), x, primal(k), primal(dims))
    at = _differentiable_states(primal(process), primal(k), primal(dims), out)
    moved = zero_tangent(out)
    copyto!(
        first(moved), ForwardDiff.derivative(h -> at(x .+ h .* dx), 0.0)
    )
    return Dual(out, moved)
end

function Mooncake.rrule!!(
        ::CoDual{typeof(_ode_states)}, process::CoDual,
        inputs::CoDual{Vector{Float64}}, k::CoDual{Int}, dims::CoDual{<:Dims}
    )
    x = primal(inputs)
    out = zero_fcodual(_ode_states(primal(process), x, primal(k), primal(dims)))
    slope = ForwardDiff.jacobian(
        _differentiable_states(
            primal(process), primal(k), primal(dims), primal(out)
        ), x
    )
    function states_pullback(_)
        tangent(inputs) .+= slope' * vec(first(tangent(out)))
        return ntuple(_ -> NoRData(), Val(5))
    end
    return out, states_pullback
end

# The place of a species is a whole number.
Mooncake.@zero_derivative MinimalCtx Tuple{typeof(_species_place), Any, Any}

end
