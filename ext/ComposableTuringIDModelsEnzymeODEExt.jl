# Enzyme through an ODE solve.
# Enzyme's forward mode cannot differentiate the solver's linear algebra, and
# its reverse mode needs SciMLSensitivity, which takes longer to compile and to
# run. ForwardDiff differentiates the solve in both.
module ComposableTuringIDModelsEnzymeODEExt

using ComposableTuringIDModels: _differentiable_states, _ode_states,
    _species_place
using Enzyme: Annotation, Const, Duplicated, BatchDuplicated
using Enzyme.EnzymeRules: EnzymeRules, needs_primal, needs_shadow, primal_type,
    shadow_type
using ForwardDiff: ForwardDiff

# The derivatives of an argument in each of the `W` directions, and `nothing`
# where it is constant.
# With runtime activity a constant array can come with itself as its derivative.
_shadows(config, ::Const, ::Val{W}) where {W} = ntuple(_ -> nothing, Val(W))
_shadows(config, x::Duplicated, ::Val{1}) = (_moving(config, x, x.dval),)
_shadows(config, x::BatchDuplicated, ::Val) =
    map(d -> _moving(config, x, d), x.dval)

_moving(config, x, d) =
    EnzymeRules.runtime_activity(config) && d === x.val ? nothing : d

_shadow(::Val{1}, shadows) = only(shadows)
_shadow(::Val, shadows) = shadows

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{W}, ::Const{typeof(_ode_states)},
        ::Type{RT}, process::Annotation, inputs::Annotation, k::Const,
        dims::Const
    ) where {W, RT <: Annotation}
    primal = _ode_states(process.val, inputs.val, k.val, dims.val)
    needs_shadow(config) || return needs_primal(config) ? primal : nothing
    states, retcode = primal
    at = _differentiable_states(process.val, k.val, dims.val, primal)
    shadows = map(_shadows(config, inputs, Val(W))) do d
        moved = d === nothing ? zero(states) :
            ForwardDiff.derivative(h -> at(inputs.val .+ h .* d), 0.0)
        return (moved, retcode)
    end
    shadow = _shadow(Val(W), shadows)
    return needs_primal(config) ? RT(primal, shadow) : shadow
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{W}, ::Const{typeof(_ode_states)},
        ::Type{RT}, process::Annotation, inputs::Annotation, k::Const,
        dims::Const
    ) where {W, RT <: Annotation}
    primal = _ode_states(process.val, inputs.val, k.val, dims.val)
    states, retcode = primal
    slope = ForwardDiff.jacobian(
        _differentiable_states(process.val, k.val, dims.val, primal),
        inputs.val
    )
    shadows = ntuple(_ -> (zero(states), retcode), Val(W))
    tape = (slope, shadows)
    Returned = EnzymeRules.AugmentedReturn{
        primal_type(config, RT), shadow_type(config, RT), typeof(tape),
    }
    return Returned(
        needs_primal(config) ? primal : nothing,
        needs_shadow(config) ? _shadow(Val(W), shadows) : nothing, tape
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{W}, ::Const{typeof(_ode_states)},
        ::Type{RT}, (slope, shadows), process::Annotation,
        inputs::Annotation, k::Const, dims::Const
    ) where {W, RT <: Annotation}
    foreach(shadows, _shadows(config, inputs, Val(W))) do (dstates, _), dinputs
        dinputs === nothing || (dinputs .+= slope' * vec(dstates))
        fill!(dstates, 0)
    end
    return (nothing, nothing, nothing, nothing)
end

# The place of a species is a whole number.
EnzymeRules.inactive(::typeof(_species_place), args...) = nothing

end
