# Enzyme through an ODE solve.
# Enzyme's forward mode cannot differentiate the solver's linear algebra, and
# its reverse mode needs SciMLSensitivity, which takes longer to compile and to
# run. ForwardDiff differentiates the solve in both.
module ComposableTuringIDModelsEnzymeODEExt

using ComposableTuringIDModels: ComposableTuringIDModels
using Enzyme: Enzyme, Annotation, Const, Duplicated, BatchDuplicated
using Enzyme.EnzymeRules: EnzymeRules
using ForwardDiff: ForwardDiff

# The tangent of an argument in each of the `W` directions.
_tangents(x::Const, ::Val{W}) where {W} = ntuple(_ -> zero(x.val), Val(W))
_tangents(x::Duplicated, ::Val{1}) = (x.dval,)
_tangents(x::BatchDuplicated, ::Val) = x.dval

_shadow(::Val{1}, shadows) = only(shadows)
_shadow(::Val, shadows) = shadows

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{W},
        ::Const{typeof(ComposableTuringIDModels._solve_incidence)},
        ::Type{RT}, infection::Annotation, u0, p
    ) where {W, RT <: Union{Const, Duplicated, BatchDuplicated}}
    incidence = ComposableTuringIDModels._solve_incidence
    inf = infection.val
    primal = incidence(inf, u0.val, p.val)
    shadows = map(_tangents(u0, Val(W)), _tangents(p, Val(W))) do du0, dp
        along(t) = incidence(inf, u0.val .+ t .* du0, p.val .+ t .* dp)
        return ForwardDiff.derivative(along, 0.0)
    end
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return RT(primal, _shadow(Val(W), shadows))
    elseif EnzymeRules.needs_shadow(config)
        return _shadow(Val(W), shadows)
    end
    return EnzymeRules.needs_primal(config) ? primal : nothing
end

const _Inputs = Annotation{Vector{Float64}}

# The infection process holds data, which Enzyme cannot always prove.
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{W},
        ::Const{typeof(ComposableTuringIDModels._ode_incidence)},
        ::Type{RT}, infection::Annotation, u0::_Inputs, p::_Inputs
    ) where {W, RT <: Annotation}
    incidence = ComposableTuringIDModels._ode_incidence
    inf, k = infection.val, length(u0.val)
    I_t = incidence(inf, u0.val, p.val)
    slope = ForwardDiff.jacobian(vcat(u0.val, p.val)) do z
        incidence(inf, z[1:k], z[(k + 1):end])
    end
    shadows = ntuple(_ -> zero(I_t), Val(W))
    # The types are given, as those of a solve are not always inferred.
    Returned = EnzymeRules.AugmentedReturn{
        EnzymeRules.primal_type(config, RT),
        EnzymeRules.shadow_type(config, RT), Any,
    }
    return Returned(
        EnzymeRules.needs_primal(config) ? I_t : nothing,
        EnzymeRules.needs_shadow(config) ? _shadow(Val(W), shadows) : nothing,
        (slope, shadows)
    )
end

function EnzymeRules.reverse(
        ::EnzymeRules.RevConfigWidth{W},
        ::Const{typeof(ComposableTuringIDModels._ode_incidence)},
        ::Type{RT}, (slope, shadows), infection::Annotation, u0::_Inputs,
        p::_Inputs
    ) where {W, RT <: Annotation}
    k = length(u0.val)
    foreach(shadows, _shadows(u0, Val(W)), _shadows(p, Val(W))) do dI, du0, dp
        dz = slope' * vec(dI)
        du0 === nothing || (du0 .+= @view dz[1:k])
        dp === nothing || (dp .+= @view dz[(k + 1):end])
        fill!(dI, 0)
    end
    return (nothing, nothing, nothing)
end

# The arrays that collect the derivatives of an argument.
_shadows(::Const, ::Val{W}) where {W} = ntuple(_ -> nothing, Val(W))
_shadows(x::Duplicated, ::Val{1}) = (x.dval,)
_shadows(x::BatchDuplicated, ::Val) = x.dval

end
