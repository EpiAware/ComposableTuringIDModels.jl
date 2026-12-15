# Forward-mode Enzyme through an ODE solve.
# Enzyme cannot differentiate the solver's linear algebra, so the solve is
# differentiated by ForwardDiff instead, which the solvers support.
# One call gives each requested tangent direction its own derivative.
module ComposableTuringIDModelsEnzymeODEExt

using ComposableTuringIDModels: ComposableTuringIDModels
using Enzyme: Enzyme, Const, Duplicated, BatchDuplicated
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
        ::Const{typeof(ComposableTuringIDModels._ode_incidence)},
        ::Type{RT}, infection::Const, u0, p
    ) where {W, RT <: Union{Const, Duplicated, BatchDuplicated}}
    incidence = ComposableTuringIDModels._ode_incidence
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

end
