module ComposableTuringIDModelsWrenExt

# Fit an `IDProblem` with Wren's samplers and optimisers.
# Wren sees one vector of unconstrained parameters and the log density of the
# model, and the draws are given back under the names of the model.

using ComposableTuringIDModels: IDProblem, as_turing_model
using DynamicPPL: DynamicPPL, LogDensityFunction, ParamsWithStats, VarInfo,
    LinkAll, getlogjoint, getlogjoint_internal, getloglikelihood, link!!
using EnzymeCore: EnzymeRules
using FlexiChains: FlexiChains, FlexiChain
using LogDensityProblems: LogDensityProblems
using Random: AbstractRNG, default_rng
using Wren: Wren, WrenCore, @addloglikelihood, @iid, @wren
using Wren.Dists: Flat

# The model and data are constants, but Enzyme cannot tell that from a
# `LogDensityFunction`, so it is held in a type that says so.
struct _Density{D}
    density::D
end
EnzymeRules.inactive_type(::Type{<:_Density}) = true
# For Enzyme, Wren copies each argument for every gradient, or compiles another
# gradient to find that it need not. A constant never needs the copy.
# Wren has no public way to say so. This saves time and changes no result, so a
# release of Wren without the function is slower and still works.
if isdefined(WrenCore, :_needs_copy_enzyme)
    WrenCore._needs_copy_enzyme(::Type{<:_Density}) = false
end

function _Density(problem::IDProblem, objective)
    return _Density(
        LogDensityFunction(as_turing_model(problem), objective, LinkAll())
    )
end

@wren function _wren_model(target, n)
    @iid θ ~ Flat() size = n
    @addloglikelihood _logdensity(target, θ)
end

# Not inlined, because Enzyme only types the first 512 bytes of a value.
# Many models are larger than that, and compiled into one function with the
# model of Wren they have parts that it cannot type.
@noinline _logdensity(target::_Density, θ) =
    LogDensityProblems.logdensity(target.density, θ)

function _wren_model(target::_Density)
    return _wren_model(
        target, LogDensityProblems.dimension(target.density)
    )
end

# Starting points drawn from the prior of the model.
# The flat prior Wren sees cannot be drawn from.
struct _FromModelPrior{T, R <: AbstractRNG} <: WrenCore.AbstractLatentSource
    target::T
    rng::R
end
function WrenCore.get_latent(source::_FromModelPrior, vn, right, ::Val)
    model = source.target.density.model
    θ = link!!(VarInfo(source.rng, model), model)[:]
    return WrenCore.TransformedValue(θ, WrenCore.AsOriginal())
end
WrenCore.scope(source::_FromModelPrior, vn) = source

function Wren.nuts(
        rng::AbstractRNG, problem::IDProblem, niters::Integer,
        nchains::Integer = 1; kwargs...
    )
    target = _Density(problem, getlogjoint_internal)
    chain = Wren.nuts(
        rng, _wren_model(target), niters, nchains;
        init = _FromModelPrior(target, rng), kwargs...
    )
    return _named_chain(target, chain)
end
function Wren.nuts(
        problem::IDProblem, niters::Integer, nchains::Integer = 1; kwargs...
    )
    return Wren.nuts(default_rng(), problem, niters, nchains; kwargs...)
end

# What Wren records about its own model rather than about the sampler.
const _WREN_MODEL_STATS = (:return_value, :logprior, :loglikelihood, :logjoint)

function _named_chain(target, chain)
    stats = filter(
        name -> !(name in _WREN_MODEL_STATS),
        map(key -> key.name, FlexiChains.extras(chain))
    )
    columns = map(
        name -> Matrix(chain[FlexiChains.Extra(name)]), Tuple(stats)
    )
    θs = Matrix(chain[only(FlexiChains.parameters(chain))])
    draws = map(CartesianIndices(θs)) do i
        ParamsWithStats(
            collect(θs[i]), target.density,
            NamedTuple{Tuple(stats)}(map(column -> column[i], columns))
        )
    end
    return DynamicPPL.AbstractMCMC.from_samples(
        FlexiChain{DynamicPPL.VarName}, draws
    )
end

# The objective is on the scale of the model, so the mode is not moved by the
# change to unconstrained parameters.
function Wren.MAP(problem::IDProblem, solver; kwargs...)
    return _optimize(problem, solver, getlogjoint, Wren.logjoint; kwargs...)
end
function Wren.MLE(problem::IDProblem, solver; kwargs...)
    return _optimize(
        problem, solver, getloglikelihood, WrenCore.loglikelihood; kwargs...
    )
end

function _optimize(
        problem, solver, objective, lp_function; rng = default_rng(), kwargs...
    )
    target = _Density(problem, objective)
    fit = Wren.MAP(
        _wren_model(target), solver;
        init = _FromModelPrior(target, rng), kwargs...
    )
    θ = collect(only(values(fit.parameters)))
    named = ParamsWithStats(θ, target.density).params
    return Wren.PointEstimate(
        lp_function, _wren_names(named), fit.lp, fit.vecmodel, fit.solution
    )
end
_wren_names(x) = x
_wren_names(x::AbstractArray) = map(_wren_names, x)
_wren_names(x::DynamicPPL.VarNamedTuple) =
    WrenCore.VarNamedTuple(map(_wren_names, x.data))

end
