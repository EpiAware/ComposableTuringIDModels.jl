using DynamicPPL, Distributions, ADTypes, DifferentiationInterface, Enzyme, Random
import LogDensityProblems as LDP
function try_model(name, model)
    vi = DynamicPPL.link(VarInfo(model), model)
    ldf = DynamicPPL.LogDensityFunction(model, DynamicPPL.getlogjoint, vi)
    d = LDP.dimension(ldf)
    f = θ -> LDP.logdensity(ldf, θ)
    θ = 0.3 .* randn(MersenneTwister(1), d)
    be = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)
    r = try; DifferentiationInterface.gradient(f, be, θ); "ok"; catch e; string(nameof(typeof(e))); end
    println(name, " strict ", r)
end
@model function s0(n); θ ~ Normal(); ϵ ~ filldist(Normal(), n); return ϵ; end
@model function s1(n); θ ~ Normal(); ϵ ~ filldist(Normal(), n); return ϵ[2:n]; end
@model function s2(n); θ ~ Normal(); ϵ ~ filldist(Normal(), n); return θ .+ ϵ; end
@model function s3(n); θ ~ Normal(); ϵ ~ filldist(Normal(), n); return nothing; end
@model function s4(priors, n); θ ~ Normal(); ϵ ~ filldist(Normal(), n); return ϵ .+ θ; end
try_model("return ϵ", s0(4)); try_model("return ϵ[2:n]", s1(4)); try_model("return θ .+ ϵ", s2(4)); try_model("return nothing", s3(4)); try_model("with unused vector arg", s4([Normal(), Normal(1,2)], 4))
