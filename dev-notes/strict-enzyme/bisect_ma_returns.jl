using ComposableTuringIDModels
using DynamicPPL, Distributions, ADTypes, DifferentiationInterface, Enzyme, Random
import LogDensityProblems as LDP
const CT = ComposableTuringIDModels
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
ma = MA()
println("q = ", ma.q, "  θ = ", typeof(ma.θ), "  ϵ = ", typeof(ma.ϵ_t))
@model function p1(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    return θ
end
@model function p2(model, n)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return ϵ_t
end
@model function p3(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return vcat(ϵ_t[1], ϵ_t[2:n] .+ θ .* ϵ_t[1:(n - 1)])
end

@model function r1(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return ϵ_t[2:n]
end
try_model("r1: ϵ_t[2:n]", r1(ma, 8))
@model function r2(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return θ .* ϵ_t
end
try_model("r2: θ .* ϵ_t", r2(ma, 8))
@model function r3(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return ϵ_t[2:n] .+ ϵ_t[1:(n - 1)]
end
try_model("r3: ϵ_t[2:n] .+ ϵ_t[1:(n - 1)]", r3(ma, 8))
@model function r4(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return θ .* ϵ_t[1:(n - 1)]
end
try_model("r4: θ .* ϵ_t[1:(n - 1)]", r4(ma, 8))
@model function r5(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return θ * sum(ϵ_t)
end
try_model("r5: θ * sum(ϵ_t)", r5(ma, 8))
@model function r6(model, n)
    θ ~ CT.as_turing_submodel(CT._order1_prior(model.θ), n - 1; prefix = true)
    ϵ_t ~ CT.as_turing_submodel(model.ϵ_t, n)
    return ϵ_t .+ θ
end
try_model("r6: ϵ_t .+ θ", r6(ma, 8))
