using ComposableTuringIDModels
using DynamicPPL, Distributions, ADTypes, DifferentiationInterface, Enzyme, Random
import LogDensityProblems as LDP




const MS = Union{Int, Tuple{Int, Int}}
as2(d::Distribution, ::MS; prefix::Bool = false) = d
function as2(v::AbstractVector{<:Distribution}, n::Int; prefix::Bool = false)
    length(v) == n || throw(DimensionMismatch("a length-$(length(v)) prior vector cannot produce a length-$n prior"))
    return product_distribution(v)
end
as2(m, args...; prefix::Bool = false) = to_submodel(as_turing_model(m, args...), prefix)
as3(v::AbstractVector{<:Distribution}, n::Int; prefix::Bool = false) = product_distribution(v)
as3(m, args...; prefix::Bool = false) = to_submodel(as_turing_model(m, args...), prefix)
@model function e1(v, n); x ~ as2(v, n; prefix = true); return x; end
@model function e2(v, n); x ~ as3(v, n; prefix = true); return x; end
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





@model function f1(v, n); x ~ ComposableTuringIDModels.as_turing_submodel(v, n; prefix = true); return x; end
@model function f2(v, n); x ~ as2(v, n; prefix = true); return x; end
@model function f3(v, n); x ~ ComposableTuringIDModels.as_turing_submodel(v, n); return x; end
P = [Normal(), Normal(1, 2)]
for (n,m) in (("CT",f1),("Main copy",f2),("CT nokw",f3)); try_model(n, m(P,2)); end

