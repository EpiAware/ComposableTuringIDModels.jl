# Sketch: a ComposableTimeSeries block as a CTIDM latent model.
#
# The same renewal model is written with today's `AR` and with the wrapper, and
# the two log densities are compared at one point.
# `LatentSeries` is a placeholder name.

using ComposableTuringIDModels, Distributions, DynamicPPL, Random
using ComposableTuringIDModels: AbstractPriorModel, HalfNormal, Renewal
import ComposableTuringIDModels as C
import ComposableTimeSeries as TS

# --- the wrapper ------------------------------------------------------------

# `priors` has one entry per parameter of the block except its noise scale,
# `init` is the prior on its starting values and `ϵ_t` the latent model that
# drives it.
struct LatentSeries{B <: TS.AbstractBlock, P <: NamedTuple, I, E} <:
    AbstractPriorModel
    block::B
    priors::P
    init::I
    ϵ_t::E
end
function LatentSeries(
        block; init = fill(Normal(), TS.nstate(block)),
        ϵ_t = HierarchicalNormal(), priors...
    )
    return LatentSeries(block, NamedTuple(priors), init, ϵ_t)
end

@model function ComposableTuringIDModels.as_turing_model(
        m::LatentSeries, n::Int
    )
    p = TS.nstate(m.block)
    init ~ as_turing_submodel(m.init, p; prefix = true)
    # One parameter, which is all `AR` and `MA` have. A block with several
    # would draw each entry of `priors` under its own name.
    prior = only(m.priors)
    φ ~ as_turing_submodel(prior, length(prior); prefix = true)
    ϵ_t ~ as_turing_submodel(m.ϵ_t, n - p)
    θ = NamedTuple{keys(m.priors)}((φ,))
    # No draws are passed, so the block adds no noise of its own.
    y = TS.simulate(m.block, θ, nothing; input = ϵ_t, history = init)
    return vcat(init, y)
end

# --- one model, both ways ---------------------------------------------------

damping = [
    truncated(Normal(0.8, 0.05), 0, 1), truncated(Normal(0.1, 0.05), 0, 1),
]
start = [Normal(0, 0.2), Normal(0, 0.2)]
noise = HierarchicalNormal(; std = HalfNormal(0.1))

epidemic(rt) = IDModel(
    Renewal(;
        generation_time = Gamma(6.5, 0.62), rt = rt,
        initialisation = Normal(log(10), 0.1)
    ),
    LatentDelay(
        NegativeBinomialError(; cluster_factor = HalfNormal(0.1)),
        LogNormal(1.6, 0.5)
    )
)

# Today.
now = epidemic(C.AR(; damp = damping, init = start, ϵ_t = noise))

# With the wrapper.
wrapped = epidemic(
    LatentSeries(
        TS.AR(2); φ = damping, init = start, ϵ_t = noise
    )
)

# --- the comparison ---------------------------------------------------------

y = fill(20, 30)
a, b = as_turing_model(now, y), as_turing_model(wrapped, y)
Random.seed!(1)
draw = rand(a)
println("variables today:   ", join(string.(keys(draw)), ", "))
println("variables wrapped: ", join(string.(keys(rand(b))), ", "))
renamed = Dict(
    (string(k) == "damp" ? @varname(φ) : k) => v for (k, v) in pairs(draw)
)
la = logjoint(a, Dict(pairs(draw)))
lb = logjoint(b, renamed)
println("log density today:   ", la)
println("log density wrapped: ", lb, "  difference ", la - lb)
