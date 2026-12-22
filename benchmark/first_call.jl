# Time the first calls of a model in a fresh session.
#
#   julia --project=test benchmark/first_call.jl <readme|random_walk|renewal>
#
# `readme` is the README's model, `random_walk` swaps its latent process and
# `renewal` is a different infection, delay and error model.

which = only(ARGS)
const T0 = time_ns()
const STEPS = Pair{String, Float64}[]
macro step(name, ex)
    return esc(
        quote
            local t = time_ns()
            local r = $ex
            push!(STEPS, $name => (time_ns() - t) / 1.0e9)
            r
        end
    )
end

@step "load Turing" @eval using Distributions, Turing
@step "load package" @eval using ComposableTuringIDModels
using ComposableTuringIDModels: AR, RandomWalk, Renewal
using ComposableTuringIDModels.DynamicPPL: LogDensityFunction, LinkAll,
    getlogjoint_internal
import LogDensityProblems as LDP
using ADTypes: AutoForwardDiff
using Random: Xoshiro

function build(which)
    latent(m) = DiffLatentModel(; model = m, init = [Normal(), Normal()])
    which == "renewal" && return IDModel(
        Renewal(;
            generation_time = [0.2, 0.3, 0.5], rt = AR(),
            initialisation = Normal()
        ),
        LatentDelay(NegativeBinomialError(), [0.3, 0.4, 0.3])
    )
    m = which == "readme" ? AR() : RandomWalk()
    return IDModel(
        DirectInfections(; Z = latent(m), initialisation = Normal()),
        PoissonError()
    )
end

n = 30
model = @step "build the model" build(which)
prior = @step "make the Turing model" as_turing_model(model, missing, n)
sim = @step "first simulation" prior(Xoshiro(1))
y = map(x -> ismissing(x) ? missing : min(x, 1000), sim.generated_y_t)
post = as_turing_model(model, y, n)
f = @step "set up the log density" LogDensityFunction(
    post, getlogjoint_internal, LinkAll()
)
x = zeros(LDP.dimension(f)) .+ 0.01
@step "first log density" LDP.logdensity(f, x)
@step "first gradient" LDP.logdensity_and_gradient(
    LogDensityFunction(
        post, getlogjoint_internal, LinkAll(); adtype = AutoForwardDiff()
    ), x
)
@step "first 10 NUTS steps" sample(
    Xoshiro(1), post, NUTS(10, 0.8), 10; progress = false, verbose = false
)
push!(STEPS, "total" => (time_ns() - T0) / 1.0e9)
for (name, t) in STEPS
    println(rpad("$which: $name", 40), round(t; digits = 2), " s")
end
