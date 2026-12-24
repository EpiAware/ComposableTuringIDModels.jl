# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g.
# `julia test/ad/runtests.jl enzyme_reverse`). The harness wiring lives in the
# managed `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. Add/trim backends and categories to match the package.

@testitem "ForwardDiff gradients (marginal)" tags = [:ad, :forwarddiff] setup = [ADHelpers] begin
    test_working_backend("ForwardDiff")
end

@testitem "ReverseDiff compiled gradients (marginal)" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (compiled)")
end

# A sampler records one compiled tape and replays it at every other point, so a
# branch or a plain value that is frozen into the tape shows only away from the
# point it was recorded at.
@testitem "ReverseDiff compiled gradients replay at other points" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    using Random: MersenneTwister
    rng = MersenneTwister(1)
    for scenario in ADFixtures.scenarios()
        f, recorded = scenario.f, scenario.x
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
        for size in (0.1, 0.3, 0.7), _ in 1:4
            x = recorded .+ size .* randn(rng, length(recorded))
            # A sampler rejects a point with no density whatever its gradient.
            isfinite(f(x)) || continue
            want = ForwardDiff.gradient(f, x)
            got = ReverseDiff.gradient!(similar(x), tape, x)
            ok = all(isfinite, want) && isapprox(got, want; rtol = 1.0e-6)
            ok || @info "Wrong on replay" scenario.name size got want
            @test ok
        end
    end
end

@testitem "ReverseDiff gradients (marginal)" tags = [:ad, :reversediff] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (tape)")
end

@testitem "Enzyme reverse gradients (strict)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend("Enzyme reverse"; category = :strict)
end

@testitem "Enzyme reverse gradients (runtime activity)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend(
        "Enzyme reverse (runtime activity)"; category = :dynamicppl
    )
end

@testitem "Enzyme forward gradients (strict)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend("Enzyme forward"; category = :strict)
end

@testitem "Enzyme forward gradients (runtime activity)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend(
        "Enzyme forward (runtime activity)"; category = :dynamicppl
    )
end

# The data are globals with no type, as in a script.
@testitem "gravity differentiates with data in globals" tags = [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] setup = [ADHelpers] begin
    using ComposableTuringIDModels: gravity
    using Enzyme: Const, Forward, Reverse, gradient, set_runtime_activity

    pop, dist = [1000.0, 500.0, 200.0], [0.0 2.0 5.0; 2.0 0.0 3.0; 5.0 3.0 0.0]
    within = 3.0
    f(p) = sum(abs2, gravity(pop, dist; α = p[1], β = p[2], γ = p[3], within))
    at = [0.8, 1.2, 0.6]
    for mode in (Forward, Reverse)
        found = only(gradient(set_runtime_activity(mode), Const(f), at))
        @test collect(found) ≈ ForwardDiff.gradient(f, at)
    end
end

# The backends take the slope of the solve from ForwardDiff, so it is checked
# against finite differences.
@testitem "an ODE solve differentiates in its start and its rates" tags = [:ad, :enzyme, :enzyme_forward, :enzyme_reverse, :mooncake, :mooncake_forward, :mooncake_reverse] setup = [ADHelpers] begin
    using ComposableTuringIDModels: AbstractPriorModel, ODEProcess, SIRParams,
        _ode_incidence
    using Distributions: Beta, LogNormal
    using Enzyme: Const, Forward, Reverse
    using FiniteDifferences: central_fdm, grad
    using SciMLBase: FullSpecialize, ODEFunction, ODEProblem
    import DifferentiationInterface as DI
    using ADTypes: AutoEnzyme, AutoMooncake, AutoMooncakeForward

    struct Stages{P} <: AbstractPriorModel
        prob::P
    end
    # Eight stages in a row, each left at its own rate.
    function through_stages!(du, u, p, t)
        out = p .* u
        du .= .-out
        @views du[2:end] .+= out[1:(end - 1)]
        return nothing
    end
    stages = Stages(
        ODEProblem(
            ODEFunction{true, FullSpecialize}(through_stages!), ones(8),
            (0.0, 6.0)
        )
    )
    sir = SIRParams(;
        tspan = (0.0, 12.0), infectiousness = LogNormal(log(0.4), 0.1),
        recovery_rate = LogNormal(log(0.2), 0.1),
        initial_prop_infected = Beta(2, 98)
    )
    solver_options = (; saveat = 1.0, reltol = 1.0e-11, abstol = 1.0e-11)
    for (params, start, rates, stage) in (
            (sir, [0.9, 0.1, 0.0], [0.6, 0.2], 2),
            (stages, collect(8.0:-1:1), collect(0.3:0.1:1.0), 8),
        )
        solve = ODEProcess(;
            params, solver_options, sol2infs = sol -> sol[stage, :]
        )
        k = length(start)
        f(z) = sum(abs2, _ode_incidence(solve, z[1:k], z[(k + 1):end]))
        at = vcat(start, rates)
        want = only(grad(central_fdm(5, 1), f, at))
        # `f` holds the solve, which has nothing to differentiate.
        enzyme(mode) = AutoEnzyme(; mode, function_annotation = Const)
        for backend in (
                enzyme(Forward), enzyme(Reverse), AutoMooncake(),
                AutoMooncakeForward(),
            )
            @test DI.gradient(f, backend, at) ≈ want rtol = 1.0e-6
        end
    end
end

@testitem "a sensealg differentiates what an ODE process captures" tags = [:ad, :enzyme, :enzyme_reverse, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    using ADTypes: AutoEnzyme, AutoForwardDiff, AutoMooncake
    using ComposableTuringIDModels
    using Distributions
    using DynamicPPL: LinkAll, LogDensityFunction, getlogjoint_internal,
        to_submodel, @model
    using Enzyme: Reverse, set_runtime_activity
    using LogDensityProblems: logdensity_and_gradient
    using SciMLSensitivity: GaussAdjoint

    @model function scaled_sir(y)
        size ~ LogNormal(6.0, 0.1)
        sir = SIRParams(;
            tspan = (0.0, 9.0), infectiousness = LogNormal(log(0.6), 0.1),
            recovery_rate = LogNormal(log(0.2), 0.1),
            initial_prop_infected = Beta(2, 18)
        )
        solve = ODEProcess(;
            params = sir, sol2infs = sol -> size .* sol[2, :],
            solver_options = (;
                saveat = 1.0, reltol = 1.0e-10, abstol = 1.0e-10,
                sensealg = GaussAdjoint(),
            )
        )
        infections ~ to_submodel(as_turing_model(solve, 10), false)
        y ~ product_distribution(Poisson.(infections.I_t))
    end
    model = scaled_sir([30, 40, 60, 75, 85, 90, 80, 75, 65, 50])
    at = [6.1, -0.6, -1.5, -2.0]
    slope(backend) = last(
        logdensity_and_gradient(
            LogDensityFunction(
                model, getlogjoint_internal, LinkAll(); adtype = backend
            ), at
        )
    )
    want = slope(AutoForwardDiff())
    @test !iszero(want[1])
    for backend in (
            AutoEnzyme(; mode = set_runtime_activity(Reverse)), AutoMooncake(),
        )
        @test slope(backend) ≈ want rtol = 1.0e-6
    end
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    test_working_backend("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    test_working_backend("Mooncake forward")
end

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags = [:ad, :forwarddiff] \
#     setup = [ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end
