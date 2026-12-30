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
@testitem "every fitted number of an ODE process gets its gradient" tags = [:ad, :enzyme, :enzyme_forward, :enzyme_reverse, :mooncake, :mooncake_forward, :mooncake_reverse] setup = [ADHelpers, FittedODE] begin
    # The start, the rates, the time the solve starts and a number that
    # `sol2infs` captures.
    function f(z)
        size = z[6]
        solve = process(
            leave!, (z[5], 6.0); sol2infs = sol -> size .* sol[2, :] .+ sol.t
        )
        return sum(abs2, _ode_incidence(solve, z[1:2], z[3:4]))
    end
    at = [0.9, 0.1, 0.5, 0.2, 0.3, 4.0]
    want = only(grad(central_fdm(5, 1), f, at))
    @test !any(iszero, want)
    for backend in backends
        @test DI.gradient(f, backend, at) ≈ want rtol = 1.0e-6
    end

    # Eight stages, whose rates are a matrix.
    function through!(du, u, p, t)
        du .= .-p[:, 1] .* u
        @views du[2:end] .+= p[1:(end - 1), 1] .* u[1:(end - 1)]
        return nothing
    end
    stages = process(through!, (0.0, 6.0); sol2infs = sol -> sol[8, :])
    g(z) = sum(
        abs2, _ode_incidence(stages, z[1:8], reshape(z[9:16], 8, 1))
    )
    at = [8.0:-1:1; 0.3:0.1:1.0]
    want = only(grad(central_fdm(5, 1), g, at))
    for backend in backends
        @test DI.gradient(g, backend, at) ≈ want rtol = 1.0e-6
    end

    # A solver that gives up leaves no density, and no error in the gradient.
    # At its limit it finishes without derivatives, and may not with them.
    limited(maxiters) = process(leave!, (0.0, 6.0); maxiters)
    total(solve, z) = sum(_ode_incidence(solve, z[1:2], z[3:4], 7))
    at = [0.9, 0.1, 0.5, 0.2]
    limit = findfirst(i -> isfinite(total(limited(i), at)), 1:200)
    want = only(grad(central_fdm(5, 1), Base.Fix1(total, limited(1000)), at))
    for maxiters in (limit - 1, limit), backend in backends
        q = Base.Fix1(total, limited(maxiters))
        found = DI.gradient(q, backend, at)
        @test length(found) == 4
        # Each slope of a finite value is right or `NaN`.
        isfinite(q(at)) || continue
        @test all(isnan.(found) .| isapprox.(found, want; rtol = 1.0e-6))
    end

    # A number in the equation could be fitted or data, so it is refused.
    function h(z)
        extra = z[3]
        loses!(du, u, p, t) = (leave!(du, u, p, t); du[1] -= extra; nothing)
        solve = process(loses!, (0.0, 6.0))
        return sum(abs2, _ode_incidence(solve, [0.9, 0.1], z[1:2]))
    end
    for backend in backends
        @test_throws "holds numbers" DI.gradient(h, backend, [0.5, 0.2, 0.1])
    end
end

# With runtime activity a constant array can come with itself as its derivative,
# which is then not a direction to follow or a place to add to.
@testitem "Enzyme takes the inputs of an ODE solve as data" tags = [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] setup = [ADHelpers, FittedODE] begin
    using ComposableTuringIDModels: _ode_states
    using Enzyme: Active, BatchDuplicated, Duplicated, autodiff

    solve = Ref(process(leave!, (0.0, 6.5)))
    total(solve, x) = sum(first(_ode_states(solve, x, 2, (2,))))
    f(scale, solve, x) = scale[1]^2 * total(solve, x)
    # The start, the rates and the times.
    inputs = [0.9, 0.1, 0.5, 0.2, 0.0, 6.5]
    data, along = copy(inputs), [1.0, 0, 0, 0, 0, 0]
    at, step = [3.0], [1.0]
    slope = 6 * total(solve, data)
    moved(d) = ForwardDiff.derivative(h -> total(solve, data .+ h .* d), 0.0)

    forward, reverse = set_runtime_activity.((Forward, Reverse))
    alone = autodiff(
        forward, Const(f), Duplicated(at, step), Const(solve),
        Duplicated(inputs, inputs)
    )
    @test only(alone) ≈ slope
    # One direction leaves the inputs alone and the other moves them.
    both = autodiff(
        forward, Const(f), BatchDuplicated(at, (step, zero(step))),
        Const(solve), BatchDuplicated(inputs, (inputs, along))
    )
    @test collect(only(both)) ≈ [slope, 9 * moved(along)]

    found = zero(at)
    autodiff(
        reverse, Const(f), Active, Duplicated(at, found), Const(solve),
        Duplicated(inputs, inputs)
    )
    @test found ≈ [slope]
    @test inputs == data

    # Without the setting the same array is a direction as any other.
    itself = autodiff(
        Forward, Const(total), Const(solve), Duplicated(inputs, inputs)
    )
    @test abs(moved(data)) > 1
    @test only(itself) ≈ moved(data)
end

@testitem "a sensealg leaves an ODE solve to SciMLSensitivity" tags = [:ad, :enzyme, :enzyme_reverse, :mooncake, :mooncake_reverse] setup = [ADHelpers, FittedODE] begin
    using SciMLSensitivity: GaussAdjoint

    decay = 0.1
    loses!(du, u, p, t) = (leave!(du, u, p, t); du[1] -= decay; nothing)
    solve = process(loses!, (0.0, 6.0); sensealg = GaussAdjoint())
    f(z) = sum(abs2, _ode_incidence(solve, z[1:2], z[3:4]))
    at = [0.9, 0.1, 0.5, 0.2]
    want = only(grad(central_fdm(5, 1), f, at))
    for backend in (enzyme(Reverse), AutoMooncake())
        @test DI.gradient(f, backend, at) ≈ want rtol = 1.0e-6
    end
end

@testitem "ReverseDiff steps back from an ODE solve that gives up" tags = [:ad, :reversediff] setup = [ADHelpers, FittedODE] begin
    using ADTypes: AutoReverseDiff
    using SciMLSensitivity: SciMLSensitivity

    limited(maxiters) = process(leave!, (0.0, 6.0); maxiters)
    total(solve, z) = sum(_ode_incidence(solve, z[1:2], z[3:4], 7))
    at = [0.9, 0.1, 0.5, 0.2]
    whole, short = limited(1000), limited(1)
    @test total(short, at) == Inf
    value, gradient = DI.value_and_gradient(
        z -> total(whole, z), AutoReverseDiff(), at
    )
    @test value ≈ total(whole, at) rtol = 1.0e-6
    want = only(grad(central_fdm(5, 1), z -> total(whole, z), at))
    @test gradient ≈ want rtol = 1.0e-4
    @test first(
        DI.value_and_gradient(z -> total(short, z), AutoReverseDiff(), at)
    ) == Inf
end

@testsnippet FittedODE begin
    using ADTypes: AutoEnzyme, AutoMooncake, AutoMooncakeForward
    using ComposableTuringIDModels: AbstractPriorModel, ODEProcess,
        _ode_incidence
    using Enzyme: Const, Forward, Reverse, set_runtime_activity
    using FiniteDifferences: central_fdm, grad
    using SciMLBase: FullSpecialize, ODEFunction, ODEProblem
    import DifferentiationInterface as DI

    enzyme(mode) = AutoEnzyme(;
        mode = set_runtime_activity(mode), function_annotation = Const
    )
    backends = (
        enzyme(Forward), enzyme(Reverse), AutoMooncake(), AutoMooncakeForward(),
    )

    struct Fitted{P} <: AbstractPriorModel
        prob::P
    end
    function leave!(du, u, p, t)
        du[1] = -p[1] * u[1]
        du[2] = p[1] * u[1] - p[2] * u[2]
        return nothing
    end
    process(f!, tspan; sol2infs = sol -> sol[2, :], options...) = ODEProcess(;
        params = Fitted(
            ODEProblem(ODEFunction{true, FullSpecialize}(f!), ones(2), tspan)
        ), sol2infs,
        solver_options = (;
            saveat = 1.0, reltol = 1.0e-11, abstol = 1.0e-11, options...,
        )
    )
end

# A network from Catalyst has items of its own and is not in the registry, as
# every backend's job would then load Catalyst and ModelingToolkit.
@testsnippet NetworkGradient begin
    using Catalyst: @reaction_network
    using ComposableTuringIDModels, Distributions
    using DynamicPPL: LinkAll, LogDensityFunction, getlogjoint_internal
    using FiniteDifferences: central_fdm, grad
    import LogDensityProblems as LDP, ModelingToolkit, SciMLSensitivity

    # The species are given out of order, and one of them is fixed.
    sir = @reaction_network begin
        β, S + I --> 2I
        γ, I --> R
    end
    network = CatalystODEParams(
        sir;
        tspan = (0.0, 15.0),
        u0_priors = [sir.R => 0.0, sir.I => Beta(1, 99), sir.S => Beta(99, 1)],
        p_priors = [
            sir.γ => LogNormal(-1.6, 0.05), sir.β => LogNormal(-0.7, 0.05),
        ]
    )
    # Built in a function, as `sol2infs` then holds what it reads by.
    infections(infected) = ODEProcess(;
        params = network, sol2infs = sol -> 1000 .* sol[infected, :],
        solver_options = (; saveat = 1.0, reltol = 1.0e-10, abstol = 1.0e-10)
    )
    counts = [10, 13, 18, 24, 31, 42, 55, 71, 90, 112, 135, 157, 178, 195]
    posterior = as_turing_model(
        IDModel(infections(sir.I), PoissonError()), [counts; 207; 213], 16
    )
    density(; adtype...) =
        LogDensityFunction(
        posterior, getlogjoint_internal, LinkAll(); adtype...
    )
    function test_network(name)
        named = filter(b -> b.name == name, ADFixtures.backends())
        adtype = only(named).backend
        at = [-4.0, 4.0, -1.6, -0.7]
        want = only(
            grad(central_fdm(5, 1), x -> LDP.logdensity(density(), x), at)
        )
        value, found = LDP.logdensity_and_gradient(density(; adtype), at)
        @test value ≈ LDP.logdensity(density(), at)
        return @test found ≈ want rtol = 1.0e-5
    end
end

@testitem "ForwardDiff through a Catalyst network" tags = [:ad, :forwarddiff] setup = [ADHelpers, NetworkGradient] begin
    test_network("ForwardDiff")
end

@testitem "compiled ReverseDiff through a Catalyst network" tags = [:ad, :reversediff_compiled] setup = [ADHelpers, NetworkGradient] begin
    test_network("ReverseDiff (compiled)")
end

@testitem "ReverseDiff through a Catalyst network" tags = [:ad, :reversediff] setup = [ADHelpers, NetworkGradient] begin
    test_network("ReverseDiff (tape)")
end

@testitem "Mooncake reverse through a Catalyst network" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers, NetworkGradient] begin
    test_network("Mooncake reverse")
end

@testitem "Mooncake forward through a Catalyst network" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers, NetworkGradient] begin
    test_network("Mooncake forward")
end

@testitem "Enzyme reverse through a Catalyst network" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers, NetworkGradient] begin
    test_network("Enzyme reverse (runtime activity)")
end

@testitem "Enzyme forward through a Catalyst network" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers, NetworkGradient] begin
    test_network("Enzyme forward (runtime activity)")
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    test_working_backend("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    test_working_backend("Mooncake forward")
end

# Enzyme refuses a `Union` array inside a gradient, and that error is wanted.
# When `concrete_observations` is changed so that Enzyme compiles it, forward
# mode gives [50, 76] for `inside`, where the slopes are [-16, 10], and says
# nothing. Before allowing Enzyme here, check that number.
# Data prepared before the gradient, as in an `IDModel`, work on every backend.
@testitem "data with gaps can be prepared inside a gradient" tags = [:ad, :forwarddiff, :reversediff, :reversediff_compiled, :mooncake, :mooncake_forward, :mooncake_reverse, :enzyme, :enzyme_forward, :enzyme_reverse] setup = [ADHelpers] begin
    using ADTypes: AutoEnzyme, AutoForwardDiff, AutoMooncake,
        AutoMooncakeForward, AutoReverseDiff
    using ComposableTuringIDModels: concrete_observations
    using Enzyme: Const, Forward, Reverse, set_runtime_activity
    using Enzyme.Compiler: IllegalTypeAnalysisException
    import DifferentiationInterface as DI

    function score(level, y)
        data = concrete_observations(y)
        return sum(eachindex(data.value)) do i
            data.present[i] ? (level - 2 * data.value[i])^2 : zero(level)
        end
    end
    y = Union{Missing, Float64}[1.0, missing, 3.0]
    beside(x) = score(x[1], y)
    inside(x) = score(x[1], Union{Missing, eltype(x)}[x[2], missing, 3.0])
    enzyme(mode) = AutoEnzyme(;
        mode = set_runtime_activity(mode), function_annotation = Const
    )
    for (f, want) in ((beside, [-14.0, 0.0]), (inside, [-16.0, 10.0]))
        for backend in (
                AutoForwardDiff(), AutoReverseDiff(),
                AutoReverseDiff(; compile = true),
                AutoMooncake(), AutoMooncakeForward(),
            )
            @test DI.gradient(f, backend, [0.5, 1.5]) ≈ want
        end
        for mode in (Forward, Reverse)
            @test_throws IllegalTypeAnalysisException DI.gradient(
                f, enzyme(mode), [0.5, 1.5]
            )
        end
    end
end

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags = [:ad, :forwarddiff] \
#     setup = [ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end
