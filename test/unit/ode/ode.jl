# Infections from the solution of an ordinary differential equation.

@testsnippet Compartments begin
    using LogExpFunctions: softplus
    using OrdinaryDiffEq

    rates = (;
        infectiousness = LogNormal(log(0.3), 0.05),
        recovery_rate = LogNormal(log(0.1), 0.05),
        initial_prop_infected = Beta(1, 99),
    )
    sir(; tspan = (0.0, 30.0)) = SIRParams(; tspan, rates...)
    seir(; tspan = (0.0, 30.0)) = SEIRParams(;
        tspan, incubation_rate = LogNormal(log(0.1), 0.05), rates...
    )
end

@testitem "the ODE models draw where they start and their rates" setup = [Common, Compartments] begin
    for (params, states, names) in (
            (sir(), 3, ["β", "γ"]), (seir(), 4, ["β", "α", "γ"]),
        )
        model = as_turing_model(params, nothing)
        u0, p = model(Xoshiro(61))
        @test length(u0) == states
        @test sum(u0) ≈ 1
        @test length(p) == length(names)
        @test names ⊆ variables(model)
    end
end

@testitem "an ODEProcess solves its model into infections" setup = [Common, Compartments] begin
    process = ODEProcess(;
        params = sir(; tspan = (0.0, 100.0)),
        sol2infs = sol -> softplus.(1000.0 .* sol[2, :]),
        solver_options = Dict(:saveat => 1.0)
    )
    model = as_turing_model(process, nothing)
    out = model(Xoshiro(62))
    @test length(out.I_t) == 101
    @test all(>=(0), out.I_t)
    # It has no latent path.
    @test isnothing(out.Z_t)
    @test ["β", "γ"] ⊆ variables(model)
end

@testitem "an ODE solved for other days than the data is refused" setup = [Common] begin
    solved = ODEProcess(;
        params = SIRParams(;
            tspan = (0.0, 9.0), infectiousness = LogNormal(log(0.4), 0.1),
            recovery_rate = LogNormal(log(0.1), 0.1),
            initial_prop_infected = Beta(2, 98)
        ), sol2infs = sol -> 1.0e3 .* sol[2, :]
    )
    counts = IDModel(solved, PoissonError())
    @test length(simulate(counts, fill(5, 10)).I_t) == 10
    for n in (4, 14)
        @test_throws "gave 10 time points" simulate(counts, fill(5, n))
        @test_throws "observations need $n" simulate(counts, fill(5, n))
    end
    # A delay needs days before the first observation too.
    delayed = IDModel(solved, LatentDelay(PoissonError(), [0.5, 0.3, 0.2]))
    @test_throws "need 12" simulate(delayed, fill(5, 10))
    @test length(simulate(delayed, fill(5, 8)).expected_y_t) == 8
end

@testitem "a solve that is not finished rejects the draw" setup = [Common, LogDensities] begin
    using ForwardDiff

    solved(maxiters) = ODEProcess(;
        params = SIRParams(;
            tspan = (0.0, 9.0), infectiousness = LogNormal(log(0.4), 0.1),
            recovery_rate = LogNormal(log(0.1), 0.1),
            initial_prop_infected = Beta(2, 98)
        ), sol2infs = sol -> 1.0e3 .* sol[2, :],
        solver_options = (; saveat = 1.0, maxiters)
    )
    for obs in (
            PoissonError(), NegativeBinomialError(),
            LatentDelay(PoissonError(), [0.5, 0.0, 0.5]),
        )
        n = obs isa LatentDelay ? 8 : 10
        density(maxiters) = first(
            log_density(
                as_turing_model(IDModel(solved(maxiters), obs), fill(5, n))
            )
        )
        x = zeros(LDP.dimension(density(3))) .- 1
        @test LDP.logdensity(density(3), x) == -Inf
        # The same draw, in a solve with room to finish.
        whole = Base.Fix1(LDP.logdensity, density(10_000))
        @test isfinite(whole(x))
        @test all(isfinite, ForwardDiff.gradient(whole, x))
    end
end
