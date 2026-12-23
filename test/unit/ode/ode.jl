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
