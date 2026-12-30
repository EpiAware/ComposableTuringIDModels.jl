# The Catalyst extension: `CatalystODEParams` over any reaction network.

@testsnippet Networks begin
    using Catalyst, ModelingToolkit, OrdinaryDiffEq
    using LogExpFunctions: softplus

    sir = @reaction_network begin
        β, S + I --> 2I
        γ, I --> R
    end
    seir = @reaction_network begin
        β, S + I --> E + I
        α, E --> I
        γ, I --> R
    end
    β_prior = LogNormal(log(0.3), 0.05)
    γ_prior = LogNormal(log(0.1), 0.05)
    # The SIR network, with the starting value of R fixed.
    sir_params(;
        u0_priors = [sir.S => Beta(99, 1), sir.I => Beta(1, 99), sir.R => 0.0],
        p_priors = [sir.β => β_prior, sir.γ => γ_prior]
    ) = CatalystODEParams(sir; tspan = (0.0, 30.0), u0_priors, p_priors)
    # The infectious share of a network, or a function of it, day by day.
    process(params, I, f = identity) = ODEProcess(;
        params, sol2infs = sol -> f(sol[I, :]),
        solver_options = Dict(:saveat => 1.0)
    )
end

@testitem "CatalystODEParams needs Catalyst and a prior for everything" setup = [Common, Networks] begin
    @test !isnothing(
        Base.get_extension(C, :ComposableTuringIDModelsCatalystExt)
    )
    @test Base.isexported(C, :CatalystODEParams)
    @test_throws ArgumentError CatalystODEParams(
        :not_a_reaction_system;
        tspan = (0.0, 1.0), u0_priors = [], p_priors = []
    )
    @test_throws ArgumentError sir_params(;
        u0_priors = [sir.S => Beta(99, 1), sir.I => Beta(1, 99)]
    )
end

@testitem "CatalystODEParams draws its network's values by name" setup = [Common, Networks] begin
    model = as_turing_model(sir_params(), nothing)
    u0, p = model(Xoshiro(101))
    @test length(u0) == 3
    @test length(p) == 2
    # What is fixed is passed through and not drawn.
    @test 0.0 in u0
    @test Set(variables(model)) == Set(["S", "I", "β", "γ"])
    @test ["ode.β", "ode.γ"] ⊆ variables(prefix(model, :ode))

    # A conditioned rate is scored against its prior and a fixed one is not.
    for (pinned, score) in (
            (condition(model, (β = 0.25,)), logpdf(β_prior, 0.25)),
            (fix(model, (β = 0.25,)), 0.0),
        )
        @test 0.25 in pinned()[2]
        @test !("β" in variables(pinned))
        likelihood = DynamicPPL.getlogp(VarInfo(pinned)).loglikelihood
        @test likelihood ≈ score
    end
end

@testitem "a Catalyst SEIR matches the one written by hand" setup = [Common, Networks] begin
    tspan = (0.0, 60.0)
    β, α, γ, infected = 0.31, 0.095, 0.105, 0.02
    catalyst = CatalystODEParams(
        seir;
        tspan,
        u0_priors = [
            seir.S => 1.0 - infected, seir.E => infected * γ / (α + γ),
            seir.I => infected * α / (α + γ), seir.R => 0.0,
        ],
        p_priors = [seir.β => β, seir.α => α, seir.γ => γ]
    )
    by_hand = SEIRParams(;
        tspan, infectiousness = Dirac(β), incubation_rate = Dirac(α),
        recovery_rate = Dirac(γ), initial_prop_infected = Dirac(infected)
    )
    other = ODEProcess(;
        params = by_hand, sol2infs = sol -> sol[3, :],
        solver_options = Dict(:saveat => 1.0)
    )
    out = simulate(process(catalyst, seir.I), nothing)
    @test isnothing(out.Z_t)
    @test length(out.I_t) == 61
    # The two solutions differ by about 3.5e-9.
    @test out.I_t ≈ simulate(other, nothing).I_t atol = 1.0e-7
end

@testitem "a network's species are read by name in any order" setup = [Common, Networks] begin
    fixed = (β = 0.4, γ = 0.15, S = 0.97, I = 0.03, R = 0.0)
    u0 = [sir.S => fixed.S, sir.I => fixed.I, sir.R => fixed.R]
    p = [sir.β => fixed.β, sir.γ => fixed.γ]
    path(sol2infs; u0_priors = u0, p_priors = p) = simulate(
        ODEProcess(; params = sir_params(; u0_priors, p_priors), sol2infs),
        nothing
    ).I_t

    infected = path(sol -> sol[sir.I, :])
    @test path(
        sol -> sol[sir.I, :]; u0_priors = reverse(u0), p_priors = reverse(p)
    ) == infected
    for read in (sol -> sol[:I, :], sol -> sol[sir.I], sol -> sol[2, :])
        @test path(read) == infected
    end
    # The whole population stays at one.
    @test path(sol -> vec(sum(sol[[sir.S, sir.I, sir.R], :]; dims = 1))) ≈
        ones(length(infected))
    @test path(sol -> sol.t) == 0:30
    @test path(sol -> [sol[sir.I, end]]) == infected[[end]]
    @test_throws "by the name of a species" path(sol -> sol[sir.S + sir.I, :])
    @test_throws "by the name of a species" path(sol -> sol[:Q, :])
end

@testitem "a network keeps its events and its whole numbers" setup = [Common, Networks] begin
    # Two in five of the susceptible are vaccinated on day 5.
    vaccinated = @reaction_network begin
        @parameters β γ
        @discrete_events [5.0] => [S => 0.6 * S]
        β, S + I --> 2I
        γ, I --> R
    end
    run(network; more = []) = simulate(
        process(
            CatalystODEParams(
                network;
                tspan = (0.0, 30.0),
                u0_priors = [
                    network.S => 0.97, network.I => 0.03, network.R => 0.0,
                ],
                p_priors = [network.β => 0.4, network.γ => 0.15, more...]
            ), network.I
        ), nothing
    ).I_t
    plain, changed = run(sir), run(vaccinated)
    @test changed[1:5] ≈ plain[1:5] rtol = 1.0e-5
    @test maximum(changed) < 0.8 * maximum(plain)

    stages = @reaction_network begin
        @parameters n::Int
        β, S + I --> 2I
        n * γ / 2, I --> R
    end
    @test run(stages; more = [stages.n => 2]) ≈ plain rtol = 1.0e-5
    @test_throws "can only be fixed" run(
        stages; more = [stages.n => Poisson(2)]
    )
end

@testitem "a Catalyst model samples under ForwardDiff NUTS" tags = [:forwarddiff] setup = [Common, Networks] begin
    using Turing
    Random.seed!(103)

    N, days = 763, 14
    params = CatalystODEParams(
        seir;
        tspan = (0.0, Float64(days)),
        u0_priors = [
            seir.S => 0.99, seir.E => Beta(2, 200), seir.I => Beta(2, 200),
            seir.R => 0.0,
        ],
        p_priors = [
            seir.β => LogNormal(-0.5, 0.4), seir.α => Gamma(8, 0.05),
            seir.γ => Gamma(8, 0.03125),
        ]
    )
    model = IDModel(
        process(params, seir.I),
        TransformObservationModel(PoissonError(), x -> softplus.(N .* x))
    )
    y = simulate(model, missing, days + 1).generated_y_t
    @test length(y) == days + 1
    # Setting the problem up again has to carry the derivatives.
    chain = sample(
        as_turing_model(model, y, days + 1),
        NUTS(; adtype = Turing.AutoForwardDiff()), 20; progress = false
    )
    draws = vec(chain[@varname(β)])
    @test length(draws) == 20
    @test all(isfinite, draws)
end

@testitem "CatalystODEParams rebuilds to itself and takes a set field" setup = [Common, Networks] begin
    using Accessors: Accessors

    # `test/unit/base/reconstruction.jl` checks this for every component that
    # does not need an extension.
    params = sir_params()
    faster = sir_params(;
        p_priors = [
            sir.β => LogNormal(log(0.5), 0.05),
            sir.γ => LogNormal(log(0.2), 0.05),
        ]
    ).p_specs
    same = Accessors.modify(identity, params, Accessors.Properties())
    set = Accessors.set(params, Accessors.PropertyLens{:p_specs}(), faster)
    for (rebuilt, p_specs) in ((same, params.p_specs), (set, faster))
        @test typeof(rebuilt) === typeof(params)
        @test rebuilt.p_specs == p_specs
        @test rebuilt.u0_specs == params.u0_specs
        # The problem comes from the network and not from the priors.
        @test rebuilt.prob === params.prob
    end
end
