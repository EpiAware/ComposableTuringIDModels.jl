# The error models given by a mean and a spread: `ObservationError` and the two
# families with a name of their own.

@testitem "a moment error model has the mean and spread it states" setup = [Common] begin
    using ComposableTuringIDModels: observation_error

    prior = truncated(Normal(0, 0.25); lower = 0)
    lognormal = LogNormalError()
    @test lognormal.cv isa Truncated
    @test NormalError().std isa Truncated
    # The spread is a standard deviation, or a fraction of the mean when the
    # error is relative.
    for (model, relative) in (
            (ObservationError(Normal; sd = prior), false),
            (NormalError(), false),
            (ObservationError(LogNormal; sd = prior, relative = true), true),
            (ObservationError(Gamma; sd = prior, relative = true), true),
            (lognormal, true),
        )
        for Y_t in (1.0, 100.0, 1.0e4), spread in (0.05, 0.2, 1.5)
            d = observation_error(model, Y_t, spread)
            @test mean(d) ≈ Y_t rtol = 1.0e-10
            @test std(d) ≈ (relative ? spread * Y_t : spread) rtol = 1.0e-10
        end
        # It runs once per day inside the differentiated log density.
        inferred = only(
            Base.return_types(
                observation_error, (typeof(model), Float64, Float64)
            )
        )
        @test isconcretetype(inferred) || inferred isa Union
    end
    @test Base.isdispatchelem(
        fieldtype(typeof(ObservationError(LogNormal)), :dist)
    )

    # The named families are the generic one.
    generic = ObservationError(LogNormal; sd = lognormal.cv, relative = true)
    @test observation_error(generic, 100.0, 0.2) ==
        observation_error(lognormal, 100.0, 0.2)
    @test observation_error(NormalError(), 10.0, 2.0) == Normal(10.0, 2.0)
end

@testitem "a moment error model draws its spread by name" setup = [Common] begin
    positive = TransformLatentModel(HierarchicalNormal(), x -> exp.(x))
    relative(sd) = ObservationError(LogNormal; sd, relative = true)
    model(obs) = as_turing_model(obs, missing, fill(100.0, 6))
    constant = truncated(Normal(0, 0.25); lower = 0)
    for (obs, name) in (
            (relative(constant), "σ"), (LogNormalError(), "cv"),
            (NormalError(), "σ"),
        )
        @test any(contains(name), variables(model(obs)))
    end
    for obs in (relative(constant), LogNormalError())
        y = model(obs)(Xoshiro(1)).y_t
        @test length(y) == 6
        @test all(>(0), y)
    end

    # A process gives each day its own spread, and has to keep it positive.
    drawn = rand(Xoshiro(1), model(relative(positive)))
    @test length(drawn[@varname(σ.ϵ_t)]) == 6
    @test_throws ArgumentError rand(
        Xoshiro(1), model(relative(HierarchicalNormal()))
    )
end

@testitem "a moment error model rejects a bad proposal without an error" setup = [Common] begin
    using ComposableTuringIDModels: observation_error

    # What a sampler that has wandered can propose: a ratio that overflows, a
    # mean that is not finite and a spread that is not positive.
    for (model, Y_t, spread) in (
            (LogNormalError(), 100.0, 10 * sqrt(floatmax(Float64))),
            (LogNormalError(), Inf, 0.2), (LogNormalError(), NaN, 0.2),
            (LogNormalError(), 100.0, -0.2), (LogNormalError(), -100.0, 0.2),
            (NormalError(), 10.0, Inf),
        )
        d = observation_error(model, Y_t, spread)
        @test logpdf(d, 9.0) == -Inf
        # It has no value to draw.
        @test_throws ArgumentError rand(d)
    end
end

@testitem "a moment error model scores and differentiates a series" setup = [Common, LogDensities] begin
    using ForwardDiff: gradient

    y = [95.0, 104.0, 99.0, 110.0, 88.0]
    for obs in (LogNormalError(), ObservationError(Gamma; relative = true))
        density, x = log_density(as_turing_model(obs, y, fill(100.0, 5)))
        @test isfinite(LDP.logdensity(density, x))
        g = gradient(v -> LDP.logdensity(density, v), x)
        @test all(isfinite, g)
        @test !all(iszero, g)
    end
end
