@testitem "LatentSeries follows the equation of its model" setup = [Common] begin
    using ComposableTimeSeries: AR, ARIMA, Differencing, MA

    ϵ = [0.5, -0.2, 0.3, 0.1]
    # The path at known values of everything drawn.
    path(series, n; priors = (;), values...) = fix(
        as_turing_model(
            LatentSeries(series; ϵ_t = IID(Normal()), priors...), n
        ); values...
    )()

    z = path(AR(2), 6; φ = [0.6, 0.2], init = [1.0, 2.0], ϵ_t = ϵ)
    @test z[1:2] == [1, 2]
    @test all(3:6) do t
        z[t] ≈ 0.6 * z[t - 1] + 0.2 * z[t - 2] + ϵ[t - 2]
    end
    # Innovations before the start of a moving average are zero.
    @test path(MA(2), 4; θ = [0.5, 0.25], ϵ_t = ϵ) ≈ [
        ϵ[1], ϵ[2] + 0.5ϵ[1], ϵ[3] + 0.5ϵ[2] + 0.25ϵ[1],
        ϵ[4] + 0.5ϵ[3] + 0.25ϵ[2],
    ]
    @test path(RandomWalk(), 5; init = [1.0], ϵ_t = ϵ) ≈ cumsum([1.0; ϵ])
    # Twice differenced draws sum back to the path from its first two values.
    @test path(Differencing(2), 6; init = [1.0, 1.5], ϵ_t = ϵ) ≈
        1 .+ cumsum([0; cumsum([0.5; ϵ])])

    # An autoregression of the differences, which starts from two of them, with
    # a moving average of the noise.
    differences = path(
        AR(2), 5; φ = [0.6, 0.2], init = [0.1, 0.2],
        ϵ_t = [ϵ[1], ϵ[2] + 0.5ϵ[1], ϵ[3] + 0.5ϵ[2]]
    )
    @test path(
        ARIMA(2, 1, 1), 6; φ = [0.6, 0.2], θ = [0.5], ϵ_t = ϵ[1:3],
        init1 = [0.1, 0.2], init2 = [5.0]
    ) ≈ cumsum([5.0; differences])

    # A coefficient that is a process has a value for each step.
    φ = [0.5, -0.5, 0.9]
    z = path(
        AR(1), 4; priors = (; φ = IID(Normal())), φ = (; ϵ_t = φ), init = [1.0],
        ϵ_t = ϵ[1:3]
    )
    @test z[2:4] ≈ φ .* z[1:3] .+ ϵ[1:3]
end

@testitem "a LatentSeries starts with the values drawn from init" setup = [Common] begin
    using ComposableTimeSeries: AR, ARIMA, Differencing, DummySeasonal, MA,
        SeasonalAR, chain

    at(values...) = [Dirac(float(v)) for v in values]
    path(series, n; init, priors...) = simulate(
        LatentSeries(series; init, ϵ_t = FixedIntercept(0.0), priors...), n
    )
    # With no noise each series continues from its first values by its own rule.
    @test path(Differencing(2), 5; init = at(5, 1)) == [5, 1, -3, -7, -11]
    @test path(Differencing(3), 5; init = at(1, 4, 9)) == [1, 4, 9, 16, 25]
    @test path(Differencing(1; period = 3), 7; init = at(5, 1, 2)) ==
        [5, 1, 2, 5, 1, 2, 5]
    @test path(DummySeasonal(3), 7; init = at(5, 1)) == [5, 1, -6, 5, 1, -6, 5]
    @test path(AR(2), 4; init = at(4, 8), φ = at(0.5, 0.25)) == [4, 8, 5, 4.5]
    @test path(SeasonalAR(1, 2), 6; init = at(4, 8), Φ = at(0.5)) ==
        [4, 8, 2, 4, 1, 2]
    # The differences follow an autoregression that starts at 4.
    @test path(
        ARIMA(1, 1, 0), 5; init = (at(4), at(10)), φ = at(0.5)
    ) == [10, 14, 16, 17, 17.5]
    @test path(
        ARIMA(1, 2, 0), 5; init = (at(4), at(10, 11)), φ = at(0.5)
    ) == [10, 11, 16, 23, 31]

    # A chain takes them block by block, and its stored form again.
    given = ([Normal(1, 1), Normal(2, 1)], [Normal(3, 1)])
    latent = LatentSeries(ARIMA(2, 1, 1); init = given)
    @test latent.init == (nothing, given[1], only(given[2]))
    rebuilt = LatentSeries(
        latent.series, latent.priors, latent.init, latent.ϵ_t
    )
    @test rebuilt.init == latent.init
    @test_throws "2 for AR, then 1 for Differencing" LatentSeries(
        ARIMA(2, 1, 1); init = [Normal(), Normal()]
    )
    # A moving average after an autoregression reads its starting values.
    after = LatentSeries(chain(AR(2), MA(2; noise = false)))
    @test length(simulate(after, 9)) == 9
end

@testitem "LatentSeries has default priors and takes one at a time" setup = [Common] begin
    using ComposableTimeSeries: AR, ARIMA, MA

    names(m, n = 10) = Set(variables(as_turing_model(m, n)))
    noise = ["std", "ϵ_t"]
    @test names(walk()) == Set(["init"; noise])
    @test names(LatentSeries(AR(2))) == Set(["φ"; "init"; noise])
    @test names(LatentSeries(MA(1))) == Set(["θ"; noise])
    # A chain numbers the starting values of its blocks.
    @test names(LatentSeries(ARIMA(2, 1, 1))) ==
        Set(["θ"; "φ"; "init1"; "init2"; noise])

    prior = truncated(Normal(0.0, 0.05), 0, 1)
    @test LatentSeries(AR(2)).priors == (; φ = filldist(prior, 2))
    @test LatentSeries(AR(1)).priors == (; φ = prior)
    @test mean(LatentSeries(MA(1)).priors.θ) ≈ 0 atol = 1.0e-12
    @test LatentSeries(AR(1)).init == (Normal(),)
    mine = [Normal(0.8, 0.05), Normal(0.1, 0.05)]
    changed = LatentSeries(AR(2); φ = mine)
    @test changed.priors == (; φ = mine)
    @test changed.init == (filldist(Normal(), 2),)

    # A constant coefficient is one draw at any length.
    coefficients(φ, n) = filter(
        startswith("φ"), names(LatentSeries(AR(1); φ), n)
    )
    @test coefficients(Normal(), 10) == coefficients(Normal(), 100) ==
        Set(["φ"])
    @test length(coefficients(walk(), 10)) > 1
end

@testitem "One prior for several values draws as a vector of them does" setup = [Common, LogDensities] begin
    using ComposableTimeSeries: AR, MA

    alone = truncated(Normal(0.0, 0.05), 0, 1)
    signed = truncated(Normal(0.0, 0.05), -1, 1)
    start = truncated(Normal(3.0, 0.5); lower = 0)
    seeds(initialisation) = as_turing_model(
        DirectInfections(; Z = Replicate(walk(); n_strata = 3), initialisation),
        (3, 8)
    )
    series(m) = as_turing_model(m, 8)
    function same_model(model, listed)
        @test variables(model) == variables(listed)
        @test rand(Xoshiro(1), model) == rand(Xoshiro(1), listed)
        density, x = log_density(model)
        @test LDP.logdensity(density, x) ≈
            LDP.logdensity(first(log_density(listed)), x)
    end
    for (model, listed) in (
            (LatentSeries(AR(2)), LatentSeries(AR(2); φ = fill(alone, 2))),
            (LatentSeries(AR(3)), LatentSeries(AR(3); φ = fill(alone, 3))),
            (LatentSeries(MA(2)), LatentSeries(MA(2); θ = fill(signed, 2))),
            (
                LatentSeries(AR(2); init = start),
                LatentSeries(AR(2); init = fill(start, 2)),
            ),
        )
        same_model(series(model), series(listed))
    end
    same_model(seeds(filldist(start, 3)), seeds(fill(start, 3)))
end

@testitem "LatentSeries refuses priors and series it cannot use" setup = [Common] begin
    import ComposableTimeSeries as TS
    using ComposableTimeSeries: AR, MA, SeasonalAR

    @test_throws "φ" LatentSeries(AR(1); ψ = Normal())
    @test_throws "2 for AR" LatentSeries(AR(2); init = [Normal()])
    @test_throws "needs 2 priors" LatentSeries(AR(2); φ = [Normal()])
    @test_throws "3 starting values" simulate(LatentSeries(AR(3)), 2)
    @test_throws "only a single one can change" LatentSeries(AR(2); φ = walk())
    @test_throws "`Φ` cannot change over time" LatentSeries(
        SeasonalAR(1, 7); Φ = walk()
    )
    # Two blocks of a chain cannot share a parameter.
    @test_throws "share a parameter name" LatentSeries(
        TS.chain(AR(1), AR(1; noise = false))
    )
    for series in (
            TS.LocalTrend(), TS.ETS(:A, :N, :N), TS.VAR(1, 2),
            TS.Covariates(1), TS.GARCH(1, 1), TS.INGARCH(1, 1),
            TS.IntegratedRandomWalk(2),
            TS.add(; level = AR(1), trend = RandomWalk()),
            TS.replicate(AR(1), 2), TS.HSGP(x -> exp(-x^2); m = 3, n = 20),
        )
        @test_throws "LatentSeries cannot run a" LatentSeries(series)
    end
    # A prior near 1.5 would give an explosive path whatever the option says.
    for series in (
            AR(1; stationary = true), TS.ARIMA(1, 1, 0; stationary = true),
            SeasonalAR(1, 7; stationary = true),
        )
        @test_throws "`stationary = true` has no effect" LatentSeries(series)
    end
    @test_throws "`invertible = true` has no effect" LatentSeries(
        MA(1; invertible = true)
    )
end

@testitem "LatentSeries has an inferred log density" setup = [Common, LogDensities] begin
    using ComposableTimeSeries: AR, ARIMA, Differencing, MA

    changing = LatentSeries(AR(1); φ = walk())
    for latent in (
            LatentSeries(AR(2)), LatentSeries(MA(1)), walk(),
            LatentSeries(ARIMA(2, 1, 1)), LatentSeries(Differencing(2)),
            LatentSeries(AR(1); φ = IID(Normal())),
            # One series inside another, as a coefficient or as innovations.
            changing, LatentSeries(AR(1); φ = LatentSeries(AR(1))),
            LatentSeries(Differencing(1); ϵ_t = LatentSeries(ARIMA(1, 1, 1))),
            walk(; ϵ_t = TransformLatentModel(changing, x -> x ./ 2)),
        )
        density, x = log_density(as_turing_model(latent, 8))
        @test isfinite(@inferred LDP.logdensity(density, x))
    end
end

@testitem "LatentSeries recovers a changing coefficient" tags = [:sample] setup = [Common] begin
    using ComposableTimeSeries: AR
    using Turing, Statistics
    Random.seed!(80)
    # The coefficient falls through zero.
    n = 50
    ρ = 0.85 .- 1.15 .* range(0, 1; length = n - 1)
    z = zeros(n)
    z[1] = randn()
    for t in 2:n
        z[t] = ρ[t - 1] * z[t - 1] + 0.3 * randn()
    end
    damping = RecordExpectedLatent(
        TransformLatentModel(walk(), u -> tanh.(u))
    )
    @model function observe_path(z, n)
        latent ~ as_turing_submodel(LatentSeries(AR(1); φ = damping), n)
        for t in 1:n
            z[t] ~ Normal(latent[t], 0.1)
        end
    end
    sampler = NUTS(0.8; max_depth = 6, adtype = Turing.AutoForwardDiff())
    chain = sample(observe_path(z, n), sampler, 100; progress = false)
    draws = stack(vec(chain[@varname(φ.exp_latent)]))
    @test size(draws, 1) == n - 1
    @test cor(vec(mean(draws; dims = 2)), ρ) > 0.6
end

@testitem "a sampler moves the average of a series and nothing else changes" setup = [Common, LogDensities] begin
    using ComposableTimeSeries: AR, ARIMA, Differencing
    using DynamicPPL: InitFromParams, UnlinkAll
    using Statistics: mean, var

    n = 9
    for (series, first_value) in (
            RandomWalk() => @varname(init), Differencing(1) => @varname(init),
            ARIMA(1, 1, 1) => @varname(init2),
        )
        moved, plain = map((true, false)) do around_average
            as_turing_model(LatentSeries(series; around_average), n)
        end
        drawn = rand(Xoshiro(1), moved)
        @test Set(keys(drawn)) == Set(keys(rand(plain)))
        @test logjoint(moved, drawn) ≈ logjoint(plain, drawn)
        path = fix(moved, drawn)()
        @test path ≈ fix(plain, drawn)()

        # One draw has the same density for both samplers. In place of the
        # first value, one of them moves the average of the path.
        function linked(model)
            density = LogDensityFunction(model, getlogjoint_internal, LinkAll())
            info = last(
                DynamicPPL.init!!(
                    model, VarInfo(), InitFromParams(drawn), LinkAll()
                )
            )
            at = info[:]
            return LDP.logdensity(density, at), at
        end
        (at_moved, x), (at_plain, y) = linked(moved), linked(plain)
        @test at_moved ≈ at_plain
        # The variables are in another order, so the one that differs is found
        # by its value.
        differs(at, from) = only(filter(v -> !any(≈(v), from), at))
        @test differs(x, y) ≈ mean(path)
        @test differs(y, x) ≈ drawn[first_value]
    end

    # The order of the draws, which a random seed depends on.
    order(a) = variables(as_turing_model(walk(; around_average = a), n))
    @test order(true) == ["std", "ϵ_t", "init"]
    @test order(false) == ["init", "std", "ϵ_t"]
    @test variables(as_turing_model(walk(), n)) == order(false)

    # A prior with a bound, one of whole numbers, and a series with no level are
    # sampled as they are.
    for same in (
            a -> LatentSeries(RandomWalk(); init = Gamma(), around_average = a),
            a -> LatentSeries(
                RandomWalk(); init = Dirac(0.0), around_average = a
            ),
            a -> LatentSeries(AR(1); around_average = a),
            a -> LatentSeries(Differencing(2); around_average = a),
        )
        on, off = map(a -> as_turing_model(same(a), n), (true, false))
        density, x = log_density(on)
        @test LDP.logdensity(density, x) ≈
            LDP.logdensity(first(log_density(off)), x)
        @test collect(keys(rand(on))) == collect(keys(rand(off)))
    end

    # The wrapped prior reads as the prior.
    prior = Normal(1.0, 2.0)
    around = C._SampledAround(prior, 2.0)
    @test insupport(around, 0.5)
    @test !insupport(around, NaN)
    @test (mean(around), var(around)) == (mean(prior), var(prior))
    @test cdf(around, 0.3) == cdf(prior, 0.3)
    @test quantile(around, 0.3) == quantile(prior, 0.3)

    # The first value can still be fixed.
    held = fix(
        as_turing_model(walk(; around_average = true), n), (; init = 3.0)
    )
    @test first(held()) == 3.0
end

@testitem "a random walk is sampled with ESS" setup = [Common] begin
    using LinearAlgebra: I
    using Turing: ESS, sample

    @model function seen(series, y)
        path ~ to_submodel(as_turing_model(series, length(y)), false)
        y ~ MvNormal(path, I)
    end
    series = LatentSeries(
        RandomWalk(); init = Normal(), ϵ_t = IID(Normal())
    )
    chain = sample(
        Xoshiro(1), seen(series, zeros(5)), ESS(), 5; progress = false
    )
    @test length(unique(chain[@varname(init)])) > 1
end
