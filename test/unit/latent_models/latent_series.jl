@testitem "LatentSeries follows the equation of its model" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID
    using DynamicPPL: fix, @varname
    using ComposableTimeSeries: AR, MA, RandomWalk
    ϵ = [0.5, -0.2, 0.3, 0.1]
    path(m, n; values...) = fix(as_turing_model(m, n); values...)()

    noise = IID(Normal())
    ar = LatentSeries(AR(2); ϵ_t = noise)
    z = path(ar, 6; φ = [0.6, 0.2], init = [1.0, 2.0], ϵ_t = ϵ)
    want = [1.0, 2.0]
    for e in ϵ
        push!(want, 0.6 * want[end] + 0.2 * want[end - 1] + e)
    end
    @test z ≈ want

    # Innovations before the start of a moving average are zero.
    ma = LatentSeries(MA(2); ϵ_t = noise)
    z = path(ma, 4; θ = [0.5, 0.25], ϵ_t = ϵ)
    @test z ≈ [
        ϵ[1], ϵ[2] + 0.5ϵ[1], ϵ[3] + 0.5ϵ[2] + 0.25ϵ[1],
        ϵ[4] + 0.5ϵ[3] + 0.25ϵ[2],
    ]

    walk = LatentSeries(RandomWalk(); ϵ_t = noise)
    @test path(walk, 5; init = [1.0], ϵ_t = ϵ) ≈ cumsum([1.0; ϵ])
end

@testitem "LatentSeries has default priors and takes one at a time" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR, MA
    using DynamicPPL: VarInfo
    names(m) = Set(string.(keys(VarInfo(as_turing_model(m, 10)))))
    @test names(LatentSeries(AR(2))) == Set(["φ", "init", "std", "ϵ_t"])
    @test names(LatentSeries(MA(1))) == Set(["θ", "std", "ϵ_t"])

    prior = truncated(Normal(0.0, 0.05), 0, 1)
    @test LatentSeries(AR(2)).priors == (; φ = fill(prior, 2))
    @test LatentSeries(AR(1)).priors == (; φ = prior)
    @test mean(LatentSeries(AR(1)).priors.φ) ≈ 0.05 * sqrt(2 / π)
    @test mean(LatentSeries(MA(1)).priors.θ) ≈ 0 atol = 1.0e-12
    @test LatentSeries(AR(1)).init == (Normal(),)
    mine = [Normal(0.8, 0.05), Normal(0.1, 0.05)]
    changed = LatentSeries(AR(2); φ = mine)
    @test changed.priors == (; φ = mine)
    @test changed.init == (fill(Normal(), 2),)
end

@testitem "a LatentSeries coefficient can change over time" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID
    using DynamicPPL: fix
    using ComposableTimeSeries: AR
    latent = LatentSeries(AR(1); φ = IID(Normal()), ϵ_t = IID(Normal()))
    φ = [0.5, -0.5, 0.9]
    model = fix(
        as_turing_model(latent, 4); φ = (; ϵ_t = φ), init = [1.0],
        ϵ_t = [0.1, 0.2, 0.3]
    )
    z2 = 0.5 * 1.0 + 0.1
    z3 = -0.5 * z2 + 0.2
    @test model() ≈ [1.0, z2, z3, 0.9 * z3 + 0.3]
end

@testitem "LatentSeries rejects priors its model cannot use" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR, LocalTrend, chain
    @test_throws "φ" LatentSeries(AR(1); ψ = Normal())
    @test_throws "2 for AR" LatentSeries(
        AR(2); init = [Normal()]
    )
    @test_throws "cannot run a LocalTrend" LatentSeries(LocalTrend())
    # Two blocks of a chain cannot share a parameter.
    @test_throws "share a parameter name" LatentSeries(
        chain(AR(1), AR(1; noise = false))
    )
    @test_throws "3 starting values" as_turing_model(LatentSeries(AR(3)), 2)()
    @test_throws "needs 2 priors" LatentSeries(AR(2); φ = [Normal()])
    @test_throws "only a single one can change" LatentSeries(
        AR(2); φ = LatentSeries(AR(1))
    )
end

@testitem "LatentSeries has an inferred log density" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID
    using ComposableTimeSeries: AR, ARIMA, Differencing, MA,
        RandomWalk
    using DynamicPPL: LogDensityFunction, LinkAll, getlogjoint_internal
    import LogDensityProblems as LDP
    for latent in (
            LatentSeries(AR(2)), LatentSeries(MA(1)),
            LatentSeries(RandomWalk()), LatentSeries(ARIMA(2, 1, 1)),
            LatentSeries(AR(1); φ = IID(Normal())),
            LatentSeries(Differencing(2)),
            # One series inside another, as a coefficient or as innovations.
            LatentSeries(AR(1); φ = LatentSeries(RandomWalk())),
            LatentSeries(AR(1); φ = LatentSeries(AR(1))),
            LatentSeries(Differencing(1); ϵ_t = LatentSeries(ARIMA(1, 1, 1))),
            LatentSeries(
                RandomWalk();
                ϵ_t = TransformLatentModel(
                    LatentSeries(AR(1); φ = LatentSeries(RandomWalk())),
                    x -> x ./ 2
                )
            ),
        )
        f = LogDensityFunction(
            as_turing_model(latent, 8), getlogjoint_internal, LinkAll()
        )
        x = fill(0.1, LDP.dimension(f))
        @test isfinite(@inferred LDP.logdensity(f, x))
    end
end

@testitem "LatentSeries runs an ARIMA from its starting values" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID
    using ComposableTimeSeries: ARIMA
    using DynamicPPL: fix, VarInfo
    latent = LatentSeries(ARIMA(2, 1, 1); ϵ_t = IID(Normal()))
    @test Set(string.(keys(VarInfo(as_turing_model(latent, 10))))) ==
        Set(["θ", "φ", "ϵ_t", "init1", "init2"])

    φ, θ, ϵ = [0.6, 0.2], 0.5, [0.5, -0.2, 0.3]
    model = fix(
        as_turing_model(latent, 6); φ = φ, θ = [θ], ϵ_t = ϵ,
        init1 = [0.1, 0.2], init2 = [5.0]
    )
    # The autoregression starts from two differences and the series from a
    # level.
    differences = [0.1, 0.2]
    for t in eachindex(ϵ)
        u = ϵ[t] + (t > 1 ? θ * ϵ[t - 1] : 0.0)
        push!(
            differences,
            φ[1] * differences[end] + φ[2] * differences[end - 1] + u
        )
    end
    @test model() ≈ cumsum([5.0; differences])
end

@testitem "LatentSeries takes the starting values of a chain by block" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: ARIMA, AR, MA, chain
    given = ([Normal(1, 1), Normal(2, 1)], [Normal(3, 1)])
    latent = LatentSeries(ARIMA(2, 1, 1); init = given)
    @test latent.init == (nothing, given[1], only(given[2]))
    # The stored form is accepted too, so a rebuild gives the same model.
    rebuilt = LatentSeries(
        latent.series, latent.priors, latent.init, latent.ϵ_t
    )
    @test rebuilt.init == latent.init
    @test_throws "2 for AR, then 1 for Differencing" LatentSeries(
        ARIMA(2, 1, 1); init = [Normal(), Normal()]
    )
    # A moving average after an autoregression reads its starting values.
    after = LatentSeries(chain(AR(2), MA(2; noise = false)))
    @test length(as_turing_model(after, 9)()) == 9
end

@testitem "a constant LatentSeries coefficient is one draw at any length" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR, RandomWalk
    draws(φ, n) = filter(
        startswith("φ"),
        string.(keys(rand(as_turing_model(LatentSeries(AR(1); φ), n))))
    )
    @test draws(Normal(), 10) == draws(Normal(), 100) == ["φ"]
    @test length(draws(LatentSeries(RandomWalk()), 10)) > 1
end

@testitem "LatentSeries recovers a changing coefficient" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random, Statistics
    using ComposableTimeSeries: AR, RandomWalk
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
        TransformLatentModel(LatentSeries(RandomWalk()), u -> tanh.(u))
    )
    @model function observe_path(z, n)
        latent ~ as_turing_submodel(LatentSeries(AR(1); φ = damping), n)
        for t in 1:n
            z[t] ~ Normal(latent[t], 0.1)
        end
    end
    chain = sample(
        observe_path(z, n), NUTS(0.8; adtype = Turing.AutoForwardDiff()), 100;
        progress = false
    )
    draws = reduce(hcat, vec(chain[@varname(φ.exp_latent)]))
    @test size(draws, 1) == n - 1
    @test cor(vec(mean(draws; dims = 2)), ρ) > 0.6
end

@testitem "a LatentSeries starts with the values drawn from init" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR, ARIMA, Differencing, DummySeasonal,
        SARIMA, SeasonalAR

    quiet = FixedIntercept(0.0)
    path(series, n; init, priors...) = as_turing_model(
        LatentSeries(series; init, ϵ_t = quiet, priors...), n
    )()
    at(values...) = [Dirac(float(v)) for v in values]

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
end

@testitem "LatentSeries refuses a series it cannot run" begin
    using ComposableTuringIDModels, Distributions
    import ComposableTimeSeries as TS

    level = TS.AR(1)
    for (name, series) in (
            "ETS" => TS.ETS(:A, :N, :N), "VAR" => TS.VAR(1, 2),
            "Covariates" => TS.Covariates(1), "GARCH" => TS.GARCH(1, 1),
            "INGARCH" => TS.INGARCH(1, 1),
            "IntegratedRandomWalk" => TS.IntegratedRandomWalk(2),
            "Sum" => TS.add(; level, trend = TS.RandomWalk()),
            "Replicate" => TS.replicate(level, 2),
            "HSGP" => TS.HSGP(x -> exp(-x^2); m = 3, n = 20),
        )
        @test_throws "LatentSeries cannot run a" LatentSeries(series)
    end
    # A prior near 1.5 would give an explosive path whatever the option says.
    for series in (
            TS.AR(1; stationary = true), TS.ARIMA(1, 1, 0; stationary = true),
            TS.SeasonalAR(1, 7; stationary = true),
        )
        @test_throws "`stationary = true` has no effect" LatentSeries(series)
    end
    @test_throws "`invertible = true` has no effect" LatentSeries(
        TS.MA(1; invertible = true)
    )
    @test_throws "`Φ` cannot change over time" LatentSeries(
        TS.SeasonalAR(1, 7); Φ = LatentSeries(TS.RandomWalk())
    )
end
