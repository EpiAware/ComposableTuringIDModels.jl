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
    mine = [Normal(0.8, 0.05), Normal(0.1, 0.05)]
    changed = LatentSeries(AR(2); φ = mine)
    @test changed.priors == (; φ = mine)
    @test changed.init == fill(Normal(), 2)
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
    @test_throws "AR starts from 2 values" LatentSeries(
        AR(2); init = [Normal()]
    )
    @test_throws "noise terms" LatentSeries(LocalTrend())
    # Two blocks of a chain cannot share a parameter.
    @test_throws "share a parameter name" LatentSeries(
        chain(AR(1), AR(1; noise = false))
    )
    @test_throws "longer than" as_turing_model(LatentSeries(AR(3)), 3)()
end

@testitem "LatentSeries has an inferred log density" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID
    using ComposableTimeSeries: AR, MA, RandomWalk
    using DynamicPPL: LogDensityFunction, LinkAll, getlogjoint_internal
    import LogDensityProblems as LDP
    for latent in (
            LatentSeries(AR(2)), LatentSeries(MA(1)),
            LatentSeries(RandomWalk()),
            LatentSeries(AR(1); φ = IID(Normal())),
        )
        f = LogDensityFunction(
            as_turing_model(latent, 8), getlogjoint_internal, LinkAll()
        )
        x = fill(0.1, LDP.dimension(f))
        @test isfinite(@inferred LDP.logdensity(f, x))
    end
end
