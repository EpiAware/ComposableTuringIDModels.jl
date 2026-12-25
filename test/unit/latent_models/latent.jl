@testitem "latent components generate length-n paths" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: IID
    using ComposableTimeSeries: RandomWalk, AR, MA
    using ComposableTuringIDModels: Intercept, Null
    Random.seed!(1)
    n = 12
    for m in (
            IID(Normal()), HierarchicalNormal(), LatentSeries(
                RandomWalk()
            ), LatentSeries(AR(1)), LatentSeries(MA(1)),
            Intercept(Normal()), FixedIntercept(2.0), HilbertSpaceGP(
                ; length_scale = Gamma(2, 5)
            ),
        )
        path = as_turing_model(m, n)()
        @test length(path) == n
    end
    # Null generates nothing.
    @test as_turing_model(Null(), n)() === nothing
end

@testitem "a LatentSeries can take its innovations from any process" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID, Renewal
    using ComposableTimeSeries: Differencing
    using DynamicPPL: DebugUtils, fix
    # Twice differenced draws sum back to the path from its first two values.
    latent = LatentSeries(Differencing(2); ϵ_t = IID(Normal()))
    ϵ = [0.5, -0.2, 0.3]
    path = fix(as_turing_model(latent, 5); init = [1.0, 1.5], ϵ_t = ϵ)()
    @test path ≈ 1 .+ cumsum([0; cumsum([0.5; ϵ])])

    renewal = Renewal(;
        generation_time = [0.3, 0.4, 0.3],
        rt = LatentSeries(
            Differencing(1); ϵ_t = HilbertSpaceGP(; length_scale = Gamma(2, 5))
        ),
        initialisation = Normal()
    )
    for error_model in (PoissonError(), NegativeBinomialError())
        model = as_turing_model(
            IDModel(renewal, error_model), fill(10.0, 20), 20
        )
        @test DebugUtils.check_model(model; error_on_failure = false)
    end
end

@testitem "members of a combined model keep their names apart" setup = [Common] begin
    using ComposableTimeSeries: AR

    # A parameter is named for what it is, so two series with an `init` need
    # the prefix of the model that holds them.
    names = variables(
        as_turing_model(
            CombineLatentModels([LatentSeries(AR(1)), walk()]), 20
        )
    )
    @test "Combine.1.init" in names
    @test "Combine.2.init" in names
    @test "mean" in variables(as_turing_model(Hierarchy(), 3))
end
