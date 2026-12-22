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

@testitem "AR and MA respect their order via priors" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTimeSeries: AR, MA
    Random.seed!(2)
    ar2 = LatentSeries(
        AR(2);
        φ = [
            truncated(Normal(0, 0.05), 0, 1),
            truncated(Normal(0, 0.05), 0, 1),
        ],
        init = [Normal(), Normal()]
    )
    @test length(ar2.priors.φ) == 2
    @test length(as_turing_model(ar2, 10)()) == 10

    ma2 = LatentSeries(
        MA(2);
        θ = [
            truncated(Normal(0, 0.05), -1, 1),
            truncated(Normal(0, 0.05), -1, 1),
        ]
    )
    @test length(ma2.priors.θ) == 2
    @test length(as_turing_model(ma2, 10)()) == 10
end

@testitem "rand from a latent model namespaces prior variables" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarName
    Random.seed!(4)
    draw = rand(as_turing_model(LatentSeries(RandomWalk()), 10))
    names = string.(collect(keys(draw)))
    # The init prior slot is prefixed at the call site (prefix-on
    # `as_turing_submodel`), so a RandomWalk exposes its init under a namespace
    # path (e.g. `init.θ`); the inner HierarchicalNormal's `std` is a flat
    # native-tilde scalar draw.
    @test any(startswith("init"), names)
    @test any(contains("std"), names)
end

@testitem "latent components name their parameters generically" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Hierarchy
    using ComposableTimeSeries: AR, ARIMA, RandomWalk
    using DynamicPPL: VarInfo, DebugUtils
    # A parameter is named for what it is, not for the component that draws
    # it, so the same quantity reads the same way whichever process supplies
    # it and a component that appears twice is told apart by a prefix rather
    # than by a longer name.
    varnames(model, n) = Symbol.(
        string.(
            keys(
                VarInfo(
                    as_turing_model(model, n)
                )
            )
        )
    )

    ar = varnames(LatentSeries(AR(1)), 20)
    @test :init ∈ ar
    @test :φ ∈ ar

    @test :init ∈ varnames(LatentSeries(RandomWalk()), 20)
    @test :mean ∈ varnames(Hierarchy(), 3)

    # Two processes that now share `init` are told apart by the prefix their
    # composition already applies.
    combined = varnames(
        CombineLatentModels([LatentSeries(AR(1)), LatentSeries(RandomWalk())]),
        20
    )
    @test Symbol("Combine.1.init") ∈ combined
    @test Symbol("Combine.2.init") ∈ combined

    # A chain numbers the starting values of its blocks.
    differenced = LatentSeries(ARIMA(1, 1, 0))
    @test issetequal(
        varnames(differenced, 20), [:φ, :std, :ϵ_t, :init1, :init2]
    )
    @test DebugUtils.check_model(
        as_turing_model(differenced, 20); error_on_failure = false
    )
end

@testitem "a LatentSeries can take its innovations from any process" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID, Renewal
    using ComposableTimeSeries: Differencing
    using DynamicPPL: DebugUtils, fix
    # Twice differenced draws sum back to the path from its starting level and
    # slope.
    latent = LatentSeries(Differencing(2); ϵ_t = IID(Normal()))
    ϵ = [0.5, -0.2, 0.3]
    path = fix(as_turing_model(latent, 5); init = [1.0, 0.5], ϵ_t = ϵ)()
    @test path ≈ cumsum(cumsum([1.0; 0.5; ϵ]))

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
