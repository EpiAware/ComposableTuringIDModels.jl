@testitem "widened slots accept Distribution / IID / vector / process" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID, Renewal
    using ComposableTimeSeries: AR, RandomWalk, MA
    using ComposableTuringIDModels: AbstractInfectionModel, AbstractPriorModel
    # innovation slots take a process (or IID for white noise)
    @test LatentSeries(AR(1); ϵ_t = IID(Normal())) isa AbstractPriorModel
    @test LatentSeries(
        RandomWalk(); ϵ_t = HierarchicalNormal()
    ) isa AbstractPriorModel
    @test LatentSeries(
        MA(1); ϵ_t = LatentSeries(RandomWalk())
    ) isa AbstractPriorModel
    # infection rt / Z process slots take a process (IID for iid)
    gen_int = [0.2, 0.3, 0.5]
    @test Renewal(; generation_time = gen_int, rt = IID(Normal())) isa
        AbstractInfectionModel
    @test DirectInfections(
        ; Z = LatentSeries(RandomWalk())
    ) isa AbstractInfectionModel
    @test ExpGrowthRate(
        ; rt = LatentSeries(RandomWalk())
    ) isa AbstractInfectionModel
    # a fixed vector of per-element distributions gives one prior per lag
    @test LatentSeries(
        AR(2);
        φ = [
            truncated(Normal(0.5, 0.1), 0, 1),
            truncated(Normal(0.2, 0.1), 0, 1),
        ],
        init = [Normal(), Normal()]
    ) isa AbstractPriorModel
    # a bare Distribution in a per-step PARAMETER slot is a scalar constant
    @test LatentSeries(AR(1); φ = Normal()).priors.φ isa Distribution
end

@testitem "IID / process dynamic slots build and sample" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: IID, Renewal
    using ComposableTimeSeries: AR
    Random.seed!(11)
    # white-noise (iid) innovation via IID()
    @test rand(
        as_turing_model(LatentSeries(AR(1); ϵ_t = IID(Normal())), 8)
    ) !== nothing
    # iid Rt via IID() inside a composed model
    gen_int = [0.2, 0.3, 0.5]
    idmodel = IDModel(
        Renewal(;
            generation_time = gen_int, rt = IID(Normal()),
            initialisation = Normal()
        ),
        PoissonError()
    )
    y = as_turing_model(idmodel, missing, 8)().generated_y_t
    @test length(y) == 8
    chain = sample(
        as_turing_model(idmodel, y, 8),
        NUTS(0.8; adtype = Turing.AutoForwardDiff()), 30; progress = false
    )
    @test size(chain, 1) == 30
end

@testitem "a mismatched vector prior on a dynamic slot errors clearly" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR
    # a length-2 vector innovation cannot produce the n-1 = 7 innovations of a
    # length-8 AR (an IID() or a process would adapt to length n-1).
    ar = LatentSeries(AR(1); ϵ_t = [Normal(), Normal()])
    @test_throws Exception as_turing_model(ar, 8)()
end

@testitem "manipulators accept an IID / process member" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: IID
    using ComposableTimeSeries: Differencing, RandomWalk
    Random.seed!(12)
    # an IID() member composes as iid draws alongside a process
    comb = CombineLatentModels(
        [IID(Normal(2, 0.2)), LatentSeries(RandomWalk())]
    )
    @test length(as_turing_model(comb, 10)()) == 10
    conc = ConcatLatentModels([IID(Normal(2, 0.2)), LatentSeries(RandomWalk())])
    @test length(as_turing_model(conc, 10)()) == 10
    dm = LatentSeries(Differencing(2); ϵ_t = IID(Normal()))
    @test length(as_turing_model(dm, 10)()) == 10
end
