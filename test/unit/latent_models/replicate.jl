# Tests for `Replicate`: `n_strata` fully independent draws of the same path
# model, each prefixed by its stratum index, stacked into a strata x time
# matrix. Used on its own, and (see stratify.jl) in `Stratify`'s `across` slot.

@testitem "Replicate constructs and wraps a bare Distribution" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Replicate
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: AbstractPriorModel, Intercept
    rep = Replicate(LatentSeries(RandomWalk()); n_strata = 3)
    @test rep isa Replicate
    @test rep isa AbstractPriorModel
    @test rep.model isa LatentSeries
    @test rep.n_strata == 3
    wrapped = Replicate(Normal(0, 1); n_strata = 2)
    @test wrapped.model isa Intercept
    @test_throws ArgumentError Replicate(
        LatentSeries(RandomWalk()); n_strata = 0
    )
end

@testitem "Replicate rejects a shape with another number of strata" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Replicate
    using ComposableTimeSeries: RandomWalk
    rep = Replicate(LatentSeries(RandomWalk()); n_strata = 3)
    @test_throws DimensionMismatch as_turing_model(rep, (4, 12))
end

@testitem "collections of up to 16 models infer a concrete type" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Replicate, Renewal
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: DynamicPPL, VarInfo
    renewal = Renewal([0.2, 0.3, 0.5])
    models = (
        as_turing_model(
            Replicate(LatentSeries(RandomWalk()); n_strata = 10), (10, 6)
        ),
        as_turing_model(
            CombineLatentModels(fill(LatentSeries(RandomWalk()), 8)), 6
        ),
        as_turing_model(CombineInfections(fill(renewal, 8)), 6),
    )
    for model in models
        args = Tuple{typeof(model), typeof(VarInfo(model))}
        inferred = only(Base.return_types(DynamicPPL.evaluate!!, args))
        @test isconcretetype(inferred)
    end
end

@testitem "Replicate draws in blocks past the unrolled count" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Replicate
    using ComposableTimeSeries: RandomWalk
    Random.seed!(606)
    rep = Replicate(LatentSeries(RandomWalk()); n_strata = 20)
    names = string.(collect(keys(rand(as_turing_model(rep, (20, 6))))))
    @test any(startswith(n, "stratum20.") for n in names)
    @test size(as_turing_model(rep, (20, 6))()) == (20, 6)
end

@testitem "Replicate returns a strata x time matrix" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Replicate
    using ComposableTimeSeries: RandomWalk
    Random.seed!(603)
    rep = Replicate(LatentSeries(RandomWalk()); n_strata = 4)
    out = as_turing_model(rep, (4, 12))()
    @test size(out) == (4, 12)
    @test all(x -> x isa Real, out)
end

@testitem "each stratum's variables are prefixed by its index" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Replicate
    using ComposableTimeSeries: RandomWalk
    rep = Replicate(LatentSeries(RandomWalk()); n_strata = 3)
    mdl = as_turing_model(rep, (3, 8))
    names = string.(collect(keys(rand(mdl))))
    @test any(startswith(n, "stratum1.") for n in names)
    @test any(startswith(n, "stratum2.") for n in names)
    @test any(startswith(n, "stratum3.") for n in names)
end

@testitem "Replicate draws every stratum independently" begin
    using ComposableTuringIDModels, Distributions, Random, Statistics
    using ComposableTuringIDModels: Replicate
    using ComposableTimeSeries: RandomWalk
    Random.seed!(604)
    rep = Replicate(LatentSeries(RandomWalk()); n_strata = 2)
    reps, n_time = 400, 8
    draws = [as_turing_model(rep, (2, n_time))() for _ in 1:reps]
    row1 = reduce(hcat, [d[1, :] for d in draws])   # n_time x reps
    row2 = reduce(hcat, [d[2, :] for d in draws])
    per_time_cor = [cor(row1[t, :], row2[t, :]) for t in 1:n_time]
    # No shared parameters between strata, so the two rows are uncorrelated.
    @test mean(abs.(per_time_cor)) < 0.15
end

@testitem "Replicate in Stratify's across slot overrides across_shape" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Stratify, Replicate
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: across_shape
    Random.seed!(605)
    strat = Stratify(
        LatentSeries(RandomWalk()),
        Replicate(LatentSeries(RandomWalk()); n_strata = 3)
    )
    @test across_shape(strat.across, (3, 10)) == (3, 10)
    out = as_turing_model(strat, (3, 10))()
    @test size(out) == (3, 10)
end
