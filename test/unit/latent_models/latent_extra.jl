# The models that wrap or join latent models.

@testitem "latent wrappers keep the shape of what they wrap" setup = [Common] begin
    using ComposableTuringIDModels: RepeatEach

    Random.seed!(311)
    strata = Stratify(walk(), Hierarchy())
    for (inner, n) in ((walk(), 8), (IID(Normal()), 8), (strata, (3, 8)))
        for model in (
                TransformLatentModel(inner, x -> exp.(x)),
                PrefixLatentModel(inner, "Test"), RecordExpectedLatent(inner),
                CombineLatentModels([inner, inner]),
            )
            @test size(simulate(model, n)) == Tuple(n)
        end
        positive = TransformLatentModel(inner, x -> exp.(x))
        @test all(>(0), simulate(positive, n))
        prefixed = as_turing_model(PrefixLatentModel(inner, "Test"), n)
        @test all(startswith("Test."), variables(prefixed))
    end

    # A distribution is one draw for the whole path, except in the wrapper that
    # only renames.
    for model in (
            TransformLatentModel(Normal(), exp), RecordExpectedLatent(Normal()),
            BroadcastLatentModel(Normal(), 7, RepeatEach()),
            BroadcastLatentModel(
                Normal(); period = 7, broadcast_rule = RepeatEach()
            ),
        )
        @test model.model isa Intercept
    end
    @test PrefixLatentModel(Normal(), "Test").model isa Normal
    @test TransformLatentModel(
        [Normal(), Normal()], identity
    ).model isa Vector{<:Distribution}
end

@testitem "latent models are summed and joined end to end" setup = [Common] begin
    parts = [FixedIntercept(1.0), FixedIntercept(2.0), FixedIntercept(4.0)]
    @test simulate(CombineLatentModels(parts), 10) == fill(7.0, 10)
    @test simulate(ConcatLatentModels(parts), 10) ==
        [fill(1.0, 4); fill(2.0, 3); fill(4.0, 3)]

    # Lengths differ by at most one, the longer ones first.
    for (n, m) in ((10, 4), (11, 3), (13, 5), (7, 7), (100, 6), (5, 2), (10, 2))
        dims = C.equal_dimensions(n, m)
        @test length(dims) == m
        @test sum(dims) == n
        @test issorted(dims; rev = true)
        @test dims[1] - dims[end] <= 1
    end
end

@testitem "broadcasting spreads a short process over the series" setup = [Common] begin
    using ComposableTuringIDModels: RepeatBlock, RepeatEach, broadcast_rule

    @test broadcast_rule(RepeatEach(), [1, 2], 5, 2) == [1, 2, 1, 2, 1]
    @test broadcast_rule(RepeatBlock(), [1, 2], 4, 2) == [1, 1, 2, 2]

    Random.seed!(35)
    for (model, n, period) in (
            (BroadcastLatentModel(walk(), 7, RepeatEach()), 14, 7),
            (broadcast_dayofweek(walk()), 14, 7),
        )
        path = simulate(model, n)
        @test length(path) == n
        @test path[1:period] == path[(period + 1):end]
    end
    for (model, block) in (
            (BroadcastLatentModel(walk(), 3, RepeatBlock()), 3),
            (broadcast_weekly(walk()), 7),
        )
        path = simulate(model, 2block + 1)
        @test length(path) == 2block + 1
        @test allequal(path[1:block])
        @test allequal(path[(block + 1):(2block)])
    end
end
