# Effects confined to a window of the series.

@testsnippet Windows begin
    base = walk(; init = Normal(0, 0.1), ϵ_t = IID(Normal(0, 0.05)))
    # The path with an effect under the prefix "Window", from the same draws as
    # the path without it.
    with(effect) = CombineLatentModels([base, effect], ["", "Window"])
    at_seed(model) = as_turing_model(model, 40)(Xoshiro(101))
end

@testitem "InWindow places a series on its window and zeroes the rest" setup = [Common] begin
    using ComposableTuringIDModels: InWindow, broadcast_n, broadcast_rule

    @test broadcast_n(InWindow(20:30), 40, 1) == 11
    for (window, n, expected) in (
            (2:3, 5, [0, 1, 2, 0, 0]), (1:2, 4, [1, 2, 0, 0]),
            (3:4, 4, [0, 0, 1, 2]), (1:2, 2, [1, 2]),
        )
        @test broadcast_rule(InWindow(window), [1.0, 2.0], n, 1) == expected
    end
    for outside in (3:2, 0:2)
        @test_throws ArgumentError InWindow(outside)
    end
    @test_throws ArgumentError broadcast_rule(InWindow(3:4), [1.0, 2.0], 3, 1)
end

@testitem "broadcast_window adds an effect on its window alone" setup = [Common, Windows] begin
    plain = at_seed(base)
    fixed = FixedIntercept(2.0)
    for window in (20:30, 1:10, 31:40, 1:40)
        inside = in.(1:40, Ref(window))
        @test at_seed(with(broadcast_window(fixed, window))) .- plain ≈
            2.0 .* inside
        # The same effect written out as a transform.
        by_hand = TransformLatentModel(
            fixed, x -> x .* in.(eachindex(x), Ref(window))
        )
        @test at_seed(with(by_hand)) .- plain ≈ 2.0 .* inside
    end

    # On the log scale it multiplies.
    doubled = TransformLatentModel(
        with(broadcast_window(FixedIntercept(log(2)), 20:30)), x -> exp.(x)
    )
    @test at_seed(doubled) ./ exp.(plain) ≈ 1 .+ in.(1:40, Ref(20:30))
end

@testitem "an estimated window draws under its prefix" setup = [Common, Windows] begin
    names(effect) = variables(as_turing_model(with(effect), 40))
    drawn = broadcast_window(Normal(1, 0.2), 20:30)
    @test names(drawn) == ["ϵ_t", "init", "Window.intercept"]
    @test names(TransformLatentModel(Intercept(Normal(1, 0.2)), identity)) ==
        names(drawn)
    @test count(!iszero, simulate(drawn, 40)) == 11

    # A process runs over the window and not the series.
    process = broadcast_window(base, 20:30)
    @test names(process) == ["ϵ_t", "init", "Window.ϵ_t", "Window.init"]
    path = simulate(process, 40)
    @test length(path) == 40
    @test findall(!iszero, path) == 20:30
    @test !allequal(path[20:30])
end

@testitem "a broadcast model shows its rule in the model tree" setup = [Common] begin
    tree(model) = repr(MIME"text/plain"(), model)
    @test contains(
        tree(broadcast_window(Normal(1, 0.2), 20:30)),
        "BroadcastLatentModel(InWindow(20:30))"
    )
    @test contains(
        tree(broadcast_weekly(walk())), "BroadcastLatentModel(RepeatBlock)"
    )
end
