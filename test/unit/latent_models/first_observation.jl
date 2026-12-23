@testitem "effects count from the first observation whatever the delays" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: RandomWalk
    import ComposableTuringIDModels as C

    # The path 1, 2, 3, ..., so each day of an effect can be read back.
    counting = TransformLatentModel(
        FixedIntercept(0.0), x -> float.(1:length(x))
    )
    flat(Z) = DirectInfections(; Z, initialisation = Dirac(0.0))
    none, three = PoissonError(), LatentDelay(PoissonError(), [0, 0, 0, 1.0])
    run(Z, obs, y, n) = as_turing_model(IDModel(flat(Z), obs), y, n)()
    Z_t(Z, obs, n = 9) = run(Z, obs, missing, n).Z_t[(end - n + 1):end]

    # Infections: the last `n` steps are the same with and without a delay, and
    # the steps before them carry the pattern back.
    week = broadcast_dayofweek(counting; link = identity)
    @test Z_t(week, none) == Z_t(week, three) == [1:7; 1:2]
    @test run(week, three, missing, 9).Z_t[1:3] == 5:7

    weekly = broadcast_weekly(counting)
    @test Z_t(weekly, none, 10) == [fill(1, 7); fill(2, 3)]
    @test run(weekly, three, missing, 10).Z_t ==
        [fill(1, 3); fill(2, 7); fill(3, 3)]

    window = broadcast_window(counting, 3:4)
    @test Z_t(window, none) == Z_t(window, three) == [0, 0, 1, 2, 0, 0, 0, 0, 0]
    @test run(window, three, missing, 9).Z_t[1:3] == zeros(3)
    @test_throws "must lie within 1:9" run(
        broadcast_window(counting, 10:10), three, missing, 9
    )

    segments = ConcatLatentModels(
        [FixedIntercept(1.0), week]; dimension_adaptor = (n, m) -> [4, n - 4]
    )
    @test Z_t(segments, none) == Z_t(segments, three) == [ones(4); 1:5]

    # An effect inside another component, and one that starts a step late.
    nested = CombineLatentModels([FixedIntercept(1.0), week])
    @test Z_t(nested, three) == 1 .+ [1:7; 1:2]
    noise = LatentSeries(RandomWalk(); init = Dirac(0.0), ϵ_t = week)
    @test diff(Z_t(noise, none)) == [2:7; 1:2]
    @test diff(Z_t(noise, three)) == [2:7; 1:2]
    shock = LatentSeries(
        RandomWalk(); init = Dirac(0.0),
        ϵ_t = broadcast_window(FixedIntercept(1.0), 1:3)
    )
    @test diff(Z_t(shock, none)) == diff(Z_t(shock, three)) ==
        [1, 1, 0, 0, 0, 0, 0, 0]

    # Observations: a delay on one stream, or below the effect, leaves it alone.
    effect(model) = Ascertainment(
        model, broadcast_dayofweek(counting; link = identity),
        (x, y) -> x .* y, "DayofWeek"
    )
    for deaths in (none, three)
        cases = run(
            FixedIntercept(0.0),
            SplitObservations((; cases = effect(none), deaths)),
            (cases = missing, deaths = missing), 9
        ).expected_y_t.cases
        @test cases[(end - 8):end] == [1:7; 1:2]
    end
    # The effect is on the day before the delay of one.
    late = LatentDelay(PoissonError(), [0.0, 1.0])
    @test run(FixedIntercept(0.0), effect(late), missing, 9).expected_y_t ==
        [7; 1:7; 1]
end

@testitem "counting from the first observation leaves other models alone" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    import ComposableTuringIDModels as C

    model = IDModel(
        Renewal(;
            generation_time = [0.2, 0.3, 0.5], rt = LatentSeries(RandomWalk())
        ),
        LatentDelay(NegativeBinomialError(), [0.5, 0.5])
    )
    @test C._from_first_observation(model, 10) === model

    # Used by itself, an effect counts from the first step.
    window = broadcast_window(FixedIntercept(1.0), 2:3)
    @test as_turing_model(window, 5)() == [0, 1, 1, 0, 0]
    # A seeding path is over its own steps.
    seeding = SeedingPath(broadcast_weekly(LatentSeries(RandomWalk())))
    @test C._from_first_observation(seeding, 10) === seeding
end
