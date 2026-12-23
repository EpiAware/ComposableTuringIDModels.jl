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

@testitem "effects inside an aggregation count its windows" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL, Random
    using ComposableTuringIDModels: Aggregate, RepeatEach, forecast
    using Statistics: mean
    using Turing: Prior, sample

    # 100 infections a day, reported on day 7 of each week.
    flat = DirectInfections(;
        Z = FixedIntercept(0.0), initialisation = Dirac(log(100.0))
    )
    weekly = [0, 0, 0, 0, 0, 0, 7]
    late(model) = LatentDelay(model, [0.0, 0.0, 1.0])
    expected(obs, y, n) = as_turing_model(IDModel(flat, obs), y, n)()
    totals(obs, n, y = missing) =
        filter(>(0), expected(obs, y, n).expected_y_t)
    scale(Z, model = PoissonError(); prefix = "") =
        Ascertainment(model, Z, (x, y) -> x .* y, prefix)
    counting = TransformLatentModel(
        FixedIntercept(0.0), x -> float.(1:length(x))
    )

    window = TransformLatentModel(
        broadcast_window(FixedIntercept(9.0), 3:3), x -> 1 .+ x
    )
    fourth = BroadcastLatentModel(counting, 4, RepeatEach())
    segments = ConcatLatentModels([FixedIntercept(1.0), FixedIntercept(2.0)])
    # Below, above and without a delay, and with days left over.
    for wrap in (identity, late), n in (28, 30)
        obs(Z) = wrap(Aggregate(scale(Z), weekly))
        @test totals(obs(window), n) ≈ [700, 700, 7000, 700]
        @test totals(obs(segments), n) ≈ [700, 700, 1400, 1400]
    end
    for n in (28, 35, 42)
        @test totals(Aggregate(scale(fourth), weekly), n) ≈
            700 .* mod1.(1:(n ÷ 7), 4)
    end

    # An aggregation of windows, with an effect at each level: weeks, and pairs
    # of weeks.
    pairs = Aggregate(scale(counting; prefix = "outer"), [0, 2])
    nested = Aggregate(
        scale(fourth, pairs; prefix = "inner"), weekly
    )
    @test totals(nested, 56) ≈
        700 .* [1 + 2, (3 + 4) * 2, (1 + 2) * 3, (3 + 4) * 4]

    # The windows close on day 7 whatever the delays, simulated or fitted.
    closing(x) = findall(>(0), x)
    alone = Aggregate(PoissonError(), weekly)
    for y in (missing, fill(700, 14))
        @test closing(expected(late(alone), y, 14).expected_y_t) == [7, 14]
        both = expected(
            SplitObservations((reports = alone, deaths = late(PoissonError()))),
            (reports = y, deaths = y), 14
        )
        @test closing(both.expected_y_t.reports) == [7, 14]
        @test length(both.generated_y_t.reports) == 14
    end

    # A forecast carries the windows on.
    large = IDModel(
        DirectInfections(;
            Z = FixedIntercept(0.0), initialisation = Normal(log(1.0e6), 1.0e-6)
        ),
        late(Aggregate(scale(fourth), weekly))
    )
    y = fill(10^6, 17)
    chain = sample(
        Xoshiro(1), as_turing_model(large, y, 17), Prior(), 5; progress = false
    )
    fc = forecast(Xoshiro(2), large, y, chain, 20)
    draws = vec(mean(reduce(hcat, vec(fc[@varname(y_t)])); dims = 2))
    @test draws ≈ 7.0e6 .* [1, 2, 3, 4, 1] rtol = 0.01
end

@testitem "only what runs over days counts from the first observation" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL
    using ComposableTuringIDModels: AbstractComposableModel,
        AbstractPriorModel, AbstractRenewalModifier, Hierarchy, Stratify,
        daily_slots
    using InteractiveUtils: subtypes
    import ComposableTuringIDModels as C

    # An effect across four strata is placed by stratum whatever the days.
    Z_t(across, n) = as_turing_model(
        IDModel(
            DirectInfections(;
                Z = Stratify(
                    FixedIntercept(0.0), Hierarchy(Dirac(0.0), across)
                ),
                initialisation = Dirac(1.0)
            ),
            PoissonError()
        ),
        missing, (4, n)
    )().Z_t
    effect = FixedIntercept(1.0)
    for n in (3, 10)
        @test Z_t(broadcast_window(effect, 2:3), n)[:, end] == [0, 1, 1, 0]
        halves = ConcatLatentModels([FixedIntercept(0.0), effect])
        @test Z_t(halves, n)[:, end] == [0, 0, 1, 1]
    end

    # A reporting delay that changes by day of the week.
    counting = TransformLatentModel(
        FixedIntercept(0.0), x -> float.(1:length(x)) ./ 4
    )
    varying = UncertainDelay(
        LogNormal, [broadcast_dayofweek(counting; link = identity), Dirac(0.5)];
        max_delay = 5
    )
    flat = DirectInfections(; Z = effect, initialisation = Dirac(3.0))
    late = LatentDelay(PoissonError(), [0.0, 0.0, 0.0, 1.0])
    for obs in (
            RightTruncate(PoissonError(), varying),
            LatentDelay(PoissonError(), varying),
        )
        cases(deaths) = as_turing_model(
            IDModel(flat, SplitObservations((; cases = obs, deaths))),
            (cases = missing, deaths = missing), 10
        )().expected_y_t.cases[(end - 9):end]
        @test cases(PoissonError()) ≈ cases(
            LatentDelay(late, [0.0, 0.0, 0.0, 0.0, 1.0])
        )
    end

    # Every component of the package says which of its fields run over days.
    function leaves(T, acc = [])
        for S in subtypes(T)
            isabstracttype(S) && (leaves(S, acc); continue)
            parentmodule(S) === C && push!(acc, S)
        end
        return acc
    end
    # These count for themselves, or are wrappers put on afterwards.
    own = (:BroadcastLatentModel, :ConcatLatentModels, :Aggregate)
    default = which(daily_slots, Tuple{Any})
    undeclared = [
        nameof(T) for S in (AbstractComposableModel, AbstractRenewalModifier)
            for T in leaves(S)
            if which(daily_slots, Tuple{T}) === default &&
            !(nameof(T) in own) &&
            !startswith(string(nameof(T)), "_")
    ]
    @test isempty(undeclared)

    # A component from outside the package has to say so too, once it matters.
    struct Doubled{M} <: AbstractPriorModel
        model::M
    end
    @model function C.as_turing_model(m::Doubled, n::Int)
        x ~ as_turing_submodel(m.model, n)
        return 2 .* x
    end
    fit(Z) = as_turing_model(
        IDModel(
            DirectInfections(; Z, initialisation = Dirac(0.0)),
            LatentDelay(PoissonError(), [0.0, 0.0, 1.0])
        ), missing, 5
    )
    @test fit(Doubled(effect))().Z_t == fill(2.0, 7)
    windowed = Doubled(broadcast_window(effect, 2:3))
    @test_throws "daily_slots(::Doubled)" fit(windowed)
    C.daily_slots(::Doubled) = (:model,)
    @test fit(windowed)().Z_t == [0, 0, 0, 2, 2, 0, 0]
end

@testitem "every reporting window is filled from before the data" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL
    using ComposableTuringIDModels: Aggregate, forecast
    using Random: Xoshiro
    using Statistics: mean
    using Turing: Prior, sample

    # Infections that grow by a tenth a day, so a window ending on day `t` is
    # known whatever day the model starts on.
    r = 0.1
    growing(obs, y, n) = as_turing_model(
        IDModel(
            ExpGrowthRate(;
                rt = FixedIntercept(r), initialisation = FixedIntercept(1.0)
            ),
            obs
        ), y, n
    )
    function window(obs, t, length)
        # Infections on day `t` count from the first modelled day.
        start = observation_lead_in(obs)
        return sum(exp(1.0 + r * (s + start)) for s in (t - length + 1):t)
    end
    delay = [0.0, 0.3, 0.7]
    y = zeros(Int, 28)
    y[7:7:28] .= (9, 20, 40, 80)
    for (inner, share) in (
            PoissonError() => 1.0,
            LatentDelay(PoissonError(), delay) =>
                sum(delay .* exp.(-7r .* (0:2))),
        )
        obs = Aggregate(inner, [0, 0, 0, 0, 0, 0, 7])
        means = [share * window(obs, t, 7) for t in 7:7:28]
        model = growing(obs, y, 28)
        @test model().expected_y_t[7:7:28] ≈ means
        # Every window is scored.
        @test loglikelihood(model, (;)) ≈
            sum(logpdf.(Poisson.(means), y[7:7:28]))
    end

    # Irregular windows, three days to day 2 and five to day 5 of each five,
    # with a delay in days outside and one in windows inside.
    outside = [0.2, 0.5, 0.3]
    uneven = LatentDelay(
        Aggregate(LatentDelay(PoissonError(), delay), [0, 3, 0, 0, 5]), outside
    )
    starts = Dict(2 => 3, 0 => 5)
    delayed(t) = sum(
        outside[k + 1] * window(uneven, t - k, starts[mod(t, 5)]) for k in 0:2
    )
    ends = [t for t in -10:12 if mod(t, 5) in (0, 2)]
    by_hand = map(findall(>(0), ends)) do i
        sum(delay[k + 1] * delayed(ends[i - k]) for k in 0:2)
    end
    reported = growing(uneven, missing, 12)().expected_y_t
    @test findall(>(0), reported) == [2, 5, 7, 10, 12]
    @test reported[[2, 5, 7, 10, 12]] ≈ by_hand

    # A forecast carries the same windows on, however far the data got.
    large = IDModel(
        ExpGrowthRate(;
            rt = FixedIntercept(r), initialisation = Normal(14.0, 1.0e-8)
        ), uneven
    )
    none = zeros(Int, 12)
    chain = sample(
        Xoshiro(1), as_turing_model(large, none, 12), Prior(), 5;
        progress = false
    )
    fc = forecast(Xoshiro(2), large, none, chain, 8)
    draws = reduce(hcat, vec(fc[@varname(y_t)]))
    ahead = [t for t in -10:20 if mod(t, 5) in (0, 2)]
    expected = map(findall(>(0), ahead)) do i
        exp(13) * sum(delay[k + 1] * delayed(ahead[i - k]) for k in 0:2)
    end
    @test vec(mean(draws; dims = 2)) ≈ expected rtol = 0.01

    # The first report comes on day 3 and covers seven days.
    early = Aggregate(PoissonError(), [0, 0, 7, 0, 0, 0, 0])
    @test growing(early, missing, 14)().expected_y_t[[3, 10]] ≈
        [window(early, 3, 7), window(early, 10, 7)]
end
