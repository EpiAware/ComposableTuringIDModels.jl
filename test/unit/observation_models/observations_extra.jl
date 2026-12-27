@testitem "Ascertainment scales the expected series by a constant or a path" setup = [Common] begin
    Random.seed!(51)
    Y = fill(20.0, 14)
    # A bare distribution is one draw shared by every day.
    constant = Ascertainment(;
        model = PoissonError(), latent_model = Normal(0.0, 0.1)
    )
    @test constant.latent_model isa C.AbstractPriorModel
    ratio = simulate(constant, missing, Y).expected ./ Y
    @test all(≈(first(ratio)), ratio)

    # A latent model gives each day its own effect.
    varying = Ascertainment(PoissonError(), walk())
    @test !allequal(simulate(varying, missing, Y).expected)
    # The effect goes through `transform`.
    fixed = Ascertainment(
        NegativeBinomialError(), FixedIntercept(0.1);
        transform = (Y_t, x) -> Y_t .* x
    )
    @test simulate(fixed, missing, Y).expected ≈ 0.1 .* Y

    weekday = ascertainment_dayofweek(PoissonError())
    for obs in (constant, varying, fixed, weekday)
        y = simulate(obs, missing, Y).y_t
        @test length(y) == length(Y)
        @test all(>=(0), y)
    end
end

@testitem "nested Ascertainment layers need different prefixes" setup = [Common] begin
    using Accessors: @set

    inner = Ascertainment(PoissonError(), Normal())
    # A layer between the two does not hide the clash.
    for clash in (inner, LatentDelay(inner, [0.5, 0.5]))
        @test_throws "latent_prefix" Ascertainment(clash, Normal())
    end

    outer = Ascertainment(inner, Normal(); latent_prefix = "Outer")
    model = as_turing_model(outer, fill(5, 4), fill(10.0, 4))
    @test Set(variables(model)) ==
        Set(["Ascertainment.intercept", "Outer.intercept"])
    @test_throws "latent_prefix" @set outer.latent_prefix = "Ascertainment"

    # Streams and prefixed models name their own variables, so a layer inside
    # one cannot clash with a layer outside it.
    for named in (
            SplitObservations((a = inner, b = inner)),
            PrefixObservationModel(; model = inner, prefix = "a"),
        )
        @test Ascertainment(named, Normal()) isa Ascertainment
    end
end

@testitem "Aggregate sums the expected series over its windows" setup = [Common] begin
    Y = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    # The windows, the length of the expected series and the sums they give.
    cases = (
        # A window reaching back before day 1 sums the days it covers.
        ([0, 4, 0, 0, 3, 0], 6, [0, 3, 0, 0, 28, 0]),
        ([0, 0, 9, 0, 0, 0], 6, [0, 0, 7, 0, 0, 0]),
        # A shorter series is right-aligned, and a window covering none of it
        # is dropped.
        ([0, 4, 0, 0, 3, 0], 4, [0, 0, 0, 0, 7, 0]),
        # Windows may leave days out or share them.
        ([0, 2, 0, 0, 0, 2], 6, [0, 3, 0, 0, 0, 48]),
        ([0, 0, 0, 4, 0, 4], 6, [0, 0, 0, 15, 0, 60]),
    )
    for (windows, n, expected) in cases
        agg = Aggregate(PoissonError(), windows)
        out = simulate(agg, Vector{Missing}(missing, 6), Y[1:n])
        @test out.expected ≈ expected
        # A day that closes no window reports nothing.
        @test all(iszero, skipmissing(out.y_t[iszero.(expected)]))
    end
    # A pattern shorter than the series repeats.
    week = Aggregate(PoissonError(), [0, 0, 0, 0, 7, 0, 0])
    @test findall(!iszero, simulate(week, missing, fill(1.0, 28)).expected) ==
        5:7:26
end

@testitem "Aggregate rejects windows and errors it cannot sum" setup = [Common] begin
    using Accessors: @set

    @test_throws "negative" Aggregate(PoissonError(), [-3, 0, 7])
    agg = Aggregate(PoissonError(), [0, 0, 7])
    @test_throws "negative" @set agg.aggregation = [0, 0, -7]

    share = ObservationError(Beta; sd = FixedIntercept(0.05))
    for model in (
            BinomialError(), share,
            Ascertainment(BinomialError(), FixedIntercept(0.0)),
        )
        @test_throws "a sum of daily probabilities" Aggregate(model, weekly)
        mean_over_week = TransformObservationModel(model, x -> x ./ 7)
        @test Aggregate(mean_over_week, weekly) isa Aggregate
    end
end

@testitem "Aggregate reports a binomial" setup = [Common] begin
    # Weekly tests positive, from the mean of the daily probabilities.
    p = collect(range(0.1, 0.4; length = 14))
    obs = Aggregate(
        TransformObservationModel(BinomialError(), x -> x ./ 7), weekly
    )
    y, N = [zeros(Int, 6); 30; zeros(Int, 6); 60], fill(200, 14)
    expected = sum(
        logpdf(Binomial(200, sum(p[days]) / 7), k)
            for (days, k) in ((1:7, 30), (8:14, 60))
    )
    for trials in (N, 200)
        model = as_turing_model(obs, (; y, N = trials), p)
        @test loglikelihood(model, (;)) ≈ expected
    end
    sim = simulate(obs, (; y = missing, N), p)
    @test all(iszero, sim.y_t[setdiff(1:14, (7, 14))])
end

@testitem "ReportingCDF gives a completeness curve of the length asked for" setup = [Common] begin
    curve(args...) = simulate(ReportingCDF(args[1]), args[2])
    @test ReportingCDF([0.2, 0.6, 1.0]) isa C.AbstractPriorModel
    @test C.implements_prior_interface(ReportingCDF([0.2, 0.6, 1.0]))

    # Older days are complete, and a curve longer than the series is cut.
    @test curve([0.2, 0.6, 1.0], 5) == [0.2, 0.6, 1.0, 1.0, 1.0]
    long = collect(range(0.05, 1.0; length = 20))
    @test curve(long, 5) == long[1:5]
    # Reports can be withdrawn, so the curve need not increase.
    @test curve([0.6, 0.2, 0.9], 3) == [0.6, 0.2, 0.9]
    for outside in ([0.2, 0.6, 1.5], [-0.1, 0.6, 1.0])
        @test_throws ArgumentError ReportingCDF(outside)
    end

    # A distribution gives the sums of the masses `LatentDelay` uses.
    delay = ReportingCDF(truncated(Normal(5.0, 2.0), 0.0, Inf))
    F = simulate(delay, 20)
    @test issorted(F)
    @test F[length(delay.cdf)] >= 1 - 1.0e-3
    @test F[end] == 1
    @test all(0 .<= F .<= 1 + 1.0e-8)
end

@testitem "RightTruncate scales each day by how complete it is" setup = [Common] begin
    n, Y = 6, collect(100.0:100.0:600.0)
    expected(correction) = simulate(
        RightTruncate(PoissonError(), correction), missing, Y
    ).expected
    # The newest day is the least complete, and days older than the delay are
    # complete.
    @test expected([0.2, 0.5, 1.0]) ≈ Y .* [1, 1, 1, 1.0, 0.5, 0.2]
    # A curve longer than the series is cut.
    @test expected(collect(0.1:0.1:1.0)) ≈ Y .* (0.6:-0.1:0.1)
    # A complete delay changes nothing.
    for complete in (ones(n), [1.0])
        @test expected(complete) == Y
    end
    # Any latent model that gives a curve can be the correction.
    flat = TransformLatentModel(FixedIntercept(0.0), x -> fill(0.5, length(x)))
    @test expected(flat) ≈ 0.5 .* Y

    delay = truncated(Normal(5.0, 2.0), 0.0, Inf)
    for correction in ([0.2, 0.6, 1.0], delay, ReportingCDF([0.2, 0.6, 1.0]))
        obs = RightTruncate(PoissonError(), correction)
        @test obs.cdf_model isa ReportingCDF
        @test obs isa C.AbstractObservationModel
        @test C.implements_observation_interface(obs)
        # Data passes through as given.
        y = simulate(obs, missing, Y).y_t
        @test simulate(obs, y, Y).y_t == y
    end
    @test C.implements_observation_interface(
        RightTruncate(PoissonError(), flat)
    )
end

@testitem "nowcasts compose with a renewal and as streams" setup = [Common] begin
    Random.seed!(63)
    n, delay = 15, truncated(Normal(2.0, 1.0), 0.0, Inf)
    for (obs, single) in (
            (RightTruncate(NegativeBinomialError(), delay), Vector),
            (ReportTriangle(NegativeBinomialError(), delay), ReportingTriangle),
        )
        model = IDModel(renewal(), obs)
        sim = simulate(model, missing, n)
        @test length(sim.I_t) == n
        y = sim.generated_y_t
        @test y isa single
        again = simulate(model, y, n).generated_y_t
        @test y isa Vector ? again == y : again.counts == y.counts

        streams = SplitObservations((nowcast = obs, cases = PoissonError()))
        out = simulate(
            streams, (nowcast = missing, cases = missing), fill(20.0, 8)
        ).y_t
        @test keys(out) == (:nowcast, :cases)
        @test out.nowcast isa single
        @test length(out.cases) == 8
    end
end

@testitem "wrappers of an error model keep its data and name its variables" setup = [Common] begin
    Y = fill(10.0, 30)
    prefixed = PrefixObservationModel(;
        model = NegativeBinomialError(), prefix = "Test"
    )
    @test variables(as_turing_model(prefixed, missing, Y))[1] ==
        "Test.cluster_factor"
    for obs in (
            prefixed, RecordExpectedObs(NegativeBinomialError()),
            TransformObservationModel(NegativeBinomialError()),
        )
        @test length(simulate(obs, missing, Y).y_t) == length(Y)
    end
end

@testitem "ReportTriangle reads a matrix, a table or nothing" setup = [Common] begin
    obs = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
    Y = fill(20.0, 4)
    read(data; kwargs...) = C.define_y_t(obs, data, Y; kwargs...)
    @test obs isa C.AbstractObservationModel

    N = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
    tri = read(N; now = 4)
    @test C.implements_observation_interface(obs; y_t = tri, Y_t = Y)
    @test tri isa ReportingTriangle
    @test tri.Dmax == 2
    # A cell is observed when its reference day plus its delay is not after
    # `now`.
    @test tri.observed == Bool[1 1 1; 1 1 1; 1 1 0; 1 0 0]

    cells = vec([(t, d) for t in 1:4, d in 0:2])
    table = (
        reference = first.(cells), delay = last.(cells),
        count = [N[t, d + 1] for (t, d) in cells],
    )
    from_table = read(table; now = 4)
    @test from_table.counts == N
    @test from_table.observed == tri.observed
    @test from_table.Dmax == tri.Dmax

    # With no data every cell is there to be drawn.
    empty = read(missing)
    @test size(empty.counts) == (4, 3)
    @test all(ismissing, empty.counts)
    @test all(empty.observed)

    # The delays of the data have to be those of the model.
    for wrong in (
            zeros(Int, 4, 5),
            ReportingTriangle(zeros(Int, 4, 5), trues(4, 5), 4),
        )
        @test_throws Exception read(wrong)
    end
end

@testitem "ReportTriangle takes its delay as a model of the PMF" setup = [Common] begin
    pmf = ReportingPMF([0.5, 0.3, 0.2])
    delay = truncated(Normal(2.0, 1.0), 0.0, Inf)
    @test pmf isa C.AbstractPriorModel
    @test C.implements_prior_interface(pmf)
    # The PMF is over delays, so it does not depend on the length asked for.
    @test simulate(pmf, 10) == [0.5, 0.3, 0.2]
    @test 1 - 1.0e-3 <= sum(simulate(ReportingPMF(delay), 5)) < 1
    for wrong in ([0.5, 0.3], [-0.1, 0.6, 0.5])
        @test_throws ArgumentError ReportingPMF(wrong)
    end
    @test_throws "longest delay" ReportTriangle(PoissonError(), walk())

    for given in ([0.5, 0.3, 0.2], delay, pmf)
        obs = ReportTriangle(PoissonError(), given)
        @test obs.delay_model isa ReportingPMF
        @test simulate(obs, missing, fill(20.0, 6)).y_t isa ReportingTriangle
    end
end

@testitem "ReportEffects moves the hazard of each reference day by report day" setup = [Common] begin
    pmf, effects = [0.4, 0.3, 0.2, 0.1], [0.5, -1.0, 0.2, 0.0, 0.7, -0.3, 0.1]
    n, longest = 4, 3
    fixed(x) = TransformLatentModel(FixedIntercept(0.0), _ -> x)
    # The hazard of the last delay is one, so each day adds up to one, and the
    # last delay takes any share past it.
    function expected(t, pmf)
        left = 1.0
        return map(eachindex(pmf)) do d
            h = pmf[d] / (1 - sum(pmf[1:(d - 1)]))
            d == lastindex(pmf) && return left
            h = 1 / (1 + (1 - h) / h * exp(-effects[t + d - 1]))
            mass = left * h
            left -= mass
            mass
        end
    end
    delay = ReportEffects(pmf; report_day = fixed(effects))
    by_day = simulate(delay, n)
    @test by_day ≈ stack(t -> expected(t, pmf), 1:n)
    @test sum(by_day; dims = 1) ≈ ones(1, n)
    @test simulate(ReportEffects(pmf; report_day = FixedIntercept(0.0)), n) ≈
        repeat(pmf, 1, n)

    # A delay that already changes by reference day.
    changing = UncertainDelay(
        Exponential, [fixed([1.0, 1.2, 0.9, 1.3])]; max_delay = longest
    )
    base = simulate(changing, n)
    moved = simulate(ReportEffects(changing; report_day = fixed(effects)), n)
    @test moved ≈ [expected(t, base[t]) for t in 1:n]

    # Both nowcasts read it the same way.
    Y = collect(20.0:10.0:50.0)
    for given in (delay, ReportEffects(changing; report_day = fixed(effects)))
        pmfs = simulate(given, n)
        mass(t, d) = pmfs isa Matrix ? pmfs[d + 1, t] : pmfs[t][d + 1]
        so_far = [sum(Y[t] * mass(t, d) for d in 0:(n - t)) for t in 1:n]
        truncate = RightTruncate(PoissonError(), given)
        @test simulate(truncate, missing, Y).expected ≈ so_far
        counts = [10 * t + d for t in 1:n, d in 0:longest]
        triangle = ReportTriangle(PoissonError(), given)
        @test loglikelihood(as_turing_model(triangle, counts, Y), (;)) ≈ sum(
            logpdf(Poisson(Y[t] * mass(t, d)), counts[t, d + 1])
                for t in 1:n, d in 0:longest if t + d <= n
        )
    end
end

@testitem "ReportEffects is right for a delay much shorter than the longest" setup = [Common] begin
    n, longest = 6, 30
    effects = [5 * sin(t) for t in 1:(n + longest)]
    fixed(x) = TransformLatentModel(FixedIntercept(0.0), _ -> x)
    given = LogNormal(log(2.0), 0.07)
    pmf = simulate(ReportingPMF(given; max_delay = longest), n)
    @test sum(pmf[5:end]) < 1.0e-6
    # Summed from the last day back, no share still to report is lost to
    # rounding.
    left = reverse(cumsum(reverse(big.(pmf))))
    function expected(t)
        still = big(1.0)
        return map(eachindex(pmf)) do d
            odds = (left[d] - pmf[d]) / pmf[d] * exp(-effects[t + d - 1])
            last_day = iszero(pmf[d]) || d == lastindex(pmf)
            h = last_day ? big(1.0) : 1 / (1 + odds)
            mass = still * h
            still -= mass
            Float64(mass)
        end
    end
    delay = ReportEffects(
        given; report_day = fixed(effects), max_delay = longest
    )
    @test simulate(delay, n) ≈ stack(expected, 1:n) rtol = 1.0e-8
end

@testitem "ReportEffects takes any process and names what it draws" setup = [Common] begin
    estimated = UncertainDelay(
        LogNormal, [Normal(1, 0.3), truncated(Normal(0.5, 0.2), 0, Inf)];
        max_delay = 4, cutoff = nothing
    )
    for (report_day, drawn) in (
            (
                broadcast_dayofweek(HierarchicalNormal(); link = identity),
                ["std", "ϵ_t"],
            ),
            (broadcast_window(HierarchicalNormal(), 3:3), ["std", "ϵ_t"]),
            (walk(), ["init", "std", "ϵ_t"]),
        )
        delay = ReportEffects(estimated; report_day)
        @test C.implements_prior_interface(delay)
        for obs in (
                ReportTriangle(PoissonError(), delay),
                RightTruncate(PoissonError(), delay),
            )
            model = as_turing_model(obs, missing, fill(20.0, 8))
            names = filter(!startswith("y_t"), variables(model))
            @test names == [
                "delay.param1"; "delay.param2"; "delay.report_day." .* drawn
            ]
        end
        @test_throws "ReportTriangle or a RightTruncate" LatentDelay(
            PoissonError(), delay
        )
    end
    @test_throws "longest delay" ReportEffects(walk(); report_day = walk())

    # Days are counted from the first observation, and the days after the last
    # one do not move them.
    holiday = ReportEffects(
        [0.5, 0.3, 0.2]; report_day = broadcast_window(FixedIntercept(1.0), 3:3)
    )
    aligned = C._from_first_observation(holiday, 5)
    @test simulate(aligned, 7)[:, 3:7] == simulate(holiday, 5)
end

@testitem "ReportTriangle draws and scores each cell at its own mean" setup = [Common] begin
    Random.seed!(72)
    pmf, n = [0.5, 0.3, 0.2], 7
    obs = ReportTriangle(PoissonError(), pmf)
    Y = collect(20.0:10.0:80.0)

    sim = simulate(obs, missing, Y).y_t
    @test size(sim.counts) == (n, 3)
    @test all(>=(0), sim.counts)
    @test simulate(obs, sim, Y).y_t.counts == sim.counts

    large = simulate(obs, missing, fill(1.0e8, n)).y_t.counts
    @test all(isapprox.(large ./ 1.0e8, pmf'; atol = 1.0e-3))

    # Only the observed cells are scored.
    masked = C.define_y_t(obs, Int.(sim.counts), Y; now = n)
    cells = [(t, d) for t in 1:n, d in 0:2 if t + d <= n]
    @test loglikelihood(as_turing_model(obs, masked, Y), (;)) ≈ sum(
        logpdf(Poisson(Y[t] * pmf[d + 1]), sim.counts[t, d + 1])
            for (t, d) in cells
    )
    # Their means sum over each day to what `RightTruncate` expects of it.
    so_far = [sum(Y[t] * pmf[d + 1] for (s, d) in cells if s == t) for t in 1:n]
    truncate = RightTruncate(PoissonError(), cumsum(pmf))
    @test simulate(truncate, missing, Y).expected ≈ so_far
end

@testitem "an estimated delay that is cut short is refused" setup = [Common] begin
    long(; kwargs...) = UncertainDelay(
        Gamma, [Normal(5, 0.1), Normal(3, 0.1)]; kwargs...
    )
    @test_throws "loses 0.89 of the delay" long(; max_delay = 7)
    @test_throws "loses 0.89 of the delay" long(; max_delay = 7, cutoff = 0.5)
    @test long(; max_delay = 60) isa UncertainDelay
    @test sum(simulate(long(; max_delay = 7, cutoff = nothing))) < 0.2
    # A process has no single mean to check at.
    @test UncertainDelay(LogNormal, [walk(), Gamma()]; max_delay = 1) isa
        UncertainDelay
end

@testitem "LatentDelay takes a PMF, a distribution or priors on one" setup = [Common] begin
    priors = [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)]
    delay = UncertainDelay(LogNormal, priors; max_delay = 15, cutoff = nothing)
    @test delay isa C.AbstractPriorModel
    # The PMF has to keep its length across draws.
    @test_throws ArgumentError UncertainDelay(
        LogNormal, priors; max_delay = nothing
    )
    Random.seed!(101)
    for _ in 1:20
        pmf = simulate(delay)
        @test length(pmf) == 16
        @test all(>=(0), pmf)
        # Delays past `max_delay` are lost.
        @test 0 < sum(pmf) <= 1 + 1.0e-8
    end

    Y = fill(100.0, 40)
    for given in ([0.3, 0.4, 0.3], truncated(Normal(5, 2), 0, Inf), delay)
        obs = LatentDelay(PoissonError(), given)
        @test obs isa C.AbstractObservationModel
        y = simulate(obs, missing, Y).y_t
        @test length(y) == length(Y) - observation_lead_in(obs)
        @test all(>=(0), y)
    end
end

@testitem "a delay distribution runs to its bound or its cutoff" setup = [Common] begin
    masses(d; kwargs...) = LatentDelay(
        PoissonError(), d; kwargs...
    ).delay.kernel

    # A truncated delay runs to its bound.
    bounded = truncated(Normal(5.0, 2.0), 0.0, 15.0)
    @test length(masses(bounded)) == 16
    @test sum(masses(bounded)) ≈ 1

    # Any other delay leaves out at most `cutoff`, and what it leaves out is
    # not spread over the delays kept.
    d = LogNormal(1.6, 0.5)
    for cutoff in (1.0e-3, 0.05)
        m = masses(d; cutoff)
        @test 1 - cutoff <= sum(m) < 1
        @test m == C.CR.delay_masses(d, length(m))
    end
    # A longest delay sets the length, however little is left by then.
    @test length(masses(d; max_delay = 60)) == 61
    @test masses(d; max_delay = 60)[eachindex(masses(d))] == masses(d)
    @test_throws "max_delay = 10" masses(d; max_delay = 10)
    @test length(masses(d; max_delay = 10, cutoff = 0.1)) == 11
    @test length(masses(d; width = 7)) < length(masses(d))
    @test_throws ArgumentError masses(Normal(5.0, 2.0))

    # The other delay components discretise a distribution in the same way.
    @test ReportingPMF(d).pmf.kernel == masses(d)
    @test ReportingCDF(d).cdf == cumsum(masses(d))
    # A PMF given as a vector still has to sum to one.
    @test_throws "sum to 1" LatentDelay(PoissonError(), masses(d))
end

@testitem "a delay on whole days gives its own share of each day" setup = [Common] begin
    using CensoredDistributions: double_interval_censored, primary_censored

    d, day = Gamma(5.0, 1.0), Uniform(0, 1)
    censored(; kwargs...) = double_interval_censored(d, day; kwargs...)
    delayed(d) = LatentDelay(PoissonError(), d)
    # Censoring by hand gives what an uncensored delay is turned into.
    @test delayed(censored(; interval = 1)).delay.kernel ≈
        delayed(d).delay.kernel
    for given in (censored(; interval = 1, upper = 15), Poisson(4))
        shares = pdf.(given, 0:15)
        kernel = delayed(given).delay.kernel
        @test kernel ≈ shares[eachindex(kernel)]
        @test ReportingPMF(given).pmf.kernel == kernel
        @test ReportingCDF(given).cdf == cumsum(kernel)
        for component in (RightTruncate, ReportTriangle)
            @test component(PoissonError(), given) isa component
        end
    end
    # A delay censored in part, or by the week, has no share for each day.
    for component in (LatentDelay, RightTruncate, ReportTriangle)
        @test_throws "a second time" component(
            PoissonError(), primary_censored(d, day)
        )
        @test_throws "interval 7" component(
            PoissonError(), censored(; interval = 7)
        )
    end
end

@testitem "LatentDelay recovers an uncertain delay's parameters" tags = [:sample] setup = [Common] begin
    using Turing, Statistics
    Random.seed!(20240716)
    # Reports of a smooth epidemic under a known delay.
    t = 1:60
    Y_t = 800.0 .* exp.(-((t .- 32) ./ 10.0) .^ 2) .+ 5.0
    μ0, σ0 = 1.5, 0.4
    truth = LatentDelay(PoissonError(), LogNormal(μ0, σ0); max_delay = 20)
    y = simulate(truth, missing, Y_t).y_t

    fit = LatentDelay(
        PoissonError(),
        UncertainDelay(
            LogNormal,
            [Normal(1.1, 0.4), truncated(Normal(0.6, 0.3), 0, Inf)];
            max_delay = 20
        )
    )
    chain = sample(
        as_turing_model(fit, y, Y_t),
        NUTS(0.8; adtype = Turing.AutoForwardDiff()), 1000; progress = false
    )
    @test mean(chain[@varname(delay.param1)]) ≈ μ0 atol = 0.15
    @test mean(chain[@varname(delay.param2)]) ≈ σ0 atol = 0.15
end

@testitem "LatentDelay takes a PMF for each day" setup = [Common] begin
    n = 20
    # The delay lengthens over time.
    pmfs = [[0.6 - 0.02t, 0.3, 0.1 + 0.02t] for t in 1:n]
    Y = 20.0 .* (1:n)
    expected(delay) = simulate(
        LatentDelay(PoissonError(), delay), missing, Y
    ).expected
    @test C._delay_timevarying(LatentDelay(PoissonError(), pmfs).delay)
    @test expected(pmfs) ≈
        [sum(pmfs[t][k + 1] * Y[t - k] for k in 0:2) for t in 3:n]
    # The same PMF every day is a fixed delay.
    @test expected(fill(pmfs[1], n)) ≈ expected(pmfs[1])

    for wrong in (
            [[0.5, 0.5], [0.3, 0.3, 0.4]], [[0.5, 0.4], [0.6, 0.5]],
            [[-0.1, 1.1], [0.5, 0.5]],
        )
        @test_throws Exception LatentDelay(PoissonError(), wrong)
    end

    # The lead-in needs PMFs as well as the days of the data.
    flat = DirectInfections(;
        Z = FixedIntercept(0.0), initialisation = Dirac(3.0)
    )
    model(k) = IDModel(flat, LatentDelay(PoissonError(), fill([0.5, 0.5], k)))
    @test_throws "10 are needed but 9 were given" simulate(model(9), fill(3, 9))
    @test simulate(model(10), fill(3, 9)).expected_y_t ≈ fill(exp(3), 9)
end

@testitem "UncertainDelay with a process as a parameter varies over time" setup = [Common] begin
    Random.seed!(81)
    delay = UncertainDelay(
        LogNormal, [walk(), truncated(Normal(0.4, 0.2), 0, Inf)]; max_delay = 8
    )
    @test C._delay_timevarying(delay)

    n = 15
    pmfs = simulate(delay, n)
    @test length(pmfs) == n
    @test all(==(9), length.(pmfs))
    @test all(p -> all(>=(0), p) && 0 < sum(p) <= 1 + 1.0e-8, pmfs)
    @test !allequal(pmfs)
    # It has no single PMF to give.
    @test_throws ArgumentError as_turing_model(delay)

    out = simulate(LatentDelay(PoissonError(), delay), missing, fill(100.0, n))
    @test length(out.expected) == length(out.y_t) == n - 8
end

@testitem "forecast extends a delay that varies over time" tags = [:sample] setup = [Common] begin
    using Turing
    Random.seed!(83)
    model = IDModel(
        direct(; initialisation = Normal(1.0, 0.5)),
        LatentDelay(
            PoissonError(),
            UncertainDelay(
                LogNormal, [walk(), truncated(Normal(0.4, 0.2), 0, Inf)];
                max_delay = 5
            )
        )
    )
    y = fill(5, 15)
    chain = sample(as_turing_model(model, y, 15), Prior(), 40; progress = false)
    @test size(forecast(model, y, chain, 7), 1) == size(chain, 1)
end

@testitem "a delay inside an Aggregate is counted in windows" setup = [Common] begin
    # The weekly totals are 1, 2, 3 and 4, each from the last day of its week.
    Y = zeros(28)
    Y[7:7:28] .= 1.0:4.0
    lag_two = [0.0, 0.0, 1.0]
    totals(obs) = simulate(obs, missing, Y).expected
    inside(pmf) = Aggregate(LatentDelay(PoissonError(), pmf), weekly)

    delayed = totals(inside(lag_two))
    @test delayed[7:7:28] == [0, 0, 1, 2]
    @test sum(delayed) == 3
    # Outside it the delay is counted in days, which moves each spike into the
    # next window.
    @test totals(
        LatentDelay(Aggregate(PoissonError(), weekly), lag_two)
    )[7:7:28] == [0, 1, 2, 3]

    # A delay as long as the series of windows leaves one of them, and a longer
    # one leaves none.
    one_left = totals(inside(fill(0.25, 4)))
    @test findall(!iszero, one_left) == [28]
    @test one_left[28] ≈ 2.5
    @test_throws Exception totals(inside(fill(0.2, 5)))

    model = IDModel(direct(), inside(fill(1 / 3, 3)))
    @test !isempty(rand(as_turing_model(model, fill(10, 28), 28)))
end

@testitem "an Aggregate scores the windows it has expected values and data for" setup = [Common] begin
    Y, y = fill(1.0, 28), fill(2, 28)
    delayed(pmf) = LatentDelay(Aggregate(PoissonError(), weekly), pmf)
    # Whether the count on `day` enters the likelihood.
    function scored(obs, day)
        moved = copy(y)
        moved[day] = 99
        at(data) = log_joint(as_turing_model(obs, data, Y))
        return at(y) != at(moved)
    end

    # A delay of seven days leaves the first window nothing to sum.
    uncovered = delayed(fill(1 / 8, 8))
    @test !scored(uncovered, 7)
    @test scored(uncovered, 14)
    @test simulate(uncovered, y, Y).expected[14:7:28] == [7, 7, 7]
    # A window covered in part is scored on the days it has.
    part = delayed([0.0, 0.0, 1.0])
    @test simulate(part, y, Y).expected[7] == 5
    @test scored(part, 7)
    # Nothing at all to score is an error.
    @test_throws Exception simulate(uncovered, fill(2, 8), fill(1.0, 8))

    # A window with no data drops out too, and comes back `missing`.
    agg = Aggregate(PoissonError(), weekly)
    gap = Vector{Union{Missing, Int}}(missing, 28)
    gap[[7, 21, 28]] .= [10, 12, 14]
    for data in (gap, C.concrete_observations(gap))
        out = simulate(agg, data, Y)
        @test ismissing(out.y_t[14])
        @test out.y_t[[7, 21, 28]] == [10, 12, 14]
        @test out.expected[7:7:28] == fill(7.0, 4)
        @test log_joint(as_turing_model(agg, data, Y)) ≈
            sum(logpdf.(Poisson(7.0), [10, 12, 14]))
    end
    # The same holds in a composed model, where the gaps are not drawn.
    model = as_turing_model(IDModel(direct(), agg), gap, 28)
    @test model().generated_y_t[[7, 21, 28]] == [10, 12, 14]
    @test !any(contains("y_t"), variables(model))
end

@testitem "a MissingObservations carrier reads like the series it replaces" setup = [Common] begin
    carrier = MissingObservations([1, 0, 3, 4], Bool[1, 0, 1, 1])
    @test size(carrier) == (4,)
    @test length(carrier) == 4
    @test eltype(carrier) == Union{Missing, Int}
    @test carrier[1] == 1
    @test ismissing(carrier[2])

    # A vector index keeps each value with its mask.
    masked = carrier[Bool[1, 1, 0, 1]]
    @test masked isa MissingObservations
    @test masked.value == [1, 0, 4]
    @test masked.present == Bool[1, 0, 1]
    @test carrier[[2, 3]].present == Bool[0, 1]
end

@testitem "LatentDelay delays each stratum along time" setup = [Common] begin
    pmf = [0.5, 0.3, 0.2]
    obs = LatentDelay(PoissonError(), pmf)
    out = simulate(obs, missing, repeat([1.0, 2.0, 3.0], 1, 12))
    @test out.expected ≈ repeat([1.0, 2.0, 3.0], 1, 10)
    @test length(out.y_t) == 30

    # Around a split in a stratified model too.
    infection = DirectInfections(;
        Z = Stratify(walk(), FixedIntercept(0.0)),
        initialisation = IID(Normal(log(20), 0.2))
    )
    streams = SplitObservations((a = PoissonError(), b = PoissonError()))
    y = (a = fill(5, 30), b = fill(1, 30))
    sim = simulate(IDModel(infection, LatentDelay(streams, pmf)), y)
    @test size(sim.I_t, 1) == 2
    @test length.(values(sim.generated_y_t)) == (30, 30)
end

@testitem "a reporting delay with priors is estimated" setup = [Common] begin
    using Statistics: mean

    Random.seed!(5)
    n, Y = 15, collect(50.0:5.0:120.0)
    priors = [Normal(1.0, 0.3), truncated(Normal(0.5, 0.2), 0, Inf)]
    steady = UncertainDelay(LogNormal, priors; max_delay = 6, cutoff = nothing)
    θ = [1.1, 0.4]
    delay = LogNormal(θ...)
    masses = C.CR.delay_masses(delay, 7)
    known = Dict(
        @varname(delay.param1) => θ[1], @varname(delay.param2) => θ[2]
    )

    # At known parameters both nowcasts match a fixed delay's.
    truncation = as_turing_model(
        RightTruncate(PoissonError(), steady), missing, Y
    )
    @test DynamicPPL.fix(truncation, known)().expected ≈
        Y .* reverse([cumsum(masses); fill(sum(masses), n - 7)])
    y = simulate(
        ReportTriangle(PoissonError(), masses ./ sum(masses)), missing, Y
    ).y_t
    fixed = as_turing_model(
        ReportTriangle(PoissonError(), delay; max_delay = 6, cutoff = 0.05),
        y, Y
    )
    estimated = as_turing_model(ReportTriangle(PoissonError(), steady), y, Y)
    @test loglikelihood(estimated, known) ≈ loglikelihood(fixed, (;))

    # Both also match sums written out by hand, with each mass averaged over
    # the time within the day of the first event.
    within = ((1:2000) .- 0.5) ./ 2000
    by_hand(d) = mean(
        u -> cdf(delay, d + 1 - u) - (d >= u ? cdf(delay, d - u) : 0.0), within
    )
    p = by_hand.(0:6)
    @test loglikelihood(estimated, known) ≈ sum(
        logpdf(Poisson(Y[t] * p[d + 1]), y.counts[t, d + 1])
            for t in 1:n, d in 0:6
    ) rtol = 1.0e-6
    reported = [sum(p[1:min(n - t + 1, 7)]) for t in 1:n]
    totals = round.(Int, Y .* reported)
    @test loglikelihood(
        as_turing_model(RightTruncate(PoissonError(), steady), totals, Y),
        known
    ) ≈ sum(logpdf.(Poisson.(Y .* reported), totals)) rtol = 1.0e-6

    # A process as a parameter gives each reference day its own delay.
    drifting = UncertainDelay(LogNormal, [walk(), priors[2]]; max_delay = 6)
    days = simulate(drifting, n)
    ages = C._completeness_by_age(days, n)
    @test ages[1] ≈ days[n][1]
    @test ages[3] ≈ sum(days[n - 2][1:3])
    @test ages[n] ≈ sum(days[1])
    for obs in (
            ReportTriangle(PoissonError(), drifting),
            RightTruncate(NegativeBinomialError(), drifting),
        )
        posterior = as_turing_model(obs, simulate(obs, missing, Y).y_t, Y)
        @test isfinite(logjoint(posterior, rand(posterior)))
    end

    # The triangle is sized by the delay's longest delay.
    sim = simulate(ReportTriangle(PoissonError(), steady), missing, Y)
    @test size(sim.y_t.counts) == (n, 7)
end

@testitem "modifiers of one series refuse strata by name" setup = [Common] begin
    Y = fill(10.0, 2, 5)
    for obs in (
            Ascertainment(PoissonError(), FixedIntercept(-1.0)),
            RightTruncate(PoissonError(), [0.5, 1.0]),
        )
        name = nameof(typeof(obs))
        @test_throws "SplitObservations($name(...))" simulate(
            obs, fill(3, 2, 5), Y
        )
        split = as_turing_model(SplitObservations(obs), fill(3, 2, 5), Y)
        @test isfinite(logjoint(split, (;)))
    end
end

@testitem "a model with an estimated reporting delay has an inferred log density" setup = [Common, LogDensities] begin
    spread = truncated(Normal(0.4, 0.2), 0, Inf)
    steady, drifting = (
        UncertainDelay(
            LogNormal, [meanlog, spread]; max_delay = 6, cutoff = nothing
        )
            for meanlog in (Normal(1.0, 0.3), walk())
    )
    # Enzyme forward can be wrong without an error when this is not inferred.
    for reporting in (steady, drifting)
        truncated_counts = RightTruncate(NegativeBinomialError(), reporting)
        for obs in (
                truncated_counts, ReportTriangle(PoissonError(), reporting),
                LatentDelay(
                    PrefixObservationModel(
                        ascertainment_dayofweek(truncated_counts), "Report"
                    ), steady
                ),
            )
            model = IDModel(renewal(), obs)
            y = simulate(model, missing, 10).generated_y_t
            density, x = log_density(as_turing_model(model, y, 10))
            @inferred Float64 LDP.logdensity(density, x)
        end
    end
end

@testitem "the parameters of an estimated delay are drawn by name" setup = [Common] begin
    meanlog, sdlog = Normal(1.0, 0.3), truncated(Normal(0.4, 0.2), 0, Inf)
    delay = UncertainDelay(
        LogNormal, [meanlog, sdlog]; max_delay = 6, cutoff = nothing
    )
    Y, y = collect(20.0:39.0), fill(25, 14)

    # The joint density is the priors' plus that of the delayed series.
    model = as_turing_model(LatentDelay(PoissonError(), delay), y, Y)
    at = Dict(@varname(delay.param1) => 0.9, @varname(delay.param2) => 0.5)
    masses = C.CR.delay_masses(LogNormal(0.9, 0.5), 7)
    delayed = [sum(masses[k + 1] * Y[t - k] for k in 0:6) for t in 7:20]
    @test Set(variables(model)) == Set(["delay.param1", "delay.param2"])
    @test logjoint(model, at) ≈ logpdf(meanlog, 0.9) + logpdf(sdlog, 0.5) +
        sum(logpdf.(Poisson.(delayed), y))

    # A parameter that changes over time leaves the other's name alone.
    drifting = UncertainDelay(LogNormal, [walk(), sdlog]; max_delay = 6)
    names = variables(
        as_turing_model(LatentDelay(PoissonError(), drifting), y, Y)
    )
    @test any(startswith("delay.param1."), names)
    @test "delay.param2" in names

    # A second estimated delay has to be told apart from the first.
    for inner in (
            LatentDelay(PoissonError(), delay),
            ascertainment_dayofweek(RightTruncate(PoissonError(), delay)),
            ReportTriangle(PoissonError(), drifting),
        )
        @test_throws "PrefixObservationModel" LatentDelay(inner, delay)
        @test LatentDelay(inner, [0.5, 0.5]) isa LatentDelay
    end
    @test_throws "PrefixObservationModel" RightTruncate(
        LatentDelay(PoissonError(), delay), delay
    )
    named = LatentDelay(
        PrefixObservationModel(LatentDelay(PoissonError(), delay), "Report"),
        delay
    )
    @test Set(variables(as_turing_model(named, fill(25, 8), Y))) == Set(
        [
            "delay.param1", "delay.param2", "Report.delay.param1",
            "Report.delay.param2",
        ]
    )
    streams = SplitObservations(
        (cases = LatentDelay(PoissonError(), delay), deaths = PoissonError())
    )
    @test LatentDelay(streams, delay) isa LatentDelay
end
