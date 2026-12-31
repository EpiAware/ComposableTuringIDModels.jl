# How much data a model needs and how much of it the delays use up.

@testitem "observation_lead_in follows every kind of observation chain" setup = [Common] begin
    delay(k) = fill(1 / k, k)
    counts = PoissonError()
    delayed = LatentDelay(counts, delay(5))
    level = FixedIntercept(0.0)
    aggregate(model, windows = weekly) = Aggregate(model, windows)
    split(cases, deaths) = SplitObservations((; cases, deaths))
    priors = UncertainDelay(
        LogNormal, [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)];
        max_delay = 8, cutoff = nothing
    )
    uneven = split(delayed, LatentDelay(counts, delay(9)))

    for (obs, lead_in) in (
            (counts, 0), (delayed, 4),
            # A chain adds up its delays.
            (LatentDelay(delayed, delay(30)), 4 + 29),
            (LatentDelay(Ascertainment(delayed, level), delay(4)), 4 + 3),
            # The bound of an estimated delay and the PMFs of a daily one give
            # their lengths.
            (LatentDelay(NegativeBinomialError(), priors), 8),
            (LatentDelay(counts, fill(delay(4), 40)), 3),
            # Modifiers that keep the length pass it on.
            (Ascertainment(delayed, level), 4),
            (RightTruncate(delayed, [0.5, 0.5]), 4),
            (TransformObservationModel(delayed), 4),
            (PrefixObservationModel(delayed, "a"), 4),
            (RecordExpectedObs(delayed), 4),
            # The delay of a triangle does not shorten the series.
            (ReportTriangle(counts, delay(3)), 0),
            # A delay inside an aggregation is in windows and one outside is in
            # days. A window reaching back before day 1 needs those days.
            (LatentDelay(aggregate(counts), delay(5)), 4),
            (aggregate(counts), 0), (aggregate(delayed), 4 * 7),
            (aggregate(counts, [0, 0, 7]), 4),
            (aggregate(delayed, [0, 0, 7]), 4 * 3 + 4),
            (aggregate(counts, [3, 0, 0, 5]), 2),
            # Streams run side by side, and report one each when they differ.
            (split(delayed, delayed), 4),
            (LatentDelay(split(delayed, delayed), delay(3)), 4 + 2),
            (SplitObservations(delayed, [1.0 1.0]), 4),
            (uneven, (cases = 4, deaths = 8)),
            (LatentDelay(uneven, delay(3)), (cases = 6, deaths = 10)),
            (Ascertainment(uneven, level), (cases = 4, deaths = 8)),
        )
        @test observation_lead_in(obs) == lead_in
    end

    # A model and a problem read their observation model.
    model = IDModel(direct(), delayed)
    @test observation_lead_in(model) == 4
    @test observation_lead_in(IDProblem(model, fill(10, 30))) == 4
    # A delay whose length is not known is an error and not a zero.
    @test_throws ArgumentError observation_lead_in(LatentDelay(counts, walk()))

    # It is what the expected series loses.
    for obs in (
            LatentDelay(delayed, delay(4)),
            LatentDelay(Ascertainment(counts, level), delay(6)),
            Ascertainment(delayed, level), TransformObservationModel(delayed),
            RightTruncate(delayed, [0.5, 0.5]),
            LatentDelay(NegativeBinomialError(), priors),
            LatentDelay(counts, fill(delay(4), 40)),
        )
        expected = simulate(obs, missing, fill(100.0, 40)).expected
        @test length(expected) == 40 - observation_lead_in(obs)
    end
end

@testitem "every observation is scored whatever the lead-in" setup = [Common] begin
    Random.seed!(1066)
    delayed(k) = LatentDelay(PoissonError(), fill(1 / k, k))
    # A tight walk keeps the expected series near 100, so moving one
    # observation is not lost to rounding.
    infection = renewal(;
        rt = walk(; init = Normal(0.0, 0.05), ϵ_t = Normal(0.0, 0.01)),
        initialisation = Normal(log(100.0), 0.1)
    )
    n = 40
    chain = LatentDelay(delayed(15), fill(1 / 30, 30))
    streams = SplitObservations((cases = delayed(5), deaths = delayed(20)))
    y = fill(100, n)
    function moved(y, i)
        y = copy(y)
        y[i] = 10^6
        return y
    end
    for (obs, data, shifted, lead_in) in (
            (chain, y, i -> (moved(y, i),), 43),
            (
                streams, (cases = y, deaths = y),
                i -> (
                    (cases = moved(y, i), deaths = y),
                    (cases = y, deaths = moved(y, i)),
                ), 19,
            ),
        )
        model = IDModel(infection, obs)
        @test data_fits(model, data, n)
        sim = simulate(model, data, n)
        @test length(sim.I_t) == n + lead_in
        @test sim.generated_y_t == data

        at = VarInfo(as_turing_model(model, data, n))
        score(data) = logjoint(as_turing_model(model, data, n), at)
        for i in (1, 21, n), other in shifted(i)
            @test score(other) != score(data)
        end
    end
end

@testitem "strata share one time axis" setup = [Common] begin
    # The lead-in lengthens the time axis and leaves the strata alone.
    model = IDModel(
        direct(; Z = Stratify(walk(), Hierarchy())),
        SplitObservations(
            LatentDelay(PoissonError(), fill(1 / 5, 5)), [1.0 1.0]
        )
    )
    @test observation_lead_in(model) == 4
    Y = Matrix{Union{Missing, Float64}}(missing, 1, 20)
    @test size(simulate(model, Y).I_t) == (2, 24)
    @test size(simulate(model, Y, (2, 20)).I_t) == (2, 24)
    @test data_requirements(model, Y, (2, 20)).series_length == 24

    # A bare error model reads the strata as one flat series, which is measured
    # on the time axis too.
    flat = IDModel(
        renewal(;
            rt = Replicate(walk(); n_strata = 3),
            initialisation = Normal(log(50.0), 0.2)
        ), PoissonError()
    )
    y = as_turing_model(flat, missing, (3, 8))(Xoshiro(119)).generated_y_t
    @test length(y) == 24
    @test data_fits(flat, y, (3, 8))
    @test simulate(flat, y, (3, 8)).generated_y_t == y
    # Too long, and not a whole number of strata.
    for wrong in (repeat(y, 2), y[1:23])
        @test_throws ArgumentError as_turing_model(flat, wrong, (3, 8))
    end

    # The streams of a split are one series each, so the number of strata does
    # not divide them.
    infection = DirectInfections(;
        Z = Stratify(walk(), FixedIntercept(0.0)),
        initialisation = IID(Normal(log(20), 0.2))
    )
    streams = (a = PoissonError(), b = PoissonError())
    y = (a = fill(5, 30), b = fill(1, 30))
    for obs in (
            SplitObservations(streams),
            SplitObservations(streams, reshape([1.0, 1.0], 2, 1)),
        )
        problem = IDProblem(IDModel(infection, obs), y)
        @test [s.n_supplied for s in data_requirements(problem)] == [30, 30]
        @test data_fits(problem.model, y, 30)
        @test_throws ArgumentError as_turing_model(
            problem.model, (a = fill(5, 40), b = y.b), 30
        )
    end
end

@testitem "a series of the wrong length is refused before sampling" setup = [Common] begin
    delayed = IDModel(direct(), LatentDelay(PoissonError(), fill(1 / 15, 15)))
    # The start of a longer series would not reach the likelihood.
    @test_throws "never be scored" as_turing_model(delayed, fill(10, 60), 40)
    # A shorter one is lined up with the end.
    @test simulate(delayed, fill(10, 30), 40).generated_y_t == fill(10, 30)

    # An aggregation counts its windows from the start, so its length is exact.
    exact = IDModel(direct(), Aggregate(PoissonError(), weekly))
    for part in (
            "takes exactly 28 values but 20 were supplied",
            "indexed against the expected series",
        )
        @test_throws part as_turing_model(exact, fill(10, 20), 28)
    end
end

@testitem "data that cannot be counts is refused before sampling" setup = [Common] begin
    build(obs, y, n = 3; infections = direct()) = as_turing_model(
        IDModel(infections, obs), y, n
    )
    refused(args...) = @test_throws "whole numbers" build(args...)
    accepted(args...) = @test build(args...) isa DynamicPPL.Model

    for obs in (
            PoissonError(), NegativeBinomialError(),
            LatentDelay(PoissonError(), [0.5, 0.5]),
        )
        refused(obs, [1.0, 2.5, 3.0])
        refused(obs, [1, -2, 3])
        refused(obs, [1.0, NaN, 3.0])
        refused(obs, [1.5, missing, 3.0])
        refused(obs, MissingObservations([1.5, 0.0, 1.0], [true, false, true]))
        accepted(obs, [1, 0, 3])
        accepted(obs, [1.0, 0.0, 3.0])
        accepted(obs, [1, missing, 3])
        accepted(obs, MissingObservations([1.0, NaN, 1.0], [true, false, true]))
        accepted(obs, missing)
    end
    accepted(NormalError(), [1.5, -2.0, 3.0])

    # The message names the error model, the value and the stream.
    split = SplitObservations((cases = PoissonError(), sites = NormalError()))
    accepted(split, (cases = [1, 2, 3], sites = [0.5, -1.5, 2.0]))
    @test_throws ["PoissonError", "`cases`", "2.5"] build(
        split, (cases = [1, 2.5, 3], sites = [0.5, -1.5, 2.0])
    )
    infections = direct(; Z = Stratify(walk(), Hierarchy()))
    @test_throws "whole numbers" build(
        SplitObservations(PoissonError()), [1 2 3; 1 2.5 3], (2, 3); infections
    )

    # Only the days an aggregation reports on are read.
    windows = Aggregate(PoissonError(), [0, 2])
    accepted(windows, [NaN, 3.0, NaN, 4.0], 4)
    refused(windows, [0.0, 3.5, 0.0, 4.0], 4)
end

@testitem "data_requirements reports what a model needs" setup = [Common] begin
    chain = LatentDelay(
        LatentDelay(PoissonError(), fill(1 / 15, 15)), fill(1 / 30, 30)
    )
    model = IDModel(direct(), chain)

    report = data_requirements(model, 60)
    @test report.n == 60
    @test report.series_length == 60 + 43
    @test length(report) == 1
    stream = report[:y_t]
    @test stream === report[1] === only(collect(report))
    @test stream.name === :y_t
    @test stream.n_required == stream.n_max == stream.n_scored == 60
    @test stream.lead_in == 43
    @test stream.shape === :series
    @test stream.alignment === :right
    @test stream.fields == ()
    @test stream.n_supplied === nothing
    @test data_fits(report)
    @test_throws KeyError report[:nope]

    @test data_requirements(model, fill(10, 60), 60)[:y_t].n_supplied == 60
    # A shorter series fits and a longer one does not.
    @test [data_fits(model, fill(10, k), 60) for k in 59:61] == [1, 1, 0]
    @test data_fits(model, missing, 60)

    # A problem reads the number of observations from its data.
    problem = IDProblem(model, fill(10, 60))
    text(args...) = repr(MIME"text/plain"(), data_requirements(args...))
    @test data_requirements(problem).n == 60
    @test text(problem) == text(model, fill(10, 60), 60)
end

@testitem "data_requirements reads each shape of data" setup = [Common] begin
    n, pmf = 30, fill(1 / 5, 5)
    plain = LatentDelay(PoissonError(), pmf)
    binomial = LatentDelay(BinomialError(), pmf)
    triangle = ReportTriangle(PoissonError(), fill(1 / 3, 3))
    cells = fill(2, n, 3)
    y = fill(3, n)
    # Each has one count per day, however it is given.
    for (obs, data, shape) in (
            (plain, y, n), (plain, MissingObservations(y, trues(n)), n),
            (plain, fill(3, 2, n), (2, n)),
            (binomial, (; y, N = 20), n), (binomial, (; y, N = fill(20, n)), n),
            (triangle, cells, n),
            (triangle, C.define_y_t(triangle, cells, fill(20.0, n)), n),
        )
        stream = data_requirements(obs, data, shape)[:y_t]
        @test stream.n_supplied == stream.n_required == n
        @test stream.fields == (obs === binomial ? (:y, :N) : ())
        @test stream.shape === (obs === triangle ? :triangle : :series)
        @test stream.alignment === :right
    end
    @test data_fits(binomial, (y = missing, N = 20), n)
    @test data_fits(triangle, missing, n)
    @test data_fits(triangle, fill(2, n - 1, 3), n)
    @test !data_fits(triangle, fill(2, n + 1, 3), n)
    delayed = LatentDelay(triangle, pmf)
    @test data_fits(delayed, cells, n)
    @test !data_fits(delayed, fill(2, n + 1, 3), n)
end

@testitem "data_requirements reports a split stream by stream" setup = [Common] begin
    n = 40
    delayed(k) = LatentDelay(PoissonError(), fill(1 / k, k))
    streams = SplitObservations((cases = delayed(5), deaths = delayed(20)))
    report = data_requirements(streams, n)
    @test [s.name for s in report] == [:cases, :deaths]
    @test [s.n_required for s in report] == [n, n]
    @test [s.lead_in for s in report] == [4, 19]
    # The one series covers the longest lead-in, which leaves the other stream
    # room for earlier data.
    @test report.series_length == n + 19
    @test [s.n_max for s in report] == [n + 15, n]
    fits(k) = data_fits(streams, (cases = fill(10, k), deaths = fill(1, n)), n)
    @test fits(n + 15)
    @test !fits(n + 16)

    # Each stream is checked against its own data, or the series they share.
    supplied = data_requirements(
        streams, (cases = fill(10, n), deaths = fill(1, n - 5)), n
    )
    @test [s.n_supplied for s in supplied] == [n, n - 5]
    @test data_fits(supplied)
    @test data_fits(streams, fill(10, n), n)

    # The trials of a binomial stream are not another stream.
    mixed = data_requirements(
        SplitObservations((cases = PoissonError(), share = BinomialError())),
        (cases = fill(10, n), share = (y = fill(3, n), N = 50)), n
    )
    @test length(mixed) == 2
    @test mixed[:share].fields == (:y, :N)
    @test mixed[:share].n_supplied == n
    @test data_fits(mixed)
end

@testitem "data_requirements counts the windows an Aggregate scores" setup = [Common] begin
    n = 28
    agg = Aggregate(PoissonError(), weekly)
    inside = Aggregate(LatentDelay(PoissonError(), fill(1 / 3, 3)), weekly)
    outside = LatentDelay(agg, fill(1 / 8, 8))
    # A delay lengthens the series and not the data: by two windows inside the
    # aggregation and by seven days outside it.
    for (obs, extra) in ((agg, 0), (inside, 14), (outside, 7))
        report = data_requirements(obs, fill(10, n), n)
        @test report.series_length == n + extra
        @test report[:y_t].n_required == report[:y_t].n_supplied == n
        @test report[:y_t].n_scored == 4
        @test report[:y_t].lead_in == extra
        @test report[:y_t].alignment === :exact
        @test data_fits(report)
        @test !data_fits(obs, fill(10, n - 1), n)
    end
    @test C._needs_input_calendar(agg)
    @test !C._needs_input_calendar(PoissonError())
end

@testitem "a requirements report prints what to supply" setup = [Common] begin
    text(x) = repr(MIME"text/plain"(), x)
    streams = SplitObservations(
        (
            cases = LatentDelay(PoissonError(), fill(1 / 5, 5)),
            deaths = BinomialError(),
        )
    )
    out = text(data_requirements(streams, 40))
    for part in (
            "40 observations per stream", "infection series built at length 44",
            "cases: 40 values, after a lead-in of 4", "deaths: 40 values",
            "up to 44 if earlier data exists",
        )
        @test contains(out, part)
    end

    # With data it also says how much there is, in capitals when that is wrong.
    agg = Aggregate(PoissonError(), weekly)
    fits, short = (data_requirements(agg, fill(10, k), 28) for k in (28, 20))
    line = "y_t: 28 values, 4 of them scored — supplied 28"
    @test repr(fits) == "DataRequirements(28 observations, 1 stream, series 28)"
    @test repr(fits[:y_t]) == text(fits[:y_t]) == line
    @test contains(text(fits), line)
    @test contains(text(short), "SUPPLIED 20")
    @test data_fits(fits) && data_fits(fits[:y_t])
    @test !data_fits(short)
    @test !data_fits(short[:y_t])
end

@testitem "observation_streams counts the streams of a data value" setup = [Common] begin
    using ComposableTuringIDModels: observation_streams

    counts, binomial = PoissonError(), BinomialError()
    delayed = LatentDelay(counts, fill(1 / 4, 4))
    triangle = ReportTriangle(counts, [0.5, 0.3, 0.2])
    series, strata = fill(5.0, 10), fill(5.0, 2, 10)
    cells = [10 5 2; 12 6 3]
    for (obs, data, streams) in (
            (counts, strata, 2), (counts, series, nothing),
            (counts, missing, nothing), (delayed, strata, 2),
            # The trials of a binomial go with its counts.
            (counts, (y = series,), nothing), (counts, (y = strata,), 2),
            (binomial, (y = series, N = series), nothing),
            (binomial, (y = strata, N = strata), 2),
            # The columns of a triangle are delays.
            (triangle, cells, nothing),
            (LatentDelay(triangle, [0.5, 0.5]), cells, nothing),
            (SplitObservations(triangle), (a = cells, b = cells), 2),
        )
        @test observation_streams(obs, data) === streams
        # A model and a problem read their observation model.
        model = IDModel(direct(), obs)
        @test observation_streams(model, data) === streams
        ismissing(data) && continue
        @test observation_streams(IDProblem(model, data), data) === streams
    end
end

@testitem "forecast adds the lead-in itself" tags = [:sample] setup = [Common] begin
    using Turing
    Random.seed!(1068)
    model = IDModel(
        direct(; initialisation = Normal(1.0, 0.5)),
        LatentDelay(PoissonError(), fill(1 / 6, 6))
    )
    y = fill(5, 20)
    problem = IDProblem(model, y)
    draw(model) = sample(model, Prior(), 20; progress = false)
    chain = draw(as_turing_model(model, y, length(y)))
    @test size(forecast(model, y, chain, 3), 1) == 20
    @test size(forecast(problem, draw(as_turing_model(problem)), 3), 1) == 20
end
