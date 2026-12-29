@testsnippet Forecasts begin
    using Turing: Prior, sample
    using LogExpFunctions: logistic

    # Draws from the prior stand in for a fit.
    fit(model, y, draws = 10) = sample(
        Xoshiro(1), as_turing_model(model, y), Prior(), draws; progress = false
    )
    infections(model, chain, n) = [
        q.I_t for q in
            vec(returned(as_turing_model(model.infection_model, n), chain))
    ]
    values_of(chain, name) = stack(vec(chain[name]))
end

@testitem "IDProblem pairs a model with its data" setup = [Common] begin
    using Accessors: @set

    model = IDModel(direct(), LatentDelay(PoissonError(), fill(1 / 5, 5)))
    # A blank series fixes the length before there are observations.
    waiting = IDProblem(model, Vector{Missing}(missing, 20))
    @test waiting.model === model
    @test length(simulate(waiting).generated_y_t) == 20
    @test data_requirements(waiting).n == 20
    # Blank days are counted as supplied, as gaps are.
    @test data_requirements(waiting)[1].n_supplied == 20
    @test data_fits(data_requirements(waiting))
    # `missing` by itself has no length.
    @test_throws ArgumentError IDProblem(model, missing)

    # Setting the data gives what the constructor gives.
    y = fill(5, 20)
    fitted = @set waiting.data = y
    @test fitted.model === model
    @test fitted.data == IDProblem(model, y).data == y
    @test all(ismissing, waiting.data)
    # So does the model with the data.
    @test variables(as_turing_model(fitted)) ==
        variables(as_turing_model(model, y, 20))

    # The length comes from the data and is not given again.
    for n in (30, (2, 30))
        @test_throws ArgumentError data_requirements(fitted, n)
    end
end

@testitem "IDProblem takes an observation model that needs no infections" setup = [Common] begin
    using ComposedDistributions, DistributionsInference, LoweredDistributions
    using ComposableTuringIDModels: AbstractObservationModel, forecast
    using DynamicPPL: DynamicPPL, @model

    delay = uncertain(LogNormal(1.0, 0.5); mu = Normal(1, 0.5))
    events = ObservedEvents(sequential(:onset_report => delay))
    records = (;
        onset = [0, 2, 5], report = [3, missing, 9], cut_off = fill(12, 3),
    )
    problem = IDProblem(events, (; records))
    model = as_turing_model(problem)
    @test variables(model) == ["events.onset_report.mu"]
    drawn = rand(Xoshiro(1), model)
    @test loglikelihood(model, drawn) ≈ loglikelihood(
        as_turing_model(events, (; records), missing), drawn
    )
    @test sprint(show, MIME"text/plain"(), problem) == """
        IDProblem
        ├─ observation: ObservedEvents
        └─ data: 3 records"""

    # Counts around one rate, which no infections give.
    struct SteadyCounts <: AbstractObservationModel end
    @model function ComposableTuringIDModels.as_turing_model(
            ::SteadyCounts, y_t, ::Missing
        )
        rate ~ Exponential(10.0)
        y_t ~ product_distribution(fill(Poisson(rate), length(y_t)))
        return (; y_t, expected = rate)
    end
    counts = [3, 5, 4]
    steady = IDProblem(SteadyCounts(), counts)
    @test loglikelihood(as_turing_model(steady), (; rate = 4.0)) ≈
        sum(logpdf.(Poisson(4.0), counts))

    @test_throws "no infection process" data_requirements(steady)
    @test_throws "no infection process" forecast(steady, nothing, 3)
    @test_throws "needs an infection process" IDProblem(PoissonError(), counts)
end

@testitem "IDProblem refuses streams that disagree" setup = [Common] begin
    using Accessors: @set

    # `cases` gives the number of observations and `deaths` can contradict it.
    streams = IDModel(
        direct(),
        SplitObservations((cases = PoissonError(), deaths = PoissonError()))
    )
    counts(cases, deaths) = (cases = fill(5, cases), deaths = fill(1, deaths))
    blank = Vector{Missing}(missing, 20)
    problem = IDProblem(streams, counts(30, 30))
    @test_throws ArgumentError IDProblem(streams, counts(30, 40))
    @test_throws ArgumentError @set problem.data = counts(30, 40)

    # A shorter stream is lined up with the end, and the trials of a binomial
    # are not a stream.
    for (model, data) in (
            (streams, counts(30, 20)),
            (streams, (cases = blank, deaths = blank)),
            (IDModel(direct(), PoissonError()), fill(5, 30)),
            (
                IDModel(direct(), BinomialError()),
                (y = fill(5, 30), N = fill(20, 30)),
            ),
        )
        @test IDProblem(model, data) isa IDProblem
    end
end

@testitem "IDProblem prints its component tree and a data summary" setup = [Common] begin
    counts = PoissonError()
    streams = SplitObservations((cases = counts, deaths = counts))
    strata = direct(;
        Z = Stratify(walk(), FixedIntercept(0.0)),
        initialisation = IID(Normal())
    )
    blank = Vector{Missing}(missing, 30)
    y = fill(5, 30)
    simulating = "none, 30 time points (simulating from the prior)"
    for (infection, obs, data, summary) in (
            (direct(), PoissonError(), y, "30 observations (Int64)"),
            (direct(), PoissonError(), blank, simulating),
            (
                direct(), PoissonError(), [missing; fill(5, 29)],
                "30 observations, 1 missing",
            ),
            (
                direct(), streams, (cases = y, deaths = y),
                "30 observations in each of cases, deaths",
            ),
            (direct(), streams, (cases = blank, deaths = blank), simulating),
            (
                direct(), BinomialError(), (; y, N = y),
                "30 observations in each of y, N",
            ),
            (
                strata, PoissonError(), fill(5, 2, 30),
                "2 strata x 30 observations",
            ),
            (
                strata, PoissonError(), Matrix{Missing}(missing, 2, 30),
                simulating,
            ),
        )
        problem = IDProblem(IDModel(infection, obs), data)
        tree = repr(MIME"text/plain"(), problem)
        @test startswith(tree, "IDProblem\n")
        @test contains(tree, "├─ infection: DirectInfections")
        @test contains(tree, "├─ observation: $(nameof(typeof(obs)))")
        @test contains(tree, "└─ data: $summary")
        @test repr(problem) == "IDProblem"
    end
end

@testitem "the shape of a model is read from its data and its streams" setup = [Common] begin
    using ComposableTuringIDModels: _obs_data_shape

    counts, binomial = PoissonError(), BinomialError()
    template = SplitObservations(counts)
    # Three infection strata seen as one stream.
    mapped = SplitObservations(counts, [1.0 1.0 1.0])
    named = SplitObservations((a = counts, b = counts))
    triangle = ReportTriangle(counts, [0.5, 0.3, 0.2])
    nested = LatentDelay(mapped, [0.5, 0.3, 0.2])

    series, strata = fill(5, 4), fill(5, 2, 4)
    streams = (a = series, b = series)
    cells = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
    blank = Vector{Missing}(missing, 4)
    for (obs, data, shape) in (
            (counts, series, 4), (counts, strata, (2, 4)), (counts, missing, 4),
            # Every error reads its counts from `y`, and a binomial its trials
            # beside them.
            (counts, (y = series,), 4), (counts, (y = strata,), (2, 4)),
            (binomial, (y = series, N = series), 4),
            (binomial, (y = strata, N = strata), (2, 4)),
            # A map or names give the strata with or without data.
            (mapped, fill(5, 1, 4), (3, 4)), (mapped, missing, (3, 4)),
            (mapped, blank, (3, 4)), (nested, fill(5, 1, 4), (3, 4)),
            (nested, missing, (3, 4)), (named, streams, (2, 4)),
            (named, missing, (2, 4)), (named, blank, (2, 4)),
            # A template has only the data to go by.
            (template, streams, (2, 4)), (template, missing, 4),
            # The axes of a triangle are days and delays.
            (triangle, cells, 4), (triangle, missing, 4),
            (triangle, C.define_y_t(triangle, cells, fill(20.0, 4)), 4),
            (LatentDelay(triangle, [0.5, 0.5]), cells, 4),
        )
        # The shape is used inside a model, so its type has to be known.
        @test shape == @inferred _obs_data_shape(obs, data, 4)
    end
end

@testitem "a model takes its shape from its data by every route" setup = [Common] begin
    using LogExpFunctions: logistic

    prevalence = direct(; transformation = logistic)
    strata = direct(; Z = Stratify(walk(), Hierarchy()))
    triangle = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
    cells = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
    trials = (y = fill(5, 12), N = fill(20, 12))
    blank = Vector{Missing}(missing, 12)
    named = SplitObservations((a = PoissonError(), b = PoissonError()))
    for (infection, obs, data, shape) in (
            (direct(), triangle, cells, (4,)),
            (
                direct(), triangle,
                C.define_y_t(triangle, cells, fill(20.0, 4)), (4,),
            ),
            (prevalence, BinomialError(), trials, (12,)),
            # One number of trials for every day, listed first.
            (prevalence, BinomialError(), (N = 20, y = trials.y), (12,)),
            (
                strata, SplitObservations(PoissonError(), [1.0 1.0 1.0]),
                Matrix{Union{Missing, Float64}}(missing, 1, 12), (3, 12),
            ),
            (strata, named, blank, (2, 12)),
            # Named streams of an infection model with no strata share its one
            # series, and so do weights on one stratum.
            (direct(), named, blank, (12,)),
            (direct(), LatentDelay(named, [0.5, 0.5]), blank, (13,)),
            (
                direct(), SplitObservations(PoissonError(), [0.7; 0.3;;]),
                (a = blank, b = blank), (12,),
            ),
        )
        model = IDModel(infection, obs)
        for built in (
                as_turing_model(model, data),
                as_turing_model(IDProblem(model, data)),
            )
            @test size(built().I_t) == shape
        end
    end
    # Rows of data and weights on several strata need infections with strata.
    for (obs, data) in (
            (PoissonError(), fill(5, 2, 12)),
            (SplitObservations(PoissonError()), fill(5, 2, 12)),
            (SplitObservations(PoissonError(), [0.7 0.3]), fill(5, 1, 12)),
        )
        @test_throws "strata axis" as_turing_model(
            IDModel(direct(), obs), data
        )()
    end
end

@testitem "an infection model has strata when a part of it does" setup = [Common] begin
    using ComposableTuringIDModels: draws_strata

    pair = Replicate(walk(); n_strata = 2)
    for (model, strata) in (
            (direct(), false), (renewal(), false),
            (direct(; Z = Stratify(walk(), Hierarchy())), true),
            (direct(; Z = TransformLatentModel(pair, x -> 2 .* x)), true),
            (Renewal([0.5, 0.5], ImportedCases(pair)), true),
            (CombineInfections([direct(), direct()]), true),
            (RecordExpectedInfections(direct(; Z = pair)), true),
        )
        @test draws_strata(model) == strata
    end
end

@testitem "forecast carries every kind of model on" tags = [:sample] setup = [Common, Forecasts] begin
    using ComposableTimeSeries: AR, Differencing

    Random.seed!(101)
    T, h = 15, 5
    counts = PoissonError()
    strata = direct(;
        Z = Stratify(walk(), FixedIntercept(0.0)),
        initialisation = IID(Normal(log(20.0), 0.3))
    )
    interval = UncertainDelay(
        LogNormal, [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)];
        max_delay = 10, cutoff = nothing
    )
    gaps = Vector{Union{Missing, Int}}(fill(5, T))
    gaps[[4, 9]] .= missing
    for (infection, obs, y) in (
            (direct(), counts, fill(5, T)), (direct(), counts, gaps),
            (direct(; Z = LatentSeries(AR(1))), counts, fill(5, T)),
            (strata, counts, fill(5, 2, T)),
            (
                strata, SplitObservations((a = counts, b = counts)),
                (a = fill(5, T), b = fill(5, T)),
            ),
            # Two streams of the same infections.
            (
                direct(), SplitObservations((a = counts, b = counts)),
                (a = fill(5, T), b = fill(5, T)),
            ),
            # The parameters of an estimated interval do not grow with the
            # series.
            (renewal(; generation_time = interval), counts, fill(5, T)),
            (
                Renewal(;
                    generation_time = Gamma(6.5, 0.62),
                    rt = LatentSeries(
                        Differencing(2);
                        init = [Normal(0.0, 0.2), Normal(0.0, 0.1)],
                        ϵ_t = HierarchicalNormal(;
                            std = truncated(Normal(0, 0.02), 0, Inf)
                        )
                    ),
                    initialisation = Normal(log(1.0), 0.1)
                ), counts, fill(5, T),
            ),
        )
        model = IDModel(infection, obs)
        chain = fit(model, y)
        # The counts are not parameters, gaps included.
        @test !any(contains("y_t"), string.(keys(chain)))
        ahead = forecast(Xoshiro(2), model, y, chain, h)
        @test size(ahead, 1) == 10

        shape(n) = infection === strata ? (2, n) : n
        for (before, after) in zip(
                infections(model, chain, shape(T)),
                infections(model, ahead, shape(T + h))
            )
            days = T + h
            @test size(after)[end] == days
            @test selectdim(after, ndims(after), 1:T) ≈ before
        end
        # Every day is drawn, the ones with data and the gaps among them.
        y isa Vector || continue
        drawn = values_of(ahead, @varname(y_t))
        @test size(drawn) == (T + h, 10)
        @test all(x -> x isa Integer && x >= 0, drawn)
    end
end

@testitem "forecast takes a problem, a generator and a horizon" tags = [:sample] setup = [Common, Forecasts] begin
    using ComposableTimeSeries: ComposableTimeSeries

    @test forecast === ComposableTimeSeries.forecast
    model = IDModel(direct(; initialisation = Normal(1.0, 0.5)), PoissonError())
    y = fill(5, 10)
    chain = fit(model, y, 5)
    last_day(fc) = vec(fc[@varname(y_t[12])])
    drawn = last_day(forecast(Xoshiro(2), model, y, chain, 3))
    @test last_day(forecast(Xoshiro(2), model, y, chain, 3)) == drawn
    problem = IDProblem(model, y)
    @test last_day(forecast(Xoshiro(2), problem, chain, 3)) == drawn
    @test_throws "unsupported keyword argument" forecast(
        model, y, chain, 3; rng = Xoshiro(2)
    )
    @test_throws ArgumentError forecast(model, y, chain, 0)
end

@testitem "forecast refuses a correlated latent stream" tags = [:sample] setup = [Common, Forecasts] begin
    using LinearAlgebra: I

    # The days are drawn together, so the horizon cannot be drawn alone.
    struct Correlated <: C.AbstractPriorModel end
    @model function C.as_turing_model(::Correlated, n)
        Σ = [exp(-abs(i - j) / 5) for i in 1:n, j in 1:n] + 1.0e-6 * I
        z ~ MvNormal(zeros(n), Σ)
        return z
    end
    model = IDModel(direct(; Z = Correlated()), PoissonError())
    y = fill(5, 15)
    @test_throws ArgumentError forecast(model, y, fit(model, y), 5)
end

@testitem "forecast works out a recorded quantity again" tags = [:sample] setup = [Common, Forecasts] begin
    # A recorded series is stored with the parameters and is not one.
    model = IDModel(RecordExpectedInfections(renewal()), PoissonError())
    y = fill(5, 18)
    chain = fit(model, y)
    @test all(==(18), length.(vec(chain[:exp_I_t])))
    ahead = forecast(model, y, chain, 5)
    @test all(==(23), length.(vec(ahead[:exp_I_t])))
end

@testitem "forecast of a binomial takes the trials of the horizon" setup = [Common, Forecasts] begin
    y = (y = fill(20, 10), N = fill(1000, 10))
    model = IDModel(
        direct(; transformation = logistic, initialisation = Normal(-3.0, 0.2)),
        BinomialError()
    )
    chain = fit(model, y)
    for args in ((model, y), (IDProblem(model, y),))
        ahead = forecast(args..., chain, 3; future = (N = fill(1000, 3),))
        @test size(ahead, 1) == 10
    end
    @test_throws "future = (; N = ...)" forecast(model, y, chain, 3)
    @test_throws DimensionMismatch forecast(
        model, y, chain, 3; future = (N = fill(1000, 2),)
    )
end

@testitem "forecast draws from a prior whose counts would overflow" setup = [Common, Forecasts] begin
    y = fill(100, 12)
    model(level) = IDModel(
        direct(; initialisation = level), NegativeBinomialError()
    )
    # Only the latent tail comes from the prior, so its infinite means never
    # reach the counts.
    wild = model(Normal(800.0, 1.0))
    @test_throws DomainError simulate(wild, missing, 12)
    chain = fit(model(Normal(log(50), 0.1)), y)
    @test size(forecast(wild, y, chain, 4), 1) == 10
    # A fitted draw that is infinite has nothing to forecast.
    @test_throws "infinite infections" forecast(wild, y, fit(wild, y), 4)
end

@testitem "forecast keeps the fitted path or refuses" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: forecast, IID
    using ComposableTimeSeries: RandomWalk
    n, h = 20, 6
    y = fill(20, n)
    length_scale = truncated(Normal(0, 10); lower = 1)
    function fit(Z)
        model = IDModel(
            DirectInfections(; Z, initialisation = Normal(3.0, 0.1)),
            PoissonError()
        )
        chain = sample(
            Xoshiro(1), as_turing_model(model, y), Prior(), 3; progress = false
        )
        return model, chain
    end
    infections(model, chain, n) = map(
        q -> q.I_t,
        vec(returned(as_turing_model(model.infection_model, n), chain))
    )
    for latent in (
            LatentSeries(RandomWalk()), ExactGP(; length_scale),
            HilbertSpaceGP(; length_scale, steps = n + h),
        )
        model, chain = fit(latent)
        fc = forecast(Xoshiro(2), model, y, chain, h)
        for (fitted, ahead) in zip(
                infections(model, chain, n), infections(model, fc, n + h)
            )
            @test ahead[1:n] ≈ fitted
        end
    end
    for (latent, name) in (
            HilbertSpaceGP(; length_scale) => "HilbertSpaceGP",
            ConcatLatentModels([IID(Normal()), IID(Normal())]) =>
                "ConcatLatentModels",
        )
        model, chain = fit(latent)
        @test_throws "`Z` ($name)" forecast(model, y, chain, h)
    end
end

@testitem "forecast gives final counts when the data are truncated" setup = [Common, Forecasts] begin
    # The final count is a million a day, large enough that Poisson noise is
    # 0.1% of it.
    million = Normal(log(1.0e6), 1.0e-6)
    flat = direct(; Z = FixedIntercept(0.0), initialisation = million)
    two = direct(;
        Z = Stratify(FixedIntercept(0.0), FixedIntercept(0.0)),
        initialisation = million
    )
    truncate = RightTruncate(PoissonError(), [0.2, 0.5, 0.3])
    n, h = 10, 4
    reported = 1.0e6 .* [ones(8); 0.7; 0.2]
    final = [reported; fill(1.0e6, h)]
    counts = round.(Int, reported)
    streams = SplitObservations((admissions = truncate, tests = PoissonError()))
    for (infection, obs, y, horizon, expected) in (
            (flat, truncate, counts, h, (@varname(y_t) => final,)),
            # Weekly totals, truncated by the week.
            (
                flat, Aggregate(truncate, weekly), fill(10^6, 21), 14,
                (@varname(y_t) => 7.0e6 .* [1, 0.7, 0.2, 1, 1],),
            ),
            (
                two, streams, (admissions = counts, tests = fill(10^6, n)), h,
                (
                    @varname(admissions.y_t) => final,
                    @varname(tests.y_t) => fill(1.0e6, n + h),
                ),
            ),
        )
        model = IDModel(infection, obs)
        ahead = forecast(Xoshiro(2), model, y, fit(model, y, 5), horizon)
        for (name, values) in expected
            drawn = values_of(ahead, name)
            @test all(isapprox.(drawn, values; rtol = 0.01))
        end
    end

    # A triangle, given as counts by reference day and delay.
    triangle = IDModel(flat, ReportTriangle(PoissonError(), [0.2, 0.5, 0.3]))
    cells = round.(Int, 1.0e6 .* repeat([0.2 0.5 0.3], n))
    whole = forecast(Xoshiro(2), triangle, cells, fit(triangle, cells, 5), h)
    y_t = first(whole[@varname(y_t)])
    @test size(y_t) == (n + h, 3)
    @test all(isapprox.(sum(y_t; dims = 2), 1.0e6; rtol = 0.01))
end

@testitem "forecast continues effects from the first observation" setup = [Common, Forecasts] begin
    using Statistics: mean

    # The seven days of a week have means of 1 to 7 million, and the delay adds
    # three days before the first observation.
    counting = TransformLatentModel(
        FixedIntercept(0.0), x -> float.(1:length(x))
    )
    week = Ascertainment(
        PoissonError(), broadcast_dayofweek(counting; link = identity),
        (x, y) -> x .* y, "DayofWeek"
    )
    late = LatentDelay(week, [0.0, 0.0, 0.0, 1.0])
    level = walk(;
        init = Normal(log(1.0e6), 1.0e-6), ϵ_t = FixedIntercept(0.0)
    )
    model = IDModel(
        direct(;
            Z = broadcast_weekly(level), initialisation = Normal(0, 1.0e-6)
        ), late
    )
    n, h = 10, 6
    y = fill(10^6, n)
    ahead = forecast(Xoshiro(2), model, y, fit(model, y, 5), h)
    @test vec(mean(values_of(ahead, @varname(y_t)); dims = 2)) ≈
        1.0e6 .* mod1.(1:(n + h), 7) rtol = 0.01

    # The fitted infections are kept where the weeks step.
    stepping = IDModel(
        direct(;
            Z = broadcast_weekly(walk()), initialisation = Normal(3, 0.1)
        ), late
    )
    @test size(forecast(stepping, y, fit(stepping, y, 5), h), 1) == 5
end

@testitem "Wren fits a problem" begin
    # Wren needs a version of FlexiChains that Turing does not accept, so its
    # tests run in an environment of their own.
    env = joinpath(@__DIR__, "..", "..", "wren")
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$env`
    setup = "using Pkg; Pkg.instantiate()"
    @test success(pipeline(`$julia -e $setup`; stdout, stderr))
    tests = joinpath(env, "runtests.jl")
    @test success(pipeline(`$julia $tests`; stdout, stderr))
end
