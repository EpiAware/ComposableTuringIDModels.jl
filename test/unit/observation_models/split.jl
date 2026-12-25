@testitem "SplitObservations draws each stream under its name" setup = [Common] begin
    Random.seed!(80)
    split = SplitObservations(
        (cases = PoissonError(), deaths = NegativeBinomialError())
    )
    @test split isa C.AbstractObservationModel
    @test C.implements_observation_interface(split)

    blank = (cases = missing, deaths = missing)
    model = as_turing_model(split, blank, fill(10.0, 10))
    names = variables(model)
    @test any(startswith("cases."), names)
    @test any(startswith("deaths."), names)

    # Every stream sees the one expected series, or its own when it has one.
    out = model()
    @test keys(out) == (:y_t, :expected)
    @test out.expected == (cases = fill(10.0, 10), deaths = fill(10.0, 10))
    own = (cases = fill(5.0, 6), deaths = fill(50.0, 6))
    @test simulate(split, blank, own).expected == own

    # Data passes through as given.
    @test simulate(split, out.y_t, fill(10.0, 10)).y_t == out.y_t

    # A misspelt or missing stream is named, in a composed model too.
    composed(y) = as_turing_model(IDModel(direct(), split), y, 10)
    for y in ((cases = missing, death = missing), (cases = missing,))
        @test_throws "are named cases and deaths" composed(y)
        @test_throws "are named cases and deaths" simulate(
            split, y, fill(10.0, 10)
        )
    end
end

@testitem "where a SplitObservations sits decides what its streams share" setup = [Common] begin
    delay = [0.5, 0.3, 0.2]
    blank = (cases = missing, deaths = missing)
    expected(obs, y = blank) = simulate(obs, y, fill(100.0, 12)).expected
    counts = PoissonError()

    # Above a delay the other stream sees the whole series.
    above = expected(
        SplitObservations((cases = LatentDelay(counts, delay), deaths = counts))
    )
    @test length.(values(above)) == (10, 12)

    # Below it both see the delayed one, and a stream can delay it again.
    scaled = LatentDelay(
        Ascertainment(counts, FixedIntercept(log(0.1))), [0.2, 0.3, 0.5]
    )
    below = expected(
        LatentDelay(SplitObservations((cases = counts, deaths = scaled)), delay)
    )
    @test below.cases ≈ fill(100.0, 10)
    @test below.deaths ≈ fill(10.0, 8)

    # A split can hold another.
    nested = SplitObservations(
        (
            a = LatentDelay(
                SplitObservations((leaf = counts, b = counts)), delay
            ),
        )
    )
    @test expected(nested, (a = missing,)).a ==
        (leaf = fill(100.0, 10), b = fill(100.0, 10))
end

@testitem "a SplitObservations template takes its streams from the data" setup = [Common] begin
    template = SplitObservations(PoissonError())
    M = repeat([10.0, 20.0, 30.0], 1, 5)
    rows(names) = NamedTuple{names}(Tuple(eachrow(M)))
    unseen = Matrix{Union{Missing, Float64}}(missing, 3, 5)
    for (y, names) in (
            ((a = missing, b = missing, c = missing), (:a, :b, :c)),
            # The rows of a matrix are streams.
            (unseen, (:group1, :group2, :group3)),
        )
        model = as_turing_model(template, y, M)
        @test model().expected == rows(names)
        @test all(
            name -> any(startswith("$name."), variables(model)), names
        )
    end
    @test_throws Exception simulate(template, unseen[1:2, :], M)
    # With no data and no map nothing says how many streams there are.
    @test_throws Exception simulate(template, missing, M)
end

@testitem "a StrataMap weights the strata into streams" setup = [Common] begin
    template = SplitObservations(PoissonError())
    M = [1.0 2.0 3.0; 10.0 20.0 30.0]
    for weights in (
            [1.0 0.0; 0.0 1.0], [1.0 0.0; 0.0 1.0; 1.0 1.0],
            [0.5 0.25; 0.0 2.0], [1.0 1.0],
        )
        k = size(weights, 1)
        names = Tuple(Symbol.("s", 1:k))
        y = NamedTuple{names}(ntuple(_ -> missing, k))
        given = simulate(template, y, StrataMap(M, weights)).expected
        # The map can also be part of the model.
        stored = simulate(
            SplitObservations(PoissonError(), weights), y, M
        ).expected
        @test stack(values(given); dims = 1) ≈ weights * M
        @test given == stored
    end
    @test_throws DimensionMismatch StrataMap(M, [1.0 0.0 0.0])

    # The rows of a stored map name the streams when there is no data.
    out = simulate(SplitObservations(PoissonError(), [1.0 1.0]), missing, M)
    @test keys(out.y_t) == (:group1,)
    @test length(out.y_t.group1) == 3
end

@testitem "SplitObservations has an inferred log density at any stream count" setup = [Common, LogDensities] begin
    # Enzyme forward can return a wrong gradient when this infers `Any`.
    function value(infections, obs, y, n...)
        model = as_turing_model(IDModel(infections, obs), y, n...)
        density, x = log_density(model)
        return @inferred Float64 LDP.logdensity(density, x)
    end
    counts = NegativeBinomialError()
    group(k) = Tuple(Symbol.("group", 1:k))
    named(stream, k) = SplitObservations(
        NamedTuple{group(k)}(ntuple(_ -> stream, k))
    )
    # Streams are written out up to 16 and drawn in blocks beyond that, and
    # Julia handles tuples of 32 or more in another way.
    flat = FixedIntercept(0.0)
    infections = direct(; Z = Stratify(flat, flat))
    for k in (3, 17, 40)
        y = repeat(1:k, 1, 4)
        template = value(infections, SplitObservations(counts), y)
        @test isfinite(template)
        k == 3 || continue
        rows = NamedTuple{group(k)}(Tuple(eachrow(y)))
        @test value(infections, named(counts, k), rows, (k, 4)) === template
    end

    # A delay around the split and another inside each stream.
    delay = [0.5, 0.3, 0.2]
    for k in (2, 17)
        y = NamedTuple{group(k)}(ntuple(i -> fill(i, 10), k))
        streams = named(LatentDelay(counts, delay), k)
        @test isfinite(value(direct(), LatentDelay(streams, delay), y, 10))
    end
end

@testitem "SplitObservations keeps every stream of a template in order" setup = [Common] begin
    for k in (1, 16, 17, 40)
        model = as_turing_model(
            SplitObservations(NegativeBinomialError()), repeat(1:k, 1, 4),
            fill(5.0, k, 4)
        )
        names = Symbol.("group", 1:k)
        @test variables(model) == string.(names, ".cluster_factor")
        out = model()
        @test collect(keys(out.y_t)) == names
        @test all(i -> out.y_t[i] == fill(i, 4), 1:k)
    end
end

@testitem "SplitObservations samples under NUTS with a renewal" tags = [:sample] setup = [Common] begin
    using Turing
    Random.seed!(88)
    n = 25
    after(mean, sd) = truncated(Normal(mean, sd), 0.0, Inf)
    deaths(delay) = LatentDelay(
        Ascertainment(NegativeBinomialError(), FixedIntercept(log(0.05))), delay
    )
    parallel = SplitObservations(
        (
            cases = LatentDelay(NegativeBinomialError(), after(3.0, 1.0)),
            deaths = deaths(after(7.0, 2.0)),
        )
    )
    cascade = LatentDelay(
        SplitObservations(
            (
                cases = NegativeBinomialError(),
                deaths = deaths(after(5.0, 1.5)),
            )
        ), after(3.0, 1.0)
    )
    for obs in (parallel, cascade)
        model = IDModel(renewal(), obs)
        y = simulate(model, missing, n).generated_y_t
        @test keys(y) == (:cases, :deaths)
        posterior = as_turing_model(model, y, n)
        @test isequal(posterior().generated_y_t, y)
        chain = sample(posterior, NUTS(), 5; progress = false)
        @test size(chain, 1) == 5
    end
end

@testitem "a triangle for each group is given as plain matrices" setup = [Common] begin
    using Turing: Prior, sample

    pmf = [0.5, 0.3, 0.2]
    n = 6
    counts = [10 * d + t for t in 1:n, d in 0:2]
    triangle = ReportTriangle(PoissonError(), pmf)
    infections = direct(; Z = Stratify(walk(), Hierarchy()))
    matrices = (young = counts, old = 2 .* counts)
    built = map(N -> C.define_y_t(triangle, N, zeros(n)), matrices)
    for groups in (
            SplitObservations(triangle),
            RecordExpectedObs(SplitObservations(triangle)),
            SplitObservations((young = triangle, old = triangle)),
        )
        model = IDModel(infections, groups)
        read = as_turing_model(model, matrices)
        drawn = rand(Xoshiro(1), read)
        for given in (
                as_turing_model(model, matrices, (2, n)),
                as_turing_model(model, built),
            )
            @test logjoint(read, drawn) == logjoint(given, drawn)
        end

        # A forecast draws every cell of the longer triangles.
        chain = sample(Xoshiro(1), read, Prior(), 2; progress = false)
        ahead = forecast(Xoshiro(1), model, matrices, chain, 2)
        @test size(first(ahead[@varname(old.y_t)])) == (n + 2, 3)
    end

    # A triangle beside a series, which is read by time as before.
    mixed = IDModel(
        infections, SplitObservations((young = triangle, old = PoissonError()))
    )
    data = (young = counts, old = counts[:, 1])
    chain = sample(
        Xoshiro(1), as_turing_model(mixed, data), Prior(), 2; progress = false
    )
    ahead = forecast(Xoshiro(1), mixed, data, chain, 2)
    @test size(first(ahead[@varname(young.y_t)])) == (n + 2, 3)
    @test length(first(ahead[@varname(old.y_t)])) == n + 2
end

@testitem "a triangle is lined up with the last expected value" setup = [Common] begin
    n, pmf = 6, [0.5, 0.3, 0.2]
    counts = [10 * d + t for t in 1:n, d in 0:2]
    triangle = ReportTriangle(PoissonError(), pmf)
    score(obs, y, Y) = loglikelihood(as_turing_model(obs, y, Y), (;))
    Y = collect(20.0:2:34.0)
    @test score(triangle, counts, Y) == score(triangle, counts, Y[3:end])
    @test_throws DimensionMismatch score(triangle, counts, Y[1:5])

    # The effect of a report day stays on its day.
    tenfold = broadcast_window(FixedIntercept(log(10.0)), 2:2)
    changing = ReportTriangle(
        PoissonError(), ReportEffects(pmf; report_day = tenfold)
    )
    @test score(changing, counts, Y) == score(changing, counts, Y[3:end])

    # Beside a stream with a delay it is given more expected values than days.
    beside = SplitObservations(
        (new = triangle, late = LatentDelay(PoissonError(), pmf))
    )
    flat = direct(; Z = FixedIntercept(log(30.0)), initialisation = Dirac(0.0))
    data = (new = counts, late = counts[:, 1])
    model(shape) = as_turing_model(IDModel(flat, beside), data, shape)
    @test loglikelihood(model(n), (; init_incidence = 0.0)) ≈
        score(triangle, counts, fill(30.0, n)) +
        sum(logpdf.(Poisson(30.0), data.late))
end
