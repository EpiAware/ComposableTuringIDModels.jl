# The error models of counts and of continuous data, and how they read a series:
# its length, its gaps and the trials beside it.

@testitem "an error model simulates a series and takes it back as data" setup = [Common] begin
    Random.seed!(11)
    N = collect(6:20)
    data(::C.AbstractObservationErrorModel, y) = y
    data(::BinomialError, y) = (; y, N)
    whole(x) = x isa Integer
    for (obs, Y_t, valid) in (
            (PoissonError(), 10.0, x -> whole(x) && x >= 0),
            (NegativeBinomialError(), 10.0, x -> whole(x) && x >= 0),
            (NormalError(), 10.0, x -> x isa Real),
            (BinomialError(), 0.3, x -> whole(x) && x >= 0),
        )
        Y = fill(Y_t, 15)
        @test C.implements_observation_interface(
            obs; y_t = data(obs, missing), Y_t = Y
        )
        out = simulate(obs, data(obs, missing), Y)
        @test keys(out) == (:y_t, :expected)
        @test out.expected == Y
        @test length(out.y_t) == 15
        @test all(valid, out.y_t)
        obs isa BinomialError && @test all(out.y_t .<= N)
        @test simulate(obs, data(obs, out.y_t), Y).y_t == out.y_t
    end
end

@testitem "error models score the expected value they are given" setup = [Common] begin
    using ForwardDiff: derivative

    score(obs, y, Y) = loglikelihood(as_turing_model(obs, [y], [Y]), (;))
    fixed(x) = FixedIntercept(x)
    # A series on a small scale, such as a concentration.
    @test score(NormalError(; std = fixed(1.0e-9)), 1.0e-8, 1.0e-8) ≈
        logpdf(Normal(1.0e-8, 1.0e-9), 1.0e-8)
    s = sqrt(log1p(0.1^2))
    @test score(LogNormalError(; cv = fixed(0.1)), 1.0e-8, 1.0e-8) ≈
        logpdf(LogNormal(log(1.0e-8) - s^2 / 2, s), 1.0e-8)
    # Integer expected values work too.
    @test score(PoissonError(), 3, 4) ≈ logpdf(Poisson(4), 3)

    level(x) = DirectInfections(;
        Z = fixed(x), transformation = identity, initialisation = fixed(0.0)
    )
    counts = (
        PoissonError(), NegativeBinomialError(; cluster_factor = fixed(0.1)),
    )
    for obs in counts
        # An expected count of zero gives a zero count with certainty.
        @test score(obs, 0, 0.0) == 0
        @test score(obs, 1, 0.0) == -Inf
        @test derivative(Y -> score(obs, 0, Y), 0.0) ≈ -1
        # A path below zero infections is rejected and not favoured.
        path(x) = as_turing_model(IDModel(level(x), obs), zeros(Int, 5), 5)
        @test loglikelihood(path(-2.0), (;)) == -Inf
        @test isfinite(loglikelihood(path(2.0), (;)))
    end
end

@testitem "NegativeBinomialError is accurate down to a Poisson" setup = [Common] begin
    using ForwardDiff: derivative

    function score(cf, y, Y)
        obs = NegativeBinomialError(; cluster_factor = FixedIntercept(cf))
        return loglikelihood(as_turing_model(obs, [y], [Y]), (;))
    end
    for y in (0, 8, 40)
        poisson = logpdf(Poisson(10.0), y)
        @test score(0.0, y, 10.0) ≈ poisson
        for cf in (1.0e-10, 1.0e-6)
            @test score(cf, y, 10.0) ≈ poisson rtol = 1.0e-8
            # The slope at small `cf` is `cf * ((y - μ)^2 - y)`.
            @test derivative(c -> score(c, y, 10.0), cf) ≈
                cf * ((y - 10.0)^2 - y) rtol = 1.0e-3
        end
    end
    @test score(0.0, 0, 0.0) == 0
    # An ordinary cluster factor scores as `Distributions` does.
    @test score(0.3, 8, 10.0) ≈
        logpdf(NegativeBinomial(1 / 0.09, 1 / (1 + 0.09 * 10)), 8)
end

@testitem "BinomialError scores any probability from 0 to 1 exactly" setup = [Common] begin
    score(p, y, N) = loglikelihood(
        as_turing_model(BinomialError(), (y = [y], N = [N]), [p]), (;)
    )
    # Probabilities far below one in a million are ordinary for a rare event in
    # a large population.
    @test score(5.0e-9, 5, 10^9) ≈ logpdf(Binomial(10^9, 5.0e-9), 5)
    @test score(0.3, 5, 20) ≈ logpdf(Binomial(20, 0.3), 5)
    @test score(0.0, 0, 20) == 0
    @test score(1.0, 20, 20) == 0
    @test score(0.0, 1, 20) == -Inf
    # Rounding can leave a probability just outside the range.
    @test score(1 + 2 * eps(), 20, 20) == 0
    @test score(-eps(), 0, 20) == 0
    for p in (3.0, -0.1, NaN)
        @test_throws "between 0 and 1" score(p, 5, 20)
    end
    # A certain event can be drawn too.
    edges = simulate(BinomialError(), (y = missing, N = 8), [0.0, 1.0]).y_t
    @test edges == [0, 8]
end

@testitem "BinomialError needs its trials beside the data" setup = [Common] begin
    p = fill(0.3, 10)
    for data in (fill(3, 10), (y = missing,))
        @test_throws "carrying the number of trials" simulate(
            BinomialError(), data, p
        )
    end
    # Too few trials to reach the first scored day.
    for y in (missing, [2, 3, 4, 5])
        @test_throws "must cover every scored time point" simulate(
            BinomialError(), (; y, N = [5, 5, 5]), p
        )
    end
end

@testitem "a series is lined up with the last expected value" setup = [Common] begin
    using ComposableTuringIDModels: concrete_observations

    # The score of the observed days alone, each at its own expected value.
    function by_hand(dist, y, n)
        shift = length(y) - n
        days = filter(i -> !ismissing(y[i]), max(1, 1 + shift):length(y))
        return sum(i -> logpdf(dist(i, i - shift), y[i]), days)
    end
    score(obs, y, Y) = loglikelihood(as_turing_model(obs, y, Y), (;))
    gaps(y, at) = [i in at ? missing : v for (i, v) in enumerate(y)]

    Y = collect(range(10.0, 19.0; length = 10))
    p = collect(range(0.2, 0.6; length = 10))
    short, long = [12, 13, 14, 15], collect(8:19)
    for y in (
            # Fewer and more days than expected values, whole and with gaps. A
            # first day with no expected value is not scored.
            short, long, gaps(short, 2), gaps(long, (1, 5)),
        )
        poisson = by_hand((i, t) -> Poisson(Y[t]), y, 10)
        for given in (y, concrete_observations(y), (; y))
            @test score(PoissonError(), given, Y) ≈ poisson
        end
        # The trials have the length of the data, or of the expected values.
        n = length(y)
        N = collect(21:(20 + max(n, 10)))
        binomial = by_hand(
            (i, t) -> Binomial(N[end - n + i], p[t]), y, 10
        )
        for trials in (N, N[(end - min(n, 10) + 1):end])
            @test score(BinomialError(), (; y, N = trials), p) ≈ binomial
        end
        @test score(BinomialError(), (; y, N = 20), p) ≈
            by_hand((i, t) -> Binomial(20, p[t]), y, 10)
        # The data comes back as it was given.
        @test isequal(simulate(PoissonError(), y, Y).y_t, y)
        @test isequal(simulate(BinomialError(), (; y, N = 20), p).y_t, y)
    end
end

@testitem "a gap leaves the likelihood on every route" setup = [Common] begin
    using LogExpFunctions: logistic

    counts = Union{Missing, Int}[10, 25, missing]
    N = fill(1000, 3)
    composed(error; kwargs...) = IDModel(direct(; kwargs...), error)
    series(out) = haskey(out, :y_t) ? out.y_t : out.generated_y_t
    routes = (
        y -> as_turing_model(PoissonError(), y, fill(20.0, 3)),
        y -> as_turing_model(PoissonError(), (; y), fill(20.0, 3)),
        y -> as_turing_model(BinomialError(), (; y, N), fill(0.02, 3)),
        y -> as_turing_model(
            TransformObservationModel(BinomialError(), x -> x ./ 100),
            (; y, N), fill(2.0, 3)
        ),
        y -> as_turing_model(composed(NegativeBinomialError()), y, 3),
        y -> as_turing_model(
            composed(BinomialError(); transformation = logistic), (; y, N), 3
        ),
    )
    for route in routes
        drawn(y) = filter(contains("y_t"), variables(route(y)))
        given = copy(counts)
        # A gap is not a parameter, and is returned as a gap.
        @test isempty(drawn(given))
        @test isequal(series(route(given)()), counts)
        # A series with nothing in it is simulated.
        blank = Vector{Union{Missing, Int}}(missing, 3)
        @test !isempty(drawn(blank))
        @test all(x -> x isa Integer && x >= 0, series(route(blank)()))
        # Neither writes to the data of the caller.
        @test isequal(given, counts)
        @test all(ismissing, blank)
    end
end

@testitem "nothing at a gap reaches the likelihood of a composed model" setup = [Common] begin
    n, gaps = 20, [3, 8, 14]
    model = IDModel(
        direct(; initialisation = Normal(log(50), 0.2)), NegativeBinomialError()
    )
    full = fill(50, n)
    present = [!(i in gaps) for i in 1:n]
    carrier(at_gaps) = MissingObservations(
        ifelse.(present, full, at_gaps), present
    )
    whole = as_turing_model(model, full, n)
    vi = VarInfo(whole)
    score(y) = logjoint(as_turing_model(model, y, n), vi)
    @test score(carrier(50)) == score(carrier(1050)) != score(full)
    # The gaps add no parameters.
    ragged = [p ? 50 : missing for p in present]
    @test variables(as_turing_model(model, ragged, n)) == variables(whole)
end

@testitem "a series with gaps is fitted, and filled afterwards" tags = [:sample] setup = [Common] begin
    using Turing

    Random.seed!(46)
    n = 20
    model = IDModel(
        direct(; initialisation = Normal(log(50), 0.2)), NegativeBinomialError()
    )
    y = Union{Missing, Int}[i in (4, 9, 15) ? missing : 50 for i in 1:n]
    # NUTS cannot draw a count, so it runs only because the gaps are left out.
    chain = sample(as_turing_model(model, y, n), NUTS(), 20; progress = false)
    @test size(chain, 1) == 20
    @test !any(contains("y_t"), string.(keys(chain)))

    # Replaying the draws with no data draws every day, the gaps among them.
    filled = predict(as_turing_model(model, fill(missing, n), n), chain)
    drawn = stack(vec(filled[@varname(y_t[i])]) for i in 1:n)
    @test size(drawn) == (20, n)
    @test all(x -> x isa Integer && x >= 0, drawn)
end

@testitem "define_y_t reads counts from any form of data" setup = [Common] begin
    using ComposableTuringIDModels: define_y_t

    Y_t = fill(10.0, 5)
    ragged = [1, missing, 3, 4, 5]
    carrier = MissingObservations([1, 0, 3, 4, 5], Bool[1, 0, 1, 1, 1])
    for (given, series) in (
            (1:5, 1:5), (missing, fill(missing, 5)), (carrier, ragged),
        )
        @test isequal(define_y_t(PoissonError(), given, Y_t), series)
        for obs in (PoissonError(), BinomialError())
            @test isequal(define_y_t(obs, (y = given, N = 10), Y_t), series)
        end
    end
end
