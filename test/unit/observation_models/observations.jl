@testitem "observation error models simulate and condition" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(11)
    Y_t = fill(10.0, 15)
    for obs in (PoissonError(), NegativeBinomialError())
        # Simulate from the prior (missing observations). Every observation
        # model
        # returns the uniform `(; y_t, expected)` contract.
        res = as_turing_model(obs, missing, Y_t)()
        @test keys(res) == (:y_t, :expected)
        @test res.expected == Y_t
        sim = res.y_t
        @test length(sim) == length(Y_t)
        @test all(>=(0), sim)
        # Condition on simulated data: the model still builds and evaluates.
        cond = as_turing_model(obs, sim, Y_t)
        @test cond().y_t == sim
    end
end

@testitem "NormalError is a continuous observation-error model" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: AbstractObservationErrorModel,
        AbstractObservationModel, implements_observation_interface
    Random.seed!(111)

    ne = NormalError()
    # Role + interface conformance (the post-role-hierarchy contract).
    @test ne isa AbstractObservationErrorModel
    @test ne isa AbstractObservationModel
    @test implements_observation_interface(ne)

    # Default std prior is positive (a truncated Normal).
    @test minimum(ne.std) >= 0

    Y_t = fill(10.0, 20)
    # Simulate from the prior: continuous (real) observations. Simulating from a
    # `missing` series returns a `Union{Missing,Float64}` vector, so check the
    # sampled values are real rather than the container eltype.
    sim = as_turing_model(ne, missing, Y_t)().y_t
    @test length(sim) == length(Y_t)
    @test all(x -> x isa Real, sim)
    # Condition on the simulated data: the model still builds and evaluates,
    # returning the same observations.
    cond = as_turing_model(ne, sim, Y_t)
    @test cond().y_t == sim
    # The standard deviation is an inferred parameter.
    draw = rand(as_turing_model(ne, sim, Y_t))
    @test any(k -> occursin("σ", string(k)), keys(draw))

    # A custom std prior is honoured.
    ne2 = NormalError(; std = truncated(Normal(0, 2), 0, Inf))
    @test length(as_turing_model(ne2, missing, fill(5.0, 6))().y_t) == 6

    # Expected-mean alignment: conditioning on data with a matching expected
    # series evaluates to that data (the Gaussian likelihood is centred on Y_t).
    μ = 50.0
    obs = μ .+ 0.5 .* randn(200)
    m = as_turing_model(
        NormalError(; std = truncated(Normal(0, 1), 0, Inf)),
        obs, fill(μ, 200)
    )
    @test m().y_t == obs
end

@testitem "BinomialError reads trials from NamedTuple data" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: AbstractObservationErrorModel,
        AbstractObservationModel, implements_observation_interface
    Random.seed!(222)

    be = BinomialError()
    # The struct carries no data.
    @test isempty(fieldnames(BinomialError))
    # Role + interface conformance. The expected series is a probability, and
    # the
    # number of trials is supplied via the NamedTuple data `y_t`.
    @test be isa AbstractObservationErrorModel
    @test be isa AbstractObservationModel
    @test implements_observation_interface(
        be; y_t = (y = missing, N = 20),
        Y_t = fill(0.3, 10)
    )

    # Scalar N (in the data) is broadcast across the series; successes lie in
    # 0..N.
    p = fill(0.3, 12)
    sim = as_turing_model(be, (y = missing, N = 20), p)().y_t
    @test length(sim) == length(p)
    @test all(x -> 0 <= x <= 20, sim)
    # Conditioning on the data returns it.
    @test as_turing_model(be, (y = sim, N = 20), p)().y_t == sim

    # A per-time-point trials vector in the data is honoured.
    Nvec = collect(5:14)            # length 10
    simv = as_turing_model(be, (y = missing, N = Nvec), fill(0.8, 10))().y_t
    @test all(i -> 0 <= simv[i] <= Nvec[i], eachindex(simv))
    @test as_turing_model(be, (y = simv, N = Nvec), fill(0.8, 10))().y_t == simv

    # `y_t` must be a NamedTuple carrying `N`: a plain vector or a NamedTuple
    # without `N` is rejected.
    @test_throws Exception as_turing_model(be, fill(3, 10), fill(0.3, 10))()
    @test_throws Exception as_turing_model(be, (y = missing,), fill(0.3, 10))()

    # A trials vector too short to cover every scored step is rejected.
    @test_throws Exception as_turing_model(
        be, (y = missing, N = [5, 5, 5]),
        fill(0.2, 10)
    )()

    # The success probability is clamped away from 0/1 (no degenerate
    # likelihood).
    edge = as_turing_model(be, (y = missing, N = 8), [0.0, 1.0, 0.5, 0.5])().y_t
    @test all(x -> 0 <= x <= 8, edge)
end

@testitem "BinomialError scores any probability from 0 to 1 exactly" begin
    using ComposableTuringIDModels, Distributions
    using DynamicPPL: loglikelihood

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
end

@testitem "error models score the expected value they are given" begin
    using ComposableTuringIDModels, Distributions, ForwardDiff
    using ComposableTuringIDModels: ObservationError
    using DynamicPPL: loglikelihood

    score(obs, y, Y) = loglikelihood(as_turing_model(obs, [y], [Y]), (;))
    fixed(x) = FixedIntercept(x)
    # A series on a small scale, such as a concentration.
    @test score(NormalError(; std = fixed(1.0e-9)), 1.0e-8, 1.0e-8) ≈
        logpdf(Normal(1.0e-8, 1.0e-9), 1.0e-8)
    s = sqrt(log1p(0.1^2))
    @test score(LogNormalError(; cv = fixed(0.1)), 1.0e-8, 1.0e-8) ≈
        logpdf(LogNormal(log(1.0e-8) - s^2 / 2, s), 1.0e-8)

    # An expected count of zero gives a zero count with certainty.
    counts = (
        PoissonError(), NegativeBinomialError(; cluster_factor = fixed(0.1)),
    )
    for obs in counts
        @test score(obs, 0, 0.0) == 0
        @test score(obs, 1, 0.0) == -Inf
        @test ForwardDiff.derivative(Y -> score(obs, 0, Y), 0.0) ≈ -1
    end
    # Integer expected values work too.
    @test score(PoissonError(), 3, 4) ≈ logpdf(Poisson(4), 3)
end

@testitem "BinomialError right-aligns its trials with the data" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: MissingObservations
    using DynamicPPL: VarInfo, logjoint
    Random.seed!(306)

    be = BinomialError()
    # An expected series longer than the data: what a `SplitObservations` branch
    # with a
    # shorter lead-in than its neighbours produces. The trials are data, so
    # they are right-aligned exactly like the successes and may be given at
    # the length of either series.
    p = collect(range(0.2, 0.6; length = 10))
    y = [2, 3, 4, 5]
    N_expected = collect(11:20)             # padded to the expected series
    N_data = N_expected[(end - 3):end]      # only the days the caller observed

    ref = sum(logpdf.(Binomial.(N_data, p[(end - 3):end]), y))
    padded = as_turing_model(be, (y = y, N = N_expected), p)
    unpadded = as_turing_model(be, (y = y, N = N_data), p)
    @test logjoint(padded, VarInfo(padded)) ≈ ref
    @test logjoint(unpadded, VarInfo(unpadded)) ≈ ref

    # A scalar is broadcast across the scored steps either way.
    scalar = as_turing_model(be, (y = y, N = 20), p)
    @test logjoint(scalar, VarInfo(scalar)) ≈
        sum(logpdf.(Binomial.(20, p[(end - 3):end]), y))

    # The other direction — the data runs longer than the expected series (the
    # chain's lead-in) — takes the same alignment.
    y_long = collect(2:13)
    N_long = collect(21:32)
    ref_long = sum(logpdf.(Binomial.(N_long[3:12], p), y_long[3:12]))
    lead_in = as_turing_model(be, (y = y_long, N = N_long), p)
    trimmed = as_turing_model(be, (y = y_long, N = N_long[3:12]), p)
    @test logjoint(lead_in, VarInfo(lead_in)) ≈ ref_long
    @test logjoint(trimmed, VarInfo(trimmed)) ≈ ref_long

    # A partially observed series takes the same alignment. The gap is
    # marginalised rather than drawn, so it comes back `missing`; the entries
    # either side of it are still scored against the trials of their own day.
    carrier = MissingObservations([2, 0, 4, 5], Bool[1, 0, 1, 1])
    mdl = as_turing_model(be, (y = carrier, N = N_data), p)
    out = mdl()
    @test length(out.y_t) == 4
    @test out.y_t[[1, 3, 4]] == [2, 4, 5]
    @test ismissing(out.y_t[2])
    # The alignment is what this pins: each observed entry against its own
    # day's trials and probability. Being off by one would still return three
    # observed entries, so check the log-joint rather than the shape.
    ref_gap = sum([1, 3, 4]) do i
        logpdf(Binomial(N_data[i], p[i + length(p) - 4]), carrier.value[i])
    end
    @test logjoint(mdl, VarInfo(mdl)) ≈ ref_gap

    # Trials that do not cover every scored step are rejected.
    @test_throws Exception as_turing_model(be, (y = y, N = [5, 5, 5]), p)()
end

@testitem "NamedTuple data marginalises blanks, not the caller's array" begin
    using ComposableTuringIDModels, Distributions, Random
    using LogExpFunctions: logistic
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    Random.seed!(64)

    # A blank reached through a NamedTuple field takes the same contract as one
    # an `IDModel` narrows at construction: it leaves the likelihood rather than
    # becoming a latent, comes back marked `missing`, and is never written into
    # the array the caller handed over.
    has_y_t(m) = any(vn -> occursin("y_t", string(vn)), keys(VarInfo(m)))

    trials = fill(1000, 3)
    y = Vector{Union{Missing, Int}}([10, 25, missing])
    y_before = copy(y)
    mdl = as_turing_model(BinomialError(), (y = y, N = trials), fill(0.02, 3))
    out = mdl()

    @test isequal(y, y_before)
    @test !has_y_t(mdl)
    @test isequal(out.y_t, y_before)

    # The same holds for the shared error-model loop (Poisson, NegBin, Normal),
    # which also accepts its counts in a NamedTuple `y` field.
    yp = Vector{Union{Missing, Int}}([5, missing, 7])
    yp_before = copy(yp)
    mp = as_turing_model(PoissonError(), (y = yp,), fill(6.0, 3))
    @test isequal(mp().y_t, yp_before)
    @test isequal(yp, yp_before)
    @test !has_y_t(mp)

    # A fully blank series in a NamedTuple field is the predictive route, the
    # same as `y = missing`, and the caller's array is still not written into.
    ym = Vector{Union{Missing, Int}}(missing, 3)
    mm = as_turing_model(BinomialError(), (y = ym, N = trials), fill(0.02, 3))
    @test all(x -> 0 <= x <= 1000, mm().y_t)
    @test all(ismissing, ym)
    @test has_y_t(mm)
    sim = as_turing_model(
        BinomialError(), (y = missing, N = trials), fill(0.02, 3)
    )
    @test all(x -> 0 <= x <= 1000, sim().y_t)

    # Wrapping the error model in a modifier changes none of this.
    yw = Vector{Union{Missing, Int}}([10, 25, missing])
    yw_before = copy(yw)
    wrapped = TransformObservationModel(BinomialError(), x -> x ./ 100)
    mw = as_turing_model(wrapped, (y = yw, N = trials), fill(2.0, 3))
    @test isequal(mw().y_t, yw_before)
    @test isequal(yw, yw_before)
    @test !has_y_t(mw)

    # Reached through a composed `IDModel` the data takes the other route into
    # the same helper: `concrete_observations` narrows the NamedTuple
    # field-wise when the model is built, so the series arrives already a
    # carrier. The guarantee has to hold on that path too.
    yc = Vector{Union{Missing, Int}}([10, 25, missing])
    yc_before = copy(yc)
    composed = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), transformation = logistic,
            initialisation = Normal()
        ),
        BinomialError()
    )
    mc = as_turing_model(composed, (y = yc, N = trials), 3)
    @test isequal(mc().generated_y_t, yc_before)
    @test isequal(yc, yc_before)
    @test !has_y_t(mc)
end

@testitem "a gap in a plain vector is marginalised on every route" begin
    using ComposableTuringIDModels, Distributions
    using DynamicPPL: VarInfo, logjoint
    # The bare error model takes the same contract as a `NamedTuple` field and
    # an `IDModel`: a blank leaves the likelihood rather than becoming a latent,
    # and the caller's array is not written into.
    y = Vector{Union{Missing, Int}}([5, missing, 7])
    y_before = copy(y)
    Y_t = fill(6.0, 3)
    bare = as_turing_model(PoissonError(), y, Y_t)
    named = as_turing_model(PoissonError(), (y = y,), Y_t)
    @test isempty(keys(VarInfo(bare)))
    @test isempty(keys(VarInfo(named)))
    ref = logpdf(Poisson(6.0), 5) + logpdf(Poisson(6.0), 7)
    @test logjoint(bare, VarInfo(bare)) ≈ ref
    @test logjoint(named, VarInfo(named)) ≈ ref
    @test isequal(bare().y_t, y_before)
    @test isequal(y, y_before)

    # A series with nothing observed in it is the predictive route on the bare
    # path as well, at its own length.
    blank = as_turing_model(
        PoissonError(), Vector{Union{Missing, Int}}(missing, 3), Y_t
    )
    @test length(keys(VarInfo(blank))) == 3
    @test all(x -> x isa Integer, blank().y_t)
end

@testitem "define_y_t unpacks counts for vector or NamedTuple data" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: define_y_t
    Y_t = fill(10.0, 5)
    # Plain vector passes through.
    @test define_y_t(PoissonError(), [1, 2, 3, 4, 5], Y_t) == [1, 2, 3, 4, 5]
    # NamedTuple: the `y` field is unpacked.
    @test define_y_t(
        PoissonError(), (y = [1, 2, 3, 4, 5],), Y_t
    ) == [1, 2, 3, 4, 5]
    # `missing` (plain or in the `y` field) becomes a length-Y_t missing vector.
    @test all(ismissing, define_y_t(PoissonError(), missing, Y_t))
    @test length(define_y_t(PoissonError(), missing, Y_t)) == 5
    @test all(ismissing, define_y_t(PoissonError(), (y = missing,), Y_t))
    # BinomialError shares the default unpacking for its `y` field.
    @test define_y_t(
        BinomialError(), (y = [3, 4], N = 10), fill(0.5, 2)
    ) == [3, 4]

    # A `MissingObservations` carrier (what `concrete_observations` returns for
    # a partially-missing vector) is rebuilt into the ragged vector, at the top
    # level and unpacked from a `y` field alike.
    using ComposableTuringIDModels: MissingObservations
    carrier = MissingObservations([1, 0, 3, 4, 5], Bool[1, 0, 1, 1, 1])
    rebuilt = define_y_t(PoissonError(), carrier, Y_t)
    @test isequal(rebuilt, [1, missing, 3, 4, 5])
    @test isequal(
        define_y_t(PoissonError(), (y = carrier,), Y_t),
        [1, missing, 3, 4, 5]
    )
end

@testitem "LatentDelay shortens expectations and wraps an error model" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(12)
    obs = LatentDelay(PoissonError(), truncated(Normal(5.0, 2.0), 0.0, Inf))
    Y_t = fill(10.0, 30)
    # LatentDelay drops the partially observed head of the convolution, so a
    # predictive draw is the convolved series rather than the series it was
    # handed, and every entry of it is drawn.
    sim = as_turing_model(obs, missing, Y_t)().y_t
    @test length(sim) == length(Y_t) - observation_lead_in(obs)
    @test !isempty(sim)
    @test all(>=(0), sim)
end

@testitem "safe count distributions tolerate very large means" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(13)
    # exp(48) overflows Int; the safe samplers must not throw.
    bigλ = exp(48.0)
    @test rand(SafePoisson(bigλ)) >= 0
    σ² = bigλ + 0.05 * bigλ^2
    p = bigλ / σ²
    r = bigλ * p / (1 - p)
    @test rand(SafeNegativeBinomial(r, p)) >= 0
end

@testitem "an expected series longer than the data is right-aligned" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: MissingObservations
    using DynamicPPL: VarInfo, logjoint

    # The model runs longer than the data. The extra leading expected values
    # are unobserved run-in and every observation is still scored against the
    # day it belongs to.
    Y_t = collect(10.0:1.0:19.0)
    y = [12, 13, 14, 15]

    mdl = as_turing_model(PoissonError(), y, Y_t)
    ref = sum(logpdf.(SafePoisson.(Y_t[(end - 3):end]), y))
    @test logjoint(mdl, VarInfo(mdl)) ≈ ref

    # A `MissingObservations` carrier takes the same alignment: the observed
    # entries come back as given and the gap is drawn.
    carrier = MissingObservations([12, 0, 14, 15], Bool[1, 0, 1, 1])
    out = as_turing_model(PoissonError(), carrier, Y_t)()
    @test length(out.y_t) == 4
    @test out.y_t[[1, 3, 4]] == [12, 14, 15]
end

@testitem "SafeNegativeBinomial rejects an invalid shape or success probability" begin
    using ComposableTuringIDModels, Distributions, Random

    # Construction itself does not validate: `r`/`p` may transiently be
    # out-of-domain Dual numbers on the AD path (e.g. built from a sampled
    # cluster factor while evaluating `logpdf`), and validating eagerly there
    # would throw on every such draw. `Base.rand` is the point where an
    # invalid value must be caught, before it reaches the opaque `sqrt`/`Gamma`
    # error deep inside sampling.
    @test SafeNegativeBinomial(-1.0, 0.5) isa SafeNegativeBinomial

    rng = Random.default_rng()

    # A negative or zero `r` is rejected at `rand`, with a clear `DomainError`
    # naming `r`.
    err = try
        rand(rng, SafeNegativeBinomial(-1.0, 0.5))
        nothing
    catch e
        e
    end
    @test err isa DomainError
    @test err.val == -1.0
    @test occursin("r (the shape", err.msg)
    @test occursin("SafeNegativeBinomial", err.msg)

    err0 = try
        rand(rng, SafeNegativeBinomial(0.0, 0.5))
        nothing
    catch e
        e
    end
    @test err0 isa DomainError
    @test err0.val == 0.0

    # `p` must lie in `(0, 1]`.
    errp = try
        rand(rng, SafeNegativeBinomial(1.0, 0.0))
        nothing
    catch e
        e
    end
    @test errp isa DomainError
    @test errp.val == 0.0
    @test occursin("p (the success", errp.msg)

    errp2 = try
        rand(rng, SafeNegativeBinomial(1.0, 1.5))
        nothing
    catch e
        e
    end
    @test errp2 isa DomainError
    @test errp2.val == 1.5

    # `p == 1` is the valid degenerate boundary and must still sample.
    @test rand(rng, SafeNegativeBinomial(1.0, 1.0)) == 0
end

@testitem "NegativeBinomialError is accurate down to a Poisson" begin
    using ComposableTuringIDModels, Distributions, ForwardDiff
    using DynamicPPL: loglikelihood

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
            slope = cf * ((y - 10.0)^2 - y)
            @test ForwardDiff.derivative(c -> score(c, y, 10.0), cf) ≈
                slope rtol = 1.0e-3
        end
    end
    @test score(0.0, 0, 0.0) == 0
    @test score(0.1, 0, 0.0) == 0
    @test score(0.1, 1, 0.0) == -Inf
    # An ordinary cluster factor scores as `Distributions` does.
    @test score(0.3, 8, 10.0) ≈
        logpdf(NegativeBinomial(1 / 0.09, 1 / (1 + 0.09 * 10)), 8)
end

@testitem "NegativeBinomialMeanClust draws and reports its mean and spread" begin
    using ComposableTuringIDModels, Distributions, Random
    using Statistics: mean, var

    # The same distribution by its number of successes and probability.
    counts = NegativeBinomialMeanClust(10.0, 0.1)
    native = NegativeBinomial(10.0, 0.5)
    @test params(counts) == (10.0, 0.1)
    @test Distributions.partype(counts) == Float64
    for f in (mean, var, std, mode, skewness, kurtosis)
        @test f(counts) ≈ f(native)
    end
    for f in (logpdf, pdf, cdf, ccdf, logcdf, logccdf)
        @test f(counts, 8) ≈ f(native, 8)
    end
    @test quantile(counts, 0.9) == quantile(native, 0.9)

    Random.seed!(7)
    for cf in (0.0, 1.0e-9, 1.0e-6, 0.3)
        draws = [rand(NegativeBinomialMeanClust(10.0, cf^2)) for _ in 1:20_000]
        @test mean(draws) ≈ 10 rtol = 0.02
        @test var(draws) ≈ 10 + cf^2 * 100 rtol = 0.06
    end
    @test rand(NegativeBinomialMeanClust(1.0e30, 0.01)) isa BigInt
    for (μ, α) in ((-1.0, 0.1), (NaN, 0.1), (Inf, 0.1), (10.0, NaN))
        @test_throws DomainError rand(NegativeBinomialMeanClust(μ, α))
        @test logpdf(NegativeBinomialMeanClust(μ, α), 8) == -Inf
    end
end

@testitem "NegativeBinomialMeanClust propagates an invalid cluster factor" begin
    using ComposableTuringIDModels, Distributions, Random

    # A negative `α` raises a named `DomainError` when sampled.
    err = try
        rand(Random.default_rng(), NegativeBinomialMeanClust(10.0, -0.1))
        nothing
    catch e
        e
    end
    @test err isa DomainError
end

@testitem "SafePoisson rejects a negative mean" begin
    using ComposableTuringIDModels, Distributions, Random

    # Construction does not validate, for the same AD-safety reason as
    # `SafeNegativeBinomial` above.
    @test SafePoisson(-1.0) isa SafePoisson

    rng = Random.default_rng()
    err = try
        rand(rng, SafePoisson(-1.0))
        nothing
    catch e
        e
    end
    @test err isa DomainError
    @test err.val == -1.0
    @test occursin("SafePoisson", err.msg)

    # `λ == 0` is the valid degenerate boundary and must still sample.
    @test rand(rng, SafePoisson(0.0)) == 0
end

@testitem "a gap in fitted data is marginalised out, not sampled" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: MissingObservations
    using DynamicPPL: DynamicPPL, VarInfo, logjoint
    Random.seed!(45)
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(log(50), 0.2)
        ),
        NegativeBinomialError()
    )
    n = 20
    y_full = fill(50, n)
    y_gap = Vector{Union{Missing, Int}}(y_full)
    y_gap[[3, 8, 14]] .= missing

    vi_full = VarInfo(as_turing_model(model, y_full, n))
    vi_gap = VarInfo(as_turing_model(model, y_gap, n))
    # Punching holes in the data adds no parameters: an absent entry leaves the
    # likelihood rather than becoming a latent to sample.
    @test collect(keys(vi_gap)) == collect(keys(vi_full))
    @test length(vi_gap[:]) == length(vi_full[:])
    @test !any(vn -> occursin("y_t", string(vn)), keys(vi_gap))

    # The returned series marks the gaps rather than filling them, and passes
    # the observed entries through as given.
    out = as_turing_model(model, y_gap, n)()
    @test all(ismissing, out.generated_y_t[[3, 8, 14]])
    @test out.generated_y_t[[1, 2, 20]] == y_full[[1, 2, 20]]

    # Nothing at a gap reaches the likelihood: two carriers differing only in
    # the placeholder they hold at the absent entries score identically, while
    # the fully observed series scores differently (the observed entries do
    # still contribute).
    present = trues(n)
    present[[3, 8, 14]] .= false
    carrier = MissingObservations(copy(y_full), present)
    shifted = MissingObservations(
        map((v, p) -> p ? v : v + 1000, y_full, present), present
    )
    m_full = as_turing_model(model, y_full, n)
    vi = VarInfo(m_full)
    @test logjoint(as_turing_model(model, carrier, n), vi) ==
        logjoint(as_turing_model(model, shifted, n), vi)
    @test logjoint(m_full, vi) != logjoint(
        as_turing_model(model, carrier, n), vi
    )
end

@testitem "NUTS samples a discrete stream with gaps" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: RandomWalk
    Random.seed!(46)
    # A count observation has no bijector to link, so a sampled gap would make
    # this model unsamplable by NUTS. Marginalising the gaps out leaves only
    # the continuous latents.
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(log(50), 0.2)
        ),
        NegativeBinomialError()
    )
    n = 20
    y = Vector{Union{Missing, Int}}(fill(50, n))
    y[[4, 9, 15]] .= missing
    chain = sample(
        as_turing_model(model, y, n), NUTS(), 20; progress = false
    )
    @test size(chain, 1) == 20
    @test !any(k -> occursin("y_t", string(k)), keys(chain))
end

@testitem "a gap is filled predictively after fitting, not during" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    Random.seed!(47)
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(log(50), 0.2)
        ),
        PoissonError()
    )
    n = 12
    y = Vector{Union{Missing, Int}}(fill(50, n))
    y[[3, 7]] .= missing

    # Fitting carries no `y_t` at all, gap or otherwise.
    fit = as_turing_model(model, y, n)
    @test !any(vn -> occursin("y_t", string(vn)), keys(VarInfo(fit)))
    chain = sample(fit, Prior(), 20; progress = false)

    # Replaying the posterior through a wholly unobserved series generates
    # every point, the gaps among them, from the error model at the expected
    # values that replay produces.
    pred = predict(as_turing_model(model, fill(missing, n), n), chain)
    drawn = reduce(hcat, (vec(pred[@varname(y_t[i])]) for i in 1:n))
    @test size(drawn) == (20, n)
    @test all(x -> x isa Integer && x >= 0, drawn)

    # The same replay recovers the expected series the draws are taken at.
    gens = vec(returned(as_turing_model(model, y, n), chain))
    @test length(gens[1].expected_y_t) == n
    @test all(>=(0), gens[1].expected_y_t)
end

@testitem "a longer expected series marginalises a carrier's gaps" begin
    using ComposableTuringIDModels, Distributions, Random, DynamicPPL
    using ComposableTuringIDModels: concrete_observations

    # The case neither branch could reach on its own. #302 makes an expected
    # series longer than the data legitimate, which puts `diff_t` below zero;
    # #319 marginalises a carrier's gaps. Together they index the presence mask
    # at `i + diff_t`, which walks off the front unless the scored window is
    # bounded (issue #325).
    n_obs, lead_in = 40, 12
    rng = MersenneTwister(325)
    measured = sort(randperm(rng, n_obs)[1:15])
    y = Vector{Union{Missing, Int}}(missing, n_obs)
    y[measured] .= rand(rng, 5:50, 15)

    carrier = concrete_observations(y)
    @test carrier isa ComposableTuringIDModels.MissingObservations
    Y_t = fill(20.0, n_obs + lead_in)
    @test length(carrier.value) - length(Y_t) == -lead_in

    mdl = as_turing_model(PoissonError(), carrier, Y_t)
    vi = VarInfo(mdl)

    # It evaluates at all, which is the regression, and to something finite.
    lp = logjoint(mdl, vi)
    @test isfinite(lp)

    # A gap is marginalised rather than imputed, so no `y_t` reaches the chain.
    @test !any(k -> occursin("y_t", string(k)), collect(keys(vi)))

    # The likelihood is exactly the observed entries against their own expected
    # values, right-aligned. An alignment off by the lead-in would fail here.
    diff_t = length(carrier.value) - length(Y_t)
    expected_lp = sum(measured) do idx
        logpdf(Poisson(Y_t[idx - diff_t]), carrier.value[idx])
    end
    @test logjoint(mdl, vi) ≈ expected_lp

    # Moving the earliest observation moves the log-joint, so nothing at the
    # head is being silently dropped.
    moved = copy(carrier.value)
    moved[first(measured)] += 7
    shifted = ComposableTuringIDModels.MissingObservations(
        moved, carrier.present
    )
    m2 = as_turing_model(PoissonError(), shifted, Y_t)
    @test !isapprox(logjoint(m2, VarInfo(m2)), lp)
end
