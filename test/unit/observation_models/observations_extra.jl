@testitem "Ascertainment scales expected observations by a latent model" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(51)
    Y = fill(100.0, 14)
    asc = Ascertainment(
        model = NegativeBinomialError(), latent_model = FixedIntercept(0.1)
    )
    sim = as_turing_model(asc, missing, Y)().y_t
    @test length(sim) == length(Y)
    @test all(>=(0), sim)

    adw = ascertainment_dayofweek(PoissonError())
    @test length(as_turing_model(adw, missing, Y)().y_t) == length(Y)
end

@testitem "Ascertainment accepts a prior model (constant vs time-varying)" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: AbstractPriorModel
    Random.seed!(53)
    # A bare Distribution is wrapped in an `Intercept`, giving a single constant
    # factor (one shared draw) — not `n` iid values. `as_prior`/`BroadcastPrior`
    # are gone; the constant semantics are preserved by the `Intercept`
    # wrapping.
    asc_const = Ascertainment(PoissonError(), Normal(0.0, 0.1))
    @test asc_const.latent_model isa AbstractPriorModel
    sim = as_turing_model(asc_const, missing, fill(50.0, 8))().y_t
    @test length(sim) == 8
    @test all(>=(0), sim)
    # Pin the "single shared value" semantics: with a multiplicative transform
    # the
    # ascertained expected series is a constant scaling of Y_t (same factor at
    # every t), i.e. one shared draw broadcast — not a per-t iid effect.
    # Use the exp-scale (default-style) transform so a negative shared draw
    # still
    # yields a positive expected series (a plain `Y_t .* x` can go negative for
    # a
    # `Normal` draw and make the inner `PoissonError` throw a DomainError — the
    # constant-scaling invariant we are pinning holds either way).
    exp_series = as_turing_model(
        Ascertainment(
            PoissonError(), Normal(0.0, 0.1);
            transform = (Y_t, x) -> Y_t .* exp.(x)
        ),
        missing, fill(20.0, 6)
    )().expected
    ratio = exp_series ./ 20.0
    @test all(≈(first(ratio)), ratio)
    # The constant factor is one shared draw: the underlying expected series is
    # a
    # single global exp(θ) scaling. Recover the scaling with FixedIntercept.
    Y = fill(20.0, 6)
    asc_fixed = Ascertainment(
        PoissonError(), FixedIntercept(0.0);
        transform = (Y_t, x) -> Y_t .* x
    )
    @test asc_fixed.latent_model isa AbstractPriorModel
    # A latent model still gives a time-varying effect (existing behaviour).
    asc_tv = Ascertainment(PoissonError(), LatentSeries(RandomWalk()))
    @test asc_tv.latent_model isa AbstractPriorModel
    @test length(as_turing_model(asc_tv, missing, Y)().y_t) == length(Y)
end

@testitem "nested Ascertainment layers need different prefixes" begin
    using ComposableTuringIDModels, Distributions
    using Accessors: @set
    using DynamicPPL: VarInfo

    inner = Ascertainment(PoissonError(), Normal())
    @test_throws "latent_prefix" Ascertainment(inner, Normal())
    # A layer between the two does not hide the clash.
    @test_throws "latent_prefix" Ascertainment(
        LatentDelay(inner, [0.5, 0.5]), Normal()
    )

    outer = Ascertainment(inner, Normal(); latent_prefix = "Outer")
    model = as_turing_model(outer, fill(5, 4), fill(10.0, 4))
    names = string.(keys(VarInfo(model)))
    @test sort(names) == ["Ascertainment.intercept", "Outer.intercept"]
    @test_throws "latent_prefix" @set outer.latent_prefix = "Ascertainment"

    # Streams and prefixed models name their own variables, so a layer inside
    # one cannot clash with a layer outside it.
    split = SplitObservations((a = inner, b = inner))
    @test Ascertainment(split, Normal()) isa Ascertainment
    prefixed = PrefixObservationModel(; model = inner, prefix = "a")
    @test Ascertainment(prefixed, Normal()) isa Ascertainment
end

@testitem "Aggregate sums expected observations over windows" begin
    using ComposableTuringIDModels, Random
    using ComposableTuringIDModels: Aggregate
    Random.seed!(52)
    agg = Aggregate(PoissonError(), [0, 0, 0, 0, 7, 0, 0])
    res = as_turing_model(agg, missing, fill(1.0, 28))()
    out = res.y_t
    @test length(out) == 28
    # Only the present (weekly) positions are non-zero.
    @test count(!=(0), out) == 4
    # `Aggregate` also threads through the uniform contract: its `expected` is
    # the
    # scattered per-window expected means (so it can feed a `SplitObservations`
    # stream).
    @test length(res.expected) == 28
    @test count(!=(0), res.expected) == 4
end

@testitem "Aggregate rejects a negative window" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: Aggregate
    using Accessors: @set

    @test_throws "negative" Aggregate(PoissonError(), [-3, 0, 7])
    agg = Aggregate(PoissonError(), [0, 0, 7])
    @test_throws "negative" @set agg.aggregation = [0, 0, -7]
end

@testitem "Aggregate clips a window reaching back before the first value" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: Aggregate
    Y = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    # The window ending on day 2 is four days wide, so it reaches back before
    # day 1 and sums only the two values it covers.
    agg = Aggregate(PoissonError(), [0, 4, 0, 0, 3, 0])
    res = as_turing_model(agg, missing, Y)()
    @test res.expected[2] ≈ 1.0 + 2.0
    @test res.expected[5] ≈ 4.0 + 8.0 + 16.0
    @test count(!=(0), res.expected) == 2

    # A shorter expected series is right-aligned against the windows, so the
    # window ending on day 5 covers its first three values and the window ending
    # on day 2 covers none, and is dropped rather than scored as a zero.
    short = as_turing_model(agg, Vector{Missing}(missing, 6), Y[1:4])()
    @test short.expected[5] ≈ 1.0 + 2.0 + 4.0
    @test short.expected[2] == 0

    # A window wider than the whole series sums every value before it.
    wide = Aggregate(PoissonError(), [0, 0, 9, 0, 0, 0])
    @test as_turing_model(wide, missing, Y)().expected[3] ≈ 1.0 + 2.0 + 4.0
end

@testitem "Aggregate sums gapped and overlapping windows" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: Aggregate
    Y = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    # Two-day windows ending on days 2 and 6 leave days 3 and 4 unreported.
    gaps = as_turing_model(
        Aggregate(PoissonError(), [0, 2, 0, 0, 0, 2]),
        missing, Y
    )()
    @test gaps.expected[2] ≈ 1.0 + 2.0
    @test gaps.expected[6] ≈ 16.0 + 32.0
    # Windows ending on days 4 and 6 share days 3 and 4.
    overlap = as_turing_model(
        Aggregate(PoissonError(), [0, 0, 0, 4, 0, 4]),
        missing, Y
    )()
    @test overlap.expected[4] ≈ 1.0 + 2.0 + 4.0 + 8.0
    @test overlap.expected[6] ≈ 4.0 + 8.0 + 16.0 + 32.0
end

@testitem "ReportingCDF produces a length-n completeness curve" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: AbstractPriorModel,
        implements_prior_interface

    # Role + interface conformance: the correction is a latent-role component.
    c = ReportingCDF([0.2, 0.6, 1.0])
    @test c isa AbstractPriorModel
    @test implements_prior_interface(c)

    # A precomputed curve is padded with ones to the requested length (older
    # reference days are fully reported).
    @test as_turing_model(c, 5)() == [0.2, 0.6, 1.0, 1.0, 1.0]
    # When the curve is at least as long as n, only its head is used.
    @test as_turing_model(
        ReportingCDF(collect(range(0.05, 1.0; length = 20))),
        5
    )() == collect(range(0.05, 1.0; length = 20))[1:5]

    # A curve out of [0, 1] is rejected at construction.
    @test_throws Exception ReportingCDF([0.2, 0.6, 1.5])
    @test_throws Exception ReportingCDF([-0.1, 0.6, 1.0])
    # A NON-monotonic curve is allowed: the correction is a free completeness
    # curve, not necessarily a CDF, so over-/under-reporting that recovers
    # works.
    nonmono = ReportingCDF([0.6, 0.2, 0.9])
    @test as_turing_model(nonmono, 3)() == [0.6, 0.2, 0.9]

    # The distribution constructor accumulates the masses `LatentDelay` uses:
    # non-decreasing, and complete past the longest delay.
    cd = ReportingCDF(truncated(Normal(5.0, 2.0), 0.0, Inf))
    F = as_turing_model(cd, 20)()
    @test issorted(F)
    @test F[length(cd.cdf)] >= 1 - 1.0e-3
    @test F[end] == 1
    @test all(0 .<= F .<= 1 + 1.0e-8)
end

@testitem "RightTruncate construction and interface" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: AbstractObservationModel,
        implements_observation_interface

    # Role + interface conformance (the nowcasting modifier is an observation
    # model).
    o = RightTruncate(PoissonError(), [0.2, 0.6, 1.0])
    @test o isa AbstractObservationModel
    @test implements_observation_interface(o)
    # The convenience constructors wrap the correction in a ReportingCDF
    # submodel.
    @test o.cdf_model isa ReportingCDF
    @test RightTruncate(
        PoissonError(),
        truncated(Normal(5.0, 2.0), 0.0, Inf)
    ).cdf_model isa ReportingCDF
    # A correction submodel can be supplied directly.
    @test RightTruncate(
        PoissonError(),
        ReportingCDF([0.2, 0.6, 1.0])
    ).cdf_model isa ReportingCDF
end

@testitem "RightTruncate scales expected eventual totals by the delay CDF" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(60)

    # Huge expected means make the Poisson draw ≈ its mean, so the realised
    # observed-so-far reveals the applied scaling. With a 3-bin CDF and a
    # length-6
    # series, reference days older than the delay support are fully reported.
    n = 6
    Y = fill(1.0e6, n)
    F = [0.2, 0.5, 1.0]                       # completeness by age 0, 1, 2
    obs = RightTruncate(PoissonError(), F)
    sim = as_turing_model(obs, missing, Y)().y_t
    # Completeness by reference day t = reverse of [F; ones(n - length(F))]:
    # the most recent day (t = n, age 0) is scaled by F[1], the oldest by 1.
    expected_scale = reverse(vcat(F, ones(n - length(F))))
    @test all(abs.(sim ./ Y .- expected_scale) .< 0.01)

    # The oldest day (t = 1) is fully reported; the most recent (t = n) least
    # so.
    @test isapprox(sim[1] / Y[1], 1.0; atol = 0.01)
    @test isapprox(sim[n] / Y[n], F[1]; atol = 0.01)
end

@testitem "RightTruncate with a complete delay reduces to the inner model" begin
    using ComposableTuringIDModels, Random
    Random.seed!(61)
    n = 8
    Y = fill(50.0, n)

    # A fully-reported delay (CDF all ones, or a single bin F = [1.0] padded to
    # ones) means every reference day is complete, so the modifier is a no-op:
    # it reduces exactly to the wrapped error model.
    for F in (ones(n), [1.0])
        Random.seed!(123)
        scaled = as_turing_model(
            RightTruncate(PoissonError(), F), missing, Y
        )().y_t
        Random.seed!(123)
        inner = as_turing_model(PoissonError(), missing, Y)().y_t
        @test scaled == inner
    end
end

@testitem "RightTruncate accepts a custom (non-default) correction submodel" begin
    using ComposableTuringIDModels, Random
    using ComposableTuringIDModels: implements_observation_interface
    Random.seed!(64)
    # The correction is a submodel, so a user can supply any latent component
    # producing the length-n completeness curve — here a flat 0.5 correction
    # (not a CDF shape at all), exercising the composable-submodel slot.
    custom = TransformLatentModel(
        FixedIntercept(0.0), x -> fill(0.5, length(x))
    )
    obs = RightTruncate(PoissonError(), custom)
    @test implements_observation_interface(obs)

    Y = fill(1.0e6, 5)
    sim = as_turing_model(obs, missing, Y)().y_t
    # Every reference day is down-weighted by the flat 0.5 correction.
    @test all(abs.(sim ./ Y .- 0.5) .< 0.01)
end

@testitem "RightTruncate simulate-then-condition and length handling" begin
    using ComposableTuringIDModels, Random
    Random.seed!(62)
    n = 10
    Y = fill(100.0, n)
    F = collect(range(0.1, 1.0; length = n))
    obs = RightTruncate(PoissonError(), F)

    sim = as_turing_model(obs, missing, Y)().y_t
    @test length(sim) == n
    @test all(>=(0), sim)
    # Conditioning on the simulated data returns it.
    @test as_turing_model(obs, sim, Y)().y_t == sim

    # A CDF shorter than the series is fine: older days are taken complete.
    short = RightTruncate(PoissonError(), [0.3, 0.7, 1.0])
    @test length(as_turing_model(short, missing, fill(10.0, 20))().y_t) == 20
    # A CDF longer than the series is also fine (only its head is used).
    long = RightTruncate(PoissonError(), collect(range(0.05, 1.0; length = 30)))
    @test length(as_turing_model(long, missing, fill(10.0, 5))().y_t) == 5
end

@testitem "RightTruncate composes with a renewal model end-to-end" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    Random.seed!(63)
    gen_int = [0.2, 0.3, 0.5]
    n = 25
    model = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        RightTruncate(
            NegativeBinomialError(),
            truncated(Normal(4.0, 1.5), 0.0, Inf)
        )
    )

    sim = as_turing_model(model, missing, n)()
    y = sim.generated_y_t
    @test length(y) == n
    # The composed posterior builds and evaluates when conditioned on the data,
    # reproducing the conditioned observations as a generated quantity.
    @test as_turing_model(model, y, n)().generated_y_t == y

    # It also composes as a single-stream SplitObservations.
    stk = SplitObservations(
        (
            reported = RightTruncate(
                PoissonError(),
                truncated(Normal(4.0, 1.5), 0.0, Inf)
            ),
        )
    )
    out = as_turing_model(stk, (reported = missing,), fill(100.0, n))().y_t
    @test length(out) == 1
    @test length(out.reported) == n
end

@testitem "PrefixObservationModel prefixes observation parameters" begin
    using ComposableTuringIDModels, Random
    Random.seed!(53)
    pom = PrefixObservationModel(
        model = NegativeBinomialError(), prefix = "Test"
    )
    names = string.(
        collect(keys(rand(as_turing_model(pom, missing, fill(10.0, 5)))))
    )
    @test any(startswith("Test."), names)
end

@testitem "RecordExpectedObs and TransformObservationModel wrap an error model" begin
    using ComposableTuringIDModels, Random
    Random.seed!(54)
    Y = fill(10.0, 30)
    reo = RecordExpectedObs(NegativeBinomialError())
    @test length(as_turing_model(reo, missing, Y)().y_t) == length(Y)

    tom = TransformObservationModel(NegativeBinomialError())
    @test length(as_turing_model(tom, missing, Y)().y_t) == length(Y)
end

@testitem "ReportTriangle constructs the reporting triangle and masks t+d≤now" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: AbstractObservationModel, define_y_t,
        implements_observation_interface
    Random.seed!(70)
    obs = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])     # Dmax = 2

    # Role + interface conformance: it is an observation model whose `y_t` is a
    # reporting triangle (built from a matrix via `define_y_t`).
    @test obs isa AbstractObservationModel
    N = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
    tri = define_y_t(obs, N, fill(20.0, 4); now = 4)
    @test tri isa ReportingTriangle
    @test implements_observation_interface(obs; y_t = tri, Y_t = fill(20.0, 4))

    # The mask is exactly `t + d ≤ now` (delays d = 0,1,2 on the columns).
    expected = BitMatrix([t + d <= 4 for t in 1:4, d in 0:2])
    @test tri.observed == expected
    @test tri.observed == BitMatrix(
        [
            true true true; true true true;
            true true false; true false false
        ]
    )
    @test tri.Dmax == 2

    # A triangle whose Dmax does not match the model's delay PMF is rejected.
    @test_throws Exception define_y_t(
        obs,
        ReportingTriangle(zeros(Int, 4, 5), trues(4, 5), 4), fill(20.0, 4)
    )
    # A count matrix with the wrong number of delay columns is rejected.
    @test_throws Exception define_y_t(obs, zeros(Int, 4, 5), fill(20.0, 4))
end

@testitem "ReportTriangle takes the delay as a composable PMF submodel" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: AbstractPriorModel, define_y_t,
        implements_prior_interface
    Random.seed!(76)

    # ReportingPMF is the delay submodel (a latent-role component), mirroring
    # how
    # ReportingCDF is RightTruncate's correction submodel.
    pm = ReportingPMF([0.5, 0.3, 0.2])
    @test pm isa AbstractPriorModel
    @test implements_prior_interface(pm)
    @test as_turing_model(pm, 10)() == [
        0.5, 0.3, 0.2,
    ]   # n is ignored (PMF by delay)
    # A distribution's PMF leaves out at most the default `cutoff` of it.
    pmd = ReportingPMF(truncated(Normal(2.0, 1.0), 0.0, Inf))
    @test 1 - 1.0e-3 <= sum(as_turing_model(pmd, 5)()) < 1
    # A PMF that does not sum to 1 / is negative is rejected.
    @test_throws Exception ReportingPMF([0.5, 0.3])
    @test_throws Exception ReportingPMF([-0.1, 0.6, 0.5])

    # The three ReportTriangle constructors all wrap a delay submodel.
    @test ReportTriangle(
        PoissonError(), [0.5, 0.3, 0.2]
    ).delay_model isa ReportingPMF
    @test ReportTriangle(
        PoissonError(),
        truncated(Normal(2.0, 1.0), 0.0, Inf)
    ).delay_model isa ReportingPMF
    obs = ReportTriangle(PoissonError(), ReportingPMF([0.6, 0.25, 0.15]))
    @test obs.delay_model isa ReportingPMF

    # Dmax is read statically from the delay submodel (before the PMF is
    # sampled),
    # so the triangle sizes correctly and the model simulates.
    tri = define_y_t(obs, fill(0, 5, 3), fill(20.0, 5); now = 5)
    @test tri.Dmax == 2
    @test as_turing_model(
        obs, missing, fill(20.0, 6)
    )().y_t isa ReportingTriangle
end

@testitem "define_y_t builds a triangle from a matrix and a long-form table" begin
    using ComposableTuringIDModels, Random
    using ComposableTuringIDModels: define_y_t
    Random.seed!(71)
    obs = ReportTriangle(PoissonError(), [0.6, 0.25, 0.15])   # Dmax = 2
    N = [10 5 2; 12 6 3; 14 7 4]                            # 3 reference days

    from_matrix = define_y_t(obs, N, fill(20.0, 3); now = 3)

    # The same data as long-form `(reference, delay, count)` rows.
    refs = Int[]
    dls = Int[]
    cts = Int[]
    for t in 1:3, d in 0:2

        push!(refs, t)
        push!(dls, d)
        push!(cts, N[t, d + 1])
    end
    tbl = (reference = refs, delay = dls, count = cts)
    from_table = define_y_t(obs, tbl, fill(20.0, 3); now = 3)

    @test from_table.counts == N
    @test from_table.observed == from_matrix.observed
    @test from_table.Dmax == from_matrix.Dmax == 2

    # A `missing` series gives a fully observed triangle (now = n + Dmax) of
    # `missing` cells, sized to `Y_t`.
    mt = define_y_t(obs, missing, fill(20.0, 5))
    @test size(mt.counts) == (5, 3)
    @test all(ismissing, mt.counts)
    @test all(mt.observed)
end

@testitem "ReportTriangle simulates, conditions, and recovers per-cell means" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(72)
    pmf = [0.5, 0.3, 0.2]
    obs = ReportTriangle(PoissonError(), pmf)
    n = 7
    Y = fill(40.0, n)

    # Simulate: a fully observed triangle of non-negative integer counts.
    sim = as_turing_model(obs, missing, Y)().y_t
    @test sim isa ReportingTriangle
    @test size(sim.counts) == (n, 3)
    @test all(c -> c >= 0, sim.counts[sim.observed])

    # Condition on the simulated triangle: the observed cells round-trip.
    cond = as_turing_model(obs, sim, Y)().y_t
    @test cond.counts[sim.observed] == sim.counts[sim.observed]

    # Each cell mean is `Y_t · p[d+1]`: average a stack of simulated triangles
    # (a plain sum / count, to avoid a Statistics dep in the clean test env).
    Random.seed!(73)
    draws = [
        Float64.(as_turing_model(obs, missing, fill(100.0, 5))().y_t.counts)
            for _ in 1:4000
    ]
    cell_means = sum(draws) ./ length(draws)
    for d in 0:2
        @test isapprox(cell_means[1, d + 1], 100.0 * pmf[d + 1]; rtol = 0.05)
    end
end

@testitem "ReportTriangle observed row-sums reconcile with RightTruncate marginal" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(74)
    # Consistency check: the observed triangle row-sums equal the marginal
    # `RightTruncate` conditions on. With `now = n`, reference day `t` has age
    # `a = n - t` and observed delays `d = 0 … a`, so
    #   Σ_{d=0}^{a} μ_t · p[d+1] = μ_t · F[a+1],
    # the CDF-scaled expected observed-so-far that `RightTruncate` applies.
    pmf = [0.5, 0.3, 0.2]
    Dmax = length(pmf) - 1
    n = 8
    μ = collect(range(20.0, 80.0; length = n))      # expected eventual totals

    # Expected (noise-free) observed row-sums from the masked triangle.
    triangle_rowsums = zeros(n)
    for t in 1:n, d in 0:Dmax

        (
            t + d <= n
        ) || continue                    # the `t + d ≤ now` mask, now = n
        triangle_rowsums[t] += μ[t] * pmf[d + 1]
    end

    # The `RightTruncate` scaling: build the completeness curve from the SAME
    # delay (via `ReportingCDF`, the released-CD cumsum path) and reverse it
    # onto
    # the reference-day axis, exactly as `RightTruncate` does internally.
    completeness = as_turing_model(ReportingCDF(cumsum(pmf)), n)()
    right_truncate_scaled = μ .* reverse(completeness)

    @test triangle_rowsums ≈ right_truncate_scaled rtol = 1.0e-10
    # The oldest day is fully reported; the most recent only its delay-0
    # fraction.
    @test triangle_rowsums[1] ≈ μ[1] rtol = 1.0e-10
    @test triangle_rowsums[n] ≈ μ[n] * pmf[1] rtol = 1.0e-10
end

@testitem "ReportTriangle composes with the renewal infection process" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    Random.seed!(75)
    gen_int = [0.2, 0.3, 0.5]
    renewal = Renewal(
        ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
        initialisation = Normal()
    )

    # Released-CD discretised-delay constructor (the LatentDelay path).
    obs = ReportTriangle(
        NegativeBinomialError(),
        truncated(Normal(2.0, 1.0), 0.0, Inf)
    )
    model = IDModel(renewal, obs)

    sim = as_turing_model(model, missing, 15)()
    @test sim.generated_y_t isa ReportingTriangle
    @test length(sim.I_t) == 15

    # Conditioning on the simulated triangle builds and evaluates.
    cond = as_turing_model(model, sim.generated_y_t, 15)()
    @test cond.generated_y_t isa ReportingTriangle

    # A triangle stream composes alongside a plain-vector stream under
    # SplitObservations.
    stk = SplitObservations(
        (
            tri = ReportTriangle(PoissonError(), [0.6, 0.25, 0.15]),
            cases = PoissonError(),
        )
    )
    out = as_turing_model(
        stk, (tri = missing, cases = missing), fill(20.0, 8)
    )().y_t
    @test keys(out) == (:tri, :cases)
    @test out.tri isa ReportingTriangle
    @test length(out.cases) == 8
end

@testitem "UncertainDelay builds an inferred-delay LatentDelay" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: AbstractObservationModel
    u = UncertainDelay(
        LogNormal,
        [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)]; max_delay = 20
    )
    @test u isa ComposableTuringIDModels.AbstractPriorModel
    obs = LatentDelay(NegativeBinomialError(), u)
    @test obs isa AbstractObservationModel
    # A fixed horizon `D` is required so the PMF length is constant across
    # draws.
    @test_throws ArgumentError UncertainDelay(
        LogNormal,
        [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)];
        max_delay = nothing
    )
    # The fixed-PMF constructors are unaffected (no regression).
    @test LatentDelay(
        PoissonError(), [0.3, 0.4, 0.3]
    ) isa AbstractObservationModel
    @test LatentDelay(PoissonError(), truncated(Normal(5, 2), 0, Inf)) isa
        AbstractObservationModel
end

@testitem "a delay distribution runs to its bound or its cutoff" begin
    using ComposableTuringIDModels, Distributions
    using ComposableRecurrences: delay_masses
    function masses(d; kwargs...)
        return LatentDelay(PoissonError(), d; kwargs...).delay.kernel
    end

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
        @test m == delay_masses(d, length(m))
    end
    @test masses(d; max_delay = 60) == masses(d)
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

@testitem "UncertainDelay samples a valid delay PMF per draw" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(101)
    u = UncertainDelay(
        LogNormal,
        [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)]; max_delay = 15
    )
    # Each prior draw builds a non-negative PMF of constant length. A draw with
    # delays past `max_delay` loses them, so the masses sum to at most one.
    lens = Int[]
    for _ in 1:20
        pmf = as_turing_model(u)()
        @test 0 < sum(pmf) <= 1 + 1.0e-8
        @test all(>=(0), pmf)
        push!(lens, length(pmf))
    end
    @test all(==(first(lens)), lens)

    obs = LatentDelay(PoissonError(), u)
    Y = fill(100.0, 40)
    sim = as_turing_model(obs, missing, Y)().y_t
    @test length(sim) == length(Y) - observation_lead_in(obs)
    @test all(>=(0), sim)
end

@testitem "LatentDelay recovers an uncertain delay's parameters" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random, Statistics
    Random.seed!(20240716)
    # Simulate reports from a KNOWN LogNormal reporting delay convolving a
    # smooth
    # epidemic bump, then infer the delay parameters through the priors seam.
    n = 60
    t = 1:n
    Y_t = 800.0 .* exp.(-((t .- 32) ./ 10.0) .^ 2) .+ 5.0
    μ0, σ0 = 1.5, 0.4
    truth = LatentDelay(PoissonError(), LogNormal(μ0, σ0); max_delay = 20)
    y = as_turing_model(truth, missing, Y_t)().y_t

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

    # The delay parameters are namespaced under the `delay` prior slot.
    meanlog = mean(chain[@varname(delay.param1)])
    sdlog = mean(chain[@varname(delay.param2)])
    @test isapprox(meanlog, μ0; atol = 0.15)
    @test isapprox(sdlog, σ0; atol = 0.15)
end

@testitem "LatentDelay accepts a per-time sequence of delay PMFs" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: AbstractObservationModel
    using ComposableTuringIDModels: _delay_timevarying
    Random.seed!(80)
    n = 20
    d = 3
    # A per-time sequence of delay PMFs: the delay sharpens over time.
    normalise(w) = w ./ sum(w)
    pmfs = [normalise([0.6 - 0.02t, 0.3, 0.1 + 0.02t]) for t in 1:n]
    obs = LatentDelay(PoissonError(), pmfs)
    @test obs isa AbstractObservationModel
    # The delay field is recognised as time-varying (per-time kernels).
    @test _delay_timevarying(obs.delay) == true

    # A varying expected-observation series so the delay shape actually matters
    # (a constant series convolves to itself under any PMF summing to 1).
    Y = 20.0 .* (1:n)
    # The noise-free expected series is the time-varying convolution, shortened
    # by
    # the delay length (as for a fixed PMF): length n - d + 1.
    exp_tv = as_turing_model(obs, missing, Y)().expected
    @test length(exp_tv) == n - d + 1

    # A per-time sequence differs from applying any single fixed PMF: use the
    # first PMF fixed and confirm the series is not identical.
    exp_fixed = as_turing_model(
        LatentDelay(PoissonError(), first(pmfs)), missing, Y
    )().expected
    @test !isapprox(exp_tv, exp_fixed)

    # Reduction invariant: a per-time sequence of IDENTICAL PMFs reproduces the
    # single-fixed-PMF expected series exactly.
    same = [copy(first(pmfs)) for _ in 1:n]
    exp_same = as_turing_model(
        LatentDelay(PoissonError(), same), missing, Y
    )().expected
    @test exp_same ≈ exp_fixed

    # Validation: PMFs must be valid and all the same length.
    @test_throws Exception LatentDelay(
        PoissonError(),
        [[0.5, 0.5], [0.3, 0.3, 0.4]]
    )          # unequal lengths
    @test_throws Exception LatentDelay(
        PoissonError(),
        [[0.5, 0.4], [0.6, 0.5]]
    )               # do not sum to 1
    @test_throws Exception LatentDelay(
        PoissonError(),
        [[-0.1, 1.1], [0.5, 0.5]]
    )              # negative entry
end

@testitem "UncertainDelay with a process parameter is time-varying" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: _delay_timevarying, AbstractPriorModel
    Random.seed!(81)
    # A LogNormal delay whose meanlog is a RandomWalk (time-varying location)
    # and
    # whose sdlog carries a constant prior.
    utv = UncertainDelay(
        LogNormal,
        [
            LatentSeries(RandomWalk()), truncated(Normal(0.4, 0.2), 0, Inf),
        ]; max_delay = 8
    )
    @test utv isa AbstractPriorModel
    @test _delay_timevarying(utv) == true

    # The `n`-method yields one valid PMF per time point, all the same length,
    # and
    # the sequence is genuinely time-varying (not all identical).
    n = 15
    kernels = as_turing_model(utv, n)()
    @test length(kernels) == n
    @test all(k -> 0 < sum(k) <= 1 + 1.0e-8, kernels)
    @test all(k -> all(>=(0), k), kernels)
    @test all(k -> length(k) == length(first(kernels)), kernels)
    @test !all(k -> k ≈ first(kernels), kernels)

    # A time-varying delay needs a length: standing in for a single
    # time-invariant
    # PMF (the no-`n` method) raises a clear error.
    @test_throws ArgumentError as_turing_model(utv)

    # Composed into an observation model it simulates a full-length series whose
    # noise-free expected series is the (shortened) time-varying convolution.
    obs = LatentDelay(PoissonError(), utv)
    d = length(first(kernels))
    exp_tv = as_turing_model(obs, missing, fill(100.0, n))().expected
    @test length(exp_tv) == n - d + 1
    sim = as_turing_model(obs, missing, fill(100.0, n))().y_t
    @test length(sim) == n - d + 1
    # The sampled per-time delay parameters are namespaced under `delay`.
    names = string.(
        collect(
            keys(
                rand(
                    as_turing_model(obs, missing, fill(100.0, n))
                )
            )
        )
    )
    @test any(startswith("delay.param1."), names)
    @test "delay.param2" in names
end

@testitem "time-varying delay differentiates (ForwardDiff)" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: LogDensityFunction, VarInfo, link, getlogjoint
    import LogDensityProblems as LDP
    import DifferentiationInterface as DI
    Random.seed!(82)
    # A process-parameter (time-varying) reporting delay composed with a renewal
    # model. The gradient must flow through the per-time discretisation
    # (`delay_masses`) and the time-indexed convolution.
    model = IDModel(
        Renewal(;
            generation_time = [0.2, 0.3, 0.5], rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        LatentDelay(
            NegativeBinomialError(),
            UncertainDelay(
                LogNormal,
                [
                    LatentSeries(RandomWalk()),
                    truncated(Normal(0.4, 0.2), 0, Inf),
                ];
                max_delay = 6
            )
        )
    )
    n = 12
    y = as_turing_model(model, missing, n)().generated_y_t
    m = as_turing_model(model, y, n)
    vi = link(VarInfo(m), m)
    ldf = LogDensityFunction(m, getlogjoint, vi)
    # A representative point (not the all-zeros origin), as the package AD
    # harness
    # uses (see test/unit/base/timevarying_params.jl).
    θ = 0.3 .* randn(MersenneTwister(1), LDP.dimension(ldf))
    grad = DI.gradient(x -> LDP.logdensity(ldf, x), DI.AutoForwardDiff(), θ)
    @test all(isfinite, grad)
    @test length(grad) == length(θ)
end

@testitem "forecast extends a time-varying (process-param) delay" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(83)
    # A time-varying delay adds a latent (RandomWalk) stream for its meanlog.
    # That
    # stream is non-centred, so `forecast` extends it with independent prior
    # draws
    # exactly as for any other latent — the process-param delay forecasts.
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal(1.0, 0.5)
        ),
        LatentDelay(
            PoissonError(),
            UncertainDelay(
                LogNormal,
                [
                    LatentSeries(RandomWalk()),
                    truncated(Normal(0.4, 0.2), 0, Inf),
                ];
                max_delay = 5
            )
        )
    )
    T = 15
    y = fill(5, T)
    chain = sample(as_turing_model(model, y, T), Prior(), 40; progress = false)
    fc = forecast(model, y, chain, 7)
    @test size(fc, 1) == size(chain, 1)
end

@testitem "A delay nested in an Aggregate right-aligns on windows" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Aggregate
    using ComposableTimeSeries: RandomWalk
    Random.seed!(292)
    # Weekly reporting over 28 days: the present windows end on days 7, 14, 21
    # and 28. A spike on the last day of each window makes the window totals
    # 1, 2, 3, 4, so the delayed series says which units the delay is in.
    aggregation = [0, 0, 0, 0, 0, 0, 7]
    Y = zeros(28)
    Y[7], Y[14], Y[21], Y[28] = 1.0, 2.0, 3.0, 4.0
    # A point mass at the third PMF entry is a lag of two.
    pmf = [0.0, 0.0, 1.0]

    # Delay inside: the daily series is summed into windows first, so the lag is
    # two *windows* (14 days). The 4 window totals become 2 delayed windows,
    # which land on the last two present days.
    inside = as_turing_model(
        Aggregate(LatentDelay(PoissonError(), pmf), aggregation), missing, Y
    )()
    @test length(inside.expected) == 28
    @test inside.expected[[7, 14, 21, 28]] == [0.0, 0.0, 1.0, 2.0]
    @test all(iszero, inside.expected[setdiff(1:28, [21, 28])])

    # Delay outside: the daily series is delayed first, so the lag is two *days*
    # and each window total shifts by one window's worth of spike.
    outside = as_turing_model(
        LatentDelay(Aggregate(PoissonError(), aggregation), pmf), missing, Y
    )()
    @test length(outside.expected) == 28
    @test outside.expected[[7, 14, 21, 28]] == [0.0, 1.0, 2.0, 3.0]

    # The reported issue: a nested delay must not break model construction.
    obs = Aggregate(LatentDelay(PoissonError(), fill(1 / 3, 3)), aggregation)
    idm = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal(1.0, 0.5)
        ),
        obs
    )
    @test length(rand(as_turing_model(idm, fill(10, 28), 28))) > 0

    # A delay exactly as long as the window series leaves a single window.
    one_left = as_turing_model(
        Aggregate(LatentDelay(PoissonError(), fill(0.25, 4)), aggregation),
        missing, Y
    )()
    @test count(!=(0), one_left.expected) == 1
    @test one_left.expected[28] ≈ sum(1:4) / 4

    # A delay longer than the window series has nothing to align to.
    @test_throws Exception as_turing_model(
        Aggregate(LatentDelay(PoissonError(), fill(0.2, 5)), aggregation),
        missing, Y
    )()
end

@testitem "An aggregation window covering no expected values is not scored" begin
    using ComposableTuringIDModels, DynamicPPL, Random
    using ComposableTuringIDModels: Aggregate
    Random.seed!(308)
    # Weekly reporting over 28 days with the delay OUTSIDE the aggregation, so
    # it is measured in time points. An 8-entry PMF consumes the first seven
    # days, leaving the window that ends on day 7 with no expected value to sum
    # at all. That window says nothing about the data and must not be scored.
    aggregation = [0, 0, 0, 0, 0, 0, 7]
    Y = fill(1.0, 28)
    y = fill(2, 28)
    obs = LatentDelay(Aggregate(PoissonError(), aggregation), fill(1 / 8, 8))

    function logdensity(model, data)
        mdl = as_turing_model(model, data, Y)
        return logjoint(mdl, VarInfo(mdl))
    end

    # The count reported in the uncovered window does not enter the likelihood.
    moved = copy(y)
    moved[7] = 99
    @test logdensity(obs, y) == logdensity(obs, moved)
    # A covered window's count still does.
    covered = copy(y)
    covered[14] = 99
    @test logdensity(obs, y) != logdensity(obs, covered)
    # The covered windows are untouched: each still sums its full seven days.
    @test as_turing_model(obs, y, Y)().expected[[14, 21, 28]] == [7.0, 7.0, 7.0]

    # A window only PARTIALLY covered keeps being scored, against the expected
    # values that do cover it. A point mass at the third PMF entry is a lag of
    # two, so the first window sums five of its seven days.
    partial = LatentDelay(
        Aggregate(PoissonError(), aggregation), [0.0, 0.0, 1.0]
    )
    @test as_turing_model(partial, y, Y)().expected[7] == 5.0
    part_moved = copy(y)
    part_moved[7] = 99
    @test logdensity(partial, y) != logdensity(partial, part_moved)

    # Nothing left to score at all is an error, not an empty likelihood: the
    # single window ends on day 7 and the delay consumes every one of them.
    @test_throws Exception as_turing_model(
        obs, fill(2, 8), fill(1.0, 8)
    )()
end

@testitem "A MissingObservations carrier reads like the series it replaces" begin
    using ComposableTuringIDModels: MissingObservations
    carrier = MissingObservations([1, 0, 3, 4], Bool[1, 0, 1, 1])

    # The carrier stands in for a `Vector{Union{Missing, Int}}`, so it reports
    # the same shape and gives `missing` where the entry is absent.
    @test length(carrier) == 4
    @test size(carrier) == (4,)
    @test eltype(carrier) == Union{Missing, Int}
    @test carrier[1] == 1
    @test ismissing(carrier[2])

    # A vector index keeps value and mask together, so the result is still a
    # carrier rather than a bare value vector.
    masked = carrier[Bool[1, 1, 0, 1]]
    @test masked isa MissingObservations
    @test masked.value == [1, 0, 4]
    @test masked.present == Bool[1, 0, 1]
    @test carrier[[2, 3]].present == Bool[0, 1]
end

@testitem "Aggregate fits a partially-missing series" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Aggregate
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: concrete_observations
    using DynamicPPL: VarInfo
    Random.seed!(326)
    # A weekly aggregation over 28 days measured only on the reporting days.
    # `concrete_observations` narrows this into a `MissingObservations`
    # carrier, which `Aggregate` indexes directly.
    weekly = Aggregate(PoissonError(), [0, 0, 0, 0, 0, 0, 7])
    y = Vector{Union{Missing, Int}}(missing, 28)
    y[7:7:28] .= [50, 60, 55, 65]

    # Bare, on the narrowed carrier and on the ragged vector alike.
    for data in (concrete_observations(y), y)
        bare = as_turing_model(weekly, data, fill(10.0, 28))()
        @test length(bare.y_t) == 28
        @test bare.y_t[7:7:28] == [50, 60, 55, 65]
    end

    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ), weekly
    )
    mdl = as_turing_model(model, y, 28)
    out = mdl()
    @test length(out.generated_y_t) == 28
    @test out.generated_y_t[7:7:28] == [50, 60, 55, 65]
    # The blanks stay out of the likelihood rather than becoming latents.
    @test !any(vn -> occursin("y_t", string(vn)), keys(VarInfo(mdl)))
end

@testitem "An aggregation window with no data is not scored" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Aggregate
    using ComposableTuringIDModels: concrete_observations, MissingObservations
    using DynamicPPL: VarInfo, logjoint
    # Weekly reporting over 28 days with the window ending on day 14 unmeasured.
    # That window has expected values to sum but no count to score them
    # against, so it must drop out exactly as an uncovered window does.
    agg = Aggregate(PoissonError(), [0, 0, 0, 0, 0, 0, 7])
    Y = fill(2.0, 28)
    y = Vector{Union{Missing, Int}}(missing, 28)
    y[[7, 21, 28]] .= [10, 12, 14]
    carrier = concrete_observations(y)

    # The returned series marks the unmeasured window rather than filling it.
    out = as_turing_model(agg, carrier, Y)()
    @test ismissing(out.y_t[14])
    @test out.y_t[[7, 21, 28]] == [10, 12, 14]
    # Every present window still sums its full seven days of expected values.
    @test out.expected[7:7:28] == fill(14.0, 4)

    # Two carriers differing only in the placeholder at the absent entries
    # score identically. Nothing there reaches the likelihood.
    shifted = MissingObservations(
        map((v, p) -> p ? v : v + 1000, carrier.value, carrier.present),
        carrier.present
    )
    mdl = as_turing_model(agg, carrier, Y)
    vi = VarInfo(mdl)
    @test logjoint(mdl, vi) ==
        logjoint(as_turing_model(agg, shifted, Y), vi)

    # And the log-joint is the sum over the measured windows alone.
    ref = sum(logpdf.(SafePoisson.(fill(14.0, 3)), [10, 12, 14]))
    @test logjoint(mdl, vi) ≈ ref
    # Measuring the fourth window adds its term, so the gap is a real omission.
    full = as_turing_model(agg, fill(13, 28), Y)
    @test logjoint(full, VarInfo(full)) != logjoint(mdl, vi)
end

@testitem "LatentDelay delays each stratum of a stratified series separately" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Stratify, IID
    using ComposableTimeSeries: RandomWalk
    # A `strata x time` matrix keeps its strata: the delay acts along time, so
    # the tail of one stratum never convolves into the head of the next.
    ld = LatentDelay(PoissonError(), [0.5, 0.3, 0.2])
    Y = [1.0 * ones(1, 12); 2.0 * ones(1, 12); 3.0 * ones(1, 12)]
    out = as_turing_model(ld, missing, Y)()
    @test size(out.expected) == (3, 10)
    @test out.expected == [
        1.0 * ones(1, 10); 2.0 * ones(1, 10); 3.0 * ones(1, 10)
    ]
    @test length(out.y_t) == 30
    # A vector is unchanged.
    vec_out = as_turing_model(ld, missing, fill(10.0, 12))()
    @test size(vec_out.expected) == (10,)
    # A delay composed over a SplitObservations of streams builds end to end on
    # a
    # stratified model.
    infection = DirectInfections(;
        Z = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
        initialisation = IID(Normal(log(20), 0.2))
    )
    obs = LatentDelay(
        SplitObservations(
            (a = PoissonError(), b = PoissonError())
        ), [0.5, 0.3, 0.2]
    )
    model = IDModel(infection, obs)
    y = (a = fill(5, 30), b = fill(1, 30))
    sim = as_turing_model(model, y)()
    @test size(sim.I_t, 1) == 2
    @test length.(values(sim.generated_y_t)) == (30, 30)
end

@testitem "a reporting delay with priors is estimated" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL, Random
    using ComposableTimeSeries: RandomWalk
    using Statistics: mean
    import ComposableTuringIDModels as C

    Random.seed!(5)
    n, Y = 15, collect(50.0:5.0:120.0)
    priors = [Normal(1.0, 0.3), truncated(Normal(0.5, 0.2), 0, Inf)]
    steady = UncertainDelay(LogNormal, priors; max_delay = 6)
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
    y = as_turing_model(
        ReportTriangle(PoissonError(), masses ./ sum(masses)),
        missing, Y
    )().y_t
    fixed = as_turing_model(
        ReportTriangle(
            PoissonError(), delay; max_delay = 6, cutoff = 0.05
        ),
        y, Y
    )
    estimated = as_turing_model(ReportTriangle(PoissonError(), steady), y, Y)
    @test loglikelihood(estimated, known) ≈ loglikelihood(fixed, (;))

    # Both also match sums written out by hand, with each mass averaged over
    # the time within the day of the first event.
    within = ((1:2000) .- 0.5) ./ 2000
    by_hand(d) = mean(
        u -> cdf(LogNormal(θ...), d + 1 - u) -
            (d >= u ? cdf(LogNormal(θ...), d - u) : 0.0), within
    )
    p = by_hand.(0:6)
    cells = y.counts
    @test loglikelihood(estimated, known) ≈ sum(
        logpdf(Poisson(Y[t] * p[d + 1]), cells[t, d + 1])
            for t in 1:n, d in 0:6
    ) rtol = 1.0e-6
    reported = [sum(p[1:min(n - t + 1, 7)]) for t in 1:n]
    totals = round.(Int, Y .* reported)
    @test loglikelihood(
        as_turing_model(RightTruncate(PoissonError(), steady), totals, Y),
        known
    ) ≈ sum(logpdf.(Poisson.(Y .* reported), totals)) rtol = 1.0e-6

    # A process as a parameter gives each reference day its own delay.
    drifting = UncertainDelay(
        LogNormal, [LatentSeries(RandomWalk()), priors[2]]; max_delay = 6
    )
    days = as_turing_model(drifting, n)()
    @test length(days) == n
    @test !(first(days) ≈ last(days))
    ages = C._completeness_by_age(days, n)
    @test ages[1] ≈ days[n][1]
    @test ages[3] ≈ sum(days[n - 2][1:3])
    @test ages[n] ≈ sum(days[1])
    for obs in (
            ReportTriangle(PoissonError(), drifting),
            RightTruncate(NegativeBinomialError(), drifting),
        )
        prior = as_turing_model(obs, missing, Y)
        posterior = as_turing_model(obs, prior().y_t, Y)
        @test isfinite(logjoint(posterior, rand(posterior)))
    end

    # The triangle is sized by the delay's longest delay.
    sim = as_turing_model(ReportTriangle(PoissonError(), steady), missing, Y)
    @test size(sim().y_t.counts) == (n, 7)
end

@testitem "ReportTriangle rejects a delay without a longest delay" begin
    using ComposableTuringIDModels
    using ComposableTimeSeries: RandomWalk

    @test_throws "longest delay" ReportTriangle(
        PoissonError(), LatentSeries(RandomWalk())
    )
end

@testitem "modifiers of one series refuse strata by name" begin
    using ComposableTuringIDModels, DynamicPPL
    Y = fill(10.0, 2, 5)
    for obs in (
            Ascertainment(PoissonError(), FixedIntercept(-1.0)),
            RightTruncate(PoissonError(), [0.5, 1.0]),
        )
        name = nameof(typeof(obs))
        @test_throws "SplitObservations($name(...))" as_turing_model(
            obs, fill(3, 2, 5), Y
        )()
        split = as_turing_model(SplitObservations(obs), fill(3, 2, 5), Y)
        @test isfinite(logjoint(split, (;)))
    end
end

@testitem "a delay given day by day says how many PMFs it needs" begin
    using ComposableTuringIDModels, Distributions
    flat = DirectInfections(;
        Z = FixedIntercept(0.0), initialisation = Dirac(3.0)
    )
    model(n) = IDModel(flat, LatentDelay(PoissonError(), fill([0.5, 0.5], n)))
    @test_throws "10 are needed but 9 were given" as_turing_model(
        model(9), fill(3, 9)
    )()
    @test as_turing_model(model(10), fill(3, 9))().expected_y_t ≈
        fill(exp(3), 9)
end

@testitem "Aggregate reports a binomial" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL
    # Weekly tests positive, from the mean of the daily probabilities.
    p = collect(range(0.1, 0.4; length = 14))
    obs = ComposableTuringIDModels.Aggregate(
        TransformObservationModel(BinomialError(), x -> x ./ 7),
        [0, 0, 0, 0, 0, 0, 7]
    )
    y, N = [zeros(Int, 6); 30; zeros(Int, 6); 60], fill(200, 14)
    expected = sum(
        logpdf(Binomial(200, sum(p[days]) / 7), k)
            for (days, k) in ((1:7, 30), (8:14, 60))
    )
    @test loglikelihood(as_turing_model(obs, (; y, N), p), (;)) ≈ expected
    @test loglikelihood(as_turing_model(obs, (; y, N = 200), p), (;)) ≈
        expected
    sim = as_turing_model(obs, (; y = missing, N), p)()
    @test all(iszero, sim.y_t[setdiff(1:14, (7, 14))])
end

@testitem "Aggregate refuses to sum probabilities" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Aggregate
    weekly = [0, 0, 0, 0, 0, 0, 7]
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

@testitem "a model with an estimated reporting delay has an inferred log density" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: LogDensityFunction
    using LogDensityProblems: dimension, logdensity

    spread = truncated(Normal(0.4, 0.2), 0, Inf)
    steady = UncertainDelay(
        LogNormal, [Normal(1.0, 0.3), spread]; max_delay = 6
    )
    drifting = UncertainDelay(
        LogNormal, [LatentSeries(RandomWalk()), spread]; max_delay = 6
    )
    infections = Renewal(;
        generation_time = [0.2, 0.3, 0.5], rt = LatentSeries(RandomWalk())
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
            simulated = as_turing_model(IDModel(infections, obs), missing, 10)()
            f = LogDensityFunction(
                as_turing_model(
                    IDModel(infections, obs), simulated.generated_y_t, 10
                )
            )
            @test only(
                Base.return_types(
                    logdensity, typeof.((f, zeros(dimension(f))))
                )
            ) == Float64
        end
    end
end

@testitem "the parameters of an estimated delay are drawn by name" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL
    using ComposableTimeSeries: RandomWalk

    meanlog, sdlog = Normal(1.0, 0.3), truncated(Normal(0.4, 0.2), 0, Inf)
    delay = UncertainDelay(LogNormal, [meanlog, sdlog]; max_delay = 6)
    Y, y = collect(20.0:39.0), fill(25, 14)
    names(model) = Set(string.(keys(rand(model))))

    # The joint density is the priors' plus that of the delayed series.
    model = as_turing_model(LatentDelay(PoissonError(), delay), y, Y)
    at = Dict(@varname(delay.param1) => 0.9, @varname(delay.param2) => 0.5)
    masses = ComposableTuringIDModels.CR.delay_masses(LogNormal(0.9, 0.5), 7)
    delayed = [sum(masses[k + 1] * Y[t - k] for k in 0:6) for t in 7:20]
    @test names(model) == Set(["delay.param1", "delay.param2"])
    @test logjoint(model, at) ≈ logpdf(meanlog, 0.9) + logpdf(sdlog, 0.5) +
        sum(logpdf.(Poisson.(delayed), y))

    # A parameter that changes over time leaves the other's name alone.
    drifting = UncertainDelay(
        LogNormal, [LatentSeries(RandomWalk()), sdlog]; max_delay = 6
    )
    @test "delay.param2" in names(
        as_turing_model(LatentDelay(PoissonError(), drifting), y, Y)
    )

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
    @test names(as_turing_model(named, fill(25, 8), Y)) == Set(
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
