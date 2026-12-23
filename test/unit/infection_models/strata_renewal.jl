# Tests for a stratified `Renewal`: one recursion per stratum sharing a
# window contract with the single-series case, per-stratum generation
# intervals, and the three modifiers that widen to a strata axis
# (`SusceptibleDepletion`'s pool, `ImportedCases`' exogenous rate,
# `InfectionNoise`' per-stratum draws).

@testitem "the uncoupled path is unchanged by adding a strata axis" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal, Stratify
    using ComposableTimeSeries: RandomWalk
    # The single most important guarantee in this file: a one-stratum
    # `Dims{2}` shape must reproduce a plain `Int`-shaped series exactly, so a
    # `Stratify`-driven model with no strata gain never changes existing
    # behaviour.
    gen_int = [0.2, 0.3, 0.5]
    single = Renewal(;
        generation_time = gen_int, rt = LatentSeries(RandomWalk()),
        initialisation = Normal()
    )
    strat = Renewal(;
        generation_time = gen_int,
        rt = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
        initialisation = Normal()
    )
    n = 20

    Random.seed!(42)
    I_single = as_turing_model(single, n)().I_t
    Random.seed!(42)
    I_strat = as_turing_model(strat, (1, n))().I_t

    @test size(I_strat) == (1, n)
    @test vec(I_strat) ≈ I_single
end

@testitem "a stratified renewal runs one recursion per stratum" begin
    using ComposableTuringIDModels, Distributions, Random, Statistics
    using ComposableTuringIDModels: Renewal, Stratify, Hierarchy, IID
    using ComposableTimeSeries: RandomWalk
    Random.seed!(702)
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 3, 30
    # A vector-valued (IID) initialisation gives each stratum its own seed;
    # a bare Distribution would instead broadcast one shared seed.
    model = Renewal(;
        generation_time = gen_int,
        rt = Stratify(LatentSeries(RandomWalk()), Hierarchy()),
        initialisation = IID(Normal(log(20.0), 1.0))
    )
    out = as_turing_model(model, (n_strata, n_time))()

    @test size(out.I_t) == (n_strata, n_time)
    # Per-stratum seeds differ.
    @test length(unique(round.(out.I_t[:, 1]; digits = 8))) == n_strata
    # Strata diverge dynamically rather than staying proportional: the ratio
    # between two strata's rows is not constant over time.
    ratio = out.I_t[1, :] ./ out.I_t[2, :]
    @test std(ratio) / abs(mean(ratio)) > 0.01
end

@testitem "a strata x lags interval convolves each stratum on its own" begin
    using ComposableTuringIDModels: renewal_recurrence
    using LinearAlgebra: I
    G = [0.1 0.3 0.6; 0.6 0.3 0.1]   # 2 strata, lag 1 first
    # Identical seed values in both rows: any divergence is down to the
    # per-stratum generation interval alone.
    window0 = [1.0 2.0 3.0; 1.0 2.0 3.0]
    I_t = renewal_recurrence(G, I, ())(fill(1.5, 2, 10); history = window0)
    @test size(I_t) == (2, 10)
    @test I_t[1, :] != I_t[2, :]
    # Each row is the single-series renewal with that stratum's interval.
    for k in 1:2
        row = renewal_recurrence(G[k, :], I, ())(
            fill(1.5, 10); history = window0[k, :]
        )
        @test I_t[k, :] ≈ row
    end
end

@testitem "a Hierarchy-parameterised UncertainDelay pools across strata" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Hierarchy, Renewal, Stratify, IID
    using ComposableTimeSeries: RandomWalk
    Random.seed!(708)
    gen = UncertainDelay(
        LogNormal,
        [Hierarchy(), truncated(Normal(0.3, 0.05), 0, Inf)]; max_delay = 10
    )
    model = Renewal(;
        generation_time = gen,
        rt = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
        initialisation = IID(Normal(log(20.0), 0.3))
    )
    n_strata, n_time = 3, 15
    out = as_turing_model(model, (n_strata, n_time))()
    @test size(out.I_t) == (n_strata, n_time)
    @test all(isfinite, out.I_t)
    @test all(>=(0), out.I_t)
end

@testitem "a constant-parameter UncertainDelay is shared by every stratum" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal, Stratify, IID
    using ComposableTimeSeries: RandomWalk
    Random.seed!(709)
    gen = UncertainDelay(
        LogNormal,
        [Normal(1.5, 0.2), truncated(Normal(0.3, 0.05), 0, Inf)]; max_delay = 10
    )
    model = Renewal(;
        generation_time = gen,
        rt = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
        initialisation = IID(Normal(log(20.0), 0.3))
    )
    n_strata, n_time = 3, 15
    out = as_turing_model(model, (n_strata, n_time))()
    @test size(out.I_t) == (n_strata, n_time)
    @test all(isfinite, out.I_t)
end

@testitem "SusceptibleDepletion, scalar pop_size: one pool, all strata" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: renewal_recurrence, SusceptibleDepletion
    using LinearAlgebra: I
    g = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 10
    window = 5.0 .* exp.(0.1 .* [-2 -1 0; -2 -1 0])
    dep = as_turing_model(SusceptibleDepletion(1000.0), (n_strata, n_time))()
    Rt = fill(1.6, n_strata, n_time)
    I_t = renewal_recurrence(g, I, (dep,))(Rt; history = window)
    plain = renewal_recurrence(g, I, ())(Rt; history = window)
    @test size(I_t) == (n_strata, n_time)
    @test all(I_t .<= plain .+ 1.0e-8)
    # The scalar pool is a separate, equal-sized copy per stratum, so each row
    # is the single-series depleting renewal.
    single = as_turing_model(SusceptibleDepletion(1000.0), n_time)()
    row = renewal_recurrence(g, I, (single,))(Rt[1, :]; history = window[1, :])
    @test I_t[1, :] ≈ row
    @test I_t[2, :] ≈ row
end

@testitem "SusceptibleDepletion, per-stratum pop_size: separate pools" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: renewal_recurrence, SusceptibleDepletion
    using LinearAlgebra: I
    g = [0.2, 0.3, 0.5]
    pop = [200.0, 20_000.0]
    shape = (2, 20)
    window = 5.0 .* exp.(0.2 .* [-2 -1 0; -2 -1 0])
    dep = as_turing_model(SusceptibleDepletion(pop), shape)()
    Rt = fill(1.6, shape)
    I_t = renewal_recurrence(g, I, (dep,))(Rt; history = window)
    plain = renewal_recurrence(g, I, ())(Rt; history = window)
    @test all(I_t .<= plain .+ 1.0e-8)
    # The small pool depletes harder: it ends further below the unconstrained
    # path than the (barely touched) large pool.
    rel_small = I_t[1, end] / plain[1, end]
    rel_large = I_t[2, end] / plain[2, end]
    @test rel_small < rel_large

    @test_throws DimensionMismatch as_turing_model(
        SusceptibleDepletion([1.0, 2.0, 3.0]), shape
    )()
    @test_throws ArgumentError as_turing_model(SusceptibleDepletion(pop), 20)()
end

@testitem "_seed rejects a mismatched per-stratum initialisation" begin
    using ComposableTuringIDModels: _seed
    # A vector `initialisation` must draw one seed per stratum; a length that
    # disagrees with the stratum count is a build-time mistake, not silently
    # broadcast or truncated.
    @test_throws DimensionMismatch _seed([1.0, 2.0, 3.0], (2, 10))
end

@testitem "SusceptibleDepletion and ImportedCases together: order matters" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Stratify, Renewal
    Random.seed!(712)
    # Each modifier is tested alone at `Dims{2}`, and the two are tested
    # together at single-series (imported_cases.jl), but never both together
    # on a stratified renewal. Their order decides whether the imports are
    # scaled by the susceptible fraction (depletion first) or added on top
    # of it untouched (imports first), so the two orderings must differ.
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 20
    rt = Stratify(FixedIntercept(log(1.2)), FixedIntercept(0.0))
    seeds = [Dirac(log(5.0)), Dirac(log(5.0))]
    pop = [200.0, 200.0]
    rate = Stratify(FixedIntercept(log(0.5)), FixedIntercept(0.0))

    deplete_then_import = Renewal(
        gen_int, SusceptibleDepletion(pop),
        ImportedCases(rate); rt = rt, initialisation = seeds
    )
    import_then_deplete = Renewal(
        gen_int, ImportedCases(rate),
        SusceptibleDepletion(pop); rt = rt, initialisation = seeds
    )

    Random.seed!(99)
    I_deplete_first = as_turing_model(
        deplete_then_import, (n_strata, n_time)
    )().I_t
    Random.seed!(99)
    I_import_first = as_turing_model(
        import_then_deplete, (n_strata, n_time)
    )().I_t

    @test size(I_deplete_first) == (n_strata, n_time)
    @test all(isfinite, I_deplete_first)
    @test all(isfinite, I_import_first)
    @test I_deplete_first != I_import_first
end

@testitem "ImportedCases with a Stratify rate: one stream per stratum" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Stratify, Renewal, Hierarchy
    Random.seed!(711)
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 25
    rt = Stratify(FixedIntercept(log(1.0)), FixedIntercept(0.0))
    seeds = [Dirac(log(1.0)), Dirac(log(1.0))]

    plain = Renewal(gen_int; rt = rt, initialisation = seeds)
    rate = Stratify(FixedIntercept(log(0.5)), Hierarchy(; mean = Dirac(0.0)))
    imported = Renewal(
        gen_int, ImportedCases(rate); rt = rt,
        initialisation = seeds
    )

    I_plain = as_turing_model(plain, (n_strata, n_time))().I_t
    I_imported = as_turing_model(imported, (n_strata, n_time))().I_t

    @test size(I_imported) == (n_strata, n_time)
    # The importation rate is strictly positive (its `exp` transformation),
    # so it lifts every stratum's incidence at every step.
    @test all(I_imported .>= I_plain .- 1.0e-8)
    @test all(I_imported[:, end] .> I_plain[:, end])
end

@testitem "InfectionNoise on a stratified renewal, expectation before the draw" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal, Replicate
    using DynamicPPL: DynamicPPL

    # Noise on a stratified renewal, with `SusceptibleDepletion` before it, so
    # the recorded expectation is the depleted incidence rather than the bare
    # force of infection.
    gen_int = [0.2, 0.3, 0.5]
    pop = [800.0, 1200.0]
    log_R = log(1.4)
    n_strata, n_time = 2, 12
    model = Renewal(
        gen_int, SusceptibleDepletion(pop), InfectionNoise();
        rt = Replicate(FixedIntercept(log_R); n_strata),
        initialisation = Normal(log(100.0), 0.0)
    )
    out = as_turing_model(
        RecordExpectedInfections(model), (n_strata, n_time)
    )(Xoshiro(11))

    @test size(out.I_t) == (n_strata, n_time)
    @test size(out.exp_I_t) == (n_strata, n_time)
    @test size(out.I_seed) == (n_strata, length(gen_int))
    @test all(isfinite, out.I_t)

    # The draws are one vector, with every stratum of a step together.
    names = string.(
        keys(
            DynamicPPL.VarInfo(
                as_turing_model(model, (n_strata, n_time))
            )
        )
    )
    @test "modifier_2.I_raw.ϵ_t" in names

    # The reference recurrence, one per stratum because nothing couples them.
    # Bound in a function so the loop cannot shadow these into new locals.
    function reference(seed, I_t, gen_int, pop, R)
        strata, times = size(I_t)
        fois = zeros(strata, times)
        expectations = zeros(strata, times)
        for g in 1:strata
            window = collect(seed[g, :])
            S = pop[g]
            for t in 1:times
                foi = R * (
                    gen_int[1] * window[3] + gen_int[2] * window[2] +
                        gen_int[3] * window[1]
                )
                depleted = max(S / pop[g], 1.0e-6) * foi
                fois[g, t] = foi
                expectations[g, t] = depleted
                S -= depleted
                window = [window[2], window[3], I_t[g, t]]
            end
        end
        return fois, expectations
    end
    fois, expectations = reference(
        out.I_seed, out.I_t, gen_int, pop, exp(log_R)
    )

    @test out.exp_I_t ≈ expectations
    # Post-depletion and pre-noise, so neither the committed draw nor the
    # force of infection the depletion modifier received.
    @test !isapprox(out.exp_I_t, out.I_t)
    @test !isapprox(out.exp_I_t, fois)
end

@testitem "stratified infection noise draws once per stratum" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal, Replicate

    # Two strata identical in every input, so the deterministic half of the
    # step matches exactly and only the noise can separate them.
    # A draw broadcast from one standard normal, rather than read per stratum,
    # would leave the two rows equal and is the quiet way this breaks.
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 15
    twin = Renewal(
        gen_int, SusceptibleDepletion([1000.0, 1000.0]), InfectionNoise();
        rt = Replicate(FixedIntercept(log(1.3)); n_strata),
        initialisation = Normal(log(50.0), 0.0)
    )
    out = as_turing_model(
        RecordExpectedInfections(twin), (n_strata, n_time)
    )(Xoshiro(3))

    # The first step has no drawn history behind it, so its expectation is
    # the same in both strata whatever the noise does.
    @test out.exp_I_t[1, 1] ≈ out.exp_I_t[2, 1]
    @test out.I_t[1, 1] != out.I_t[2, 1]
    @test all(out.I_t[1, :] .!= out.I_t[2, :])
end

@testitem "a shared ImportedCases rate lifts every stratum" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Replicate, Renewal

    # A bare `Distribution` rate is one constant shared across strata, which
    # the scan adds to a vector of incidences. The addition is broadcast, so a
    # scalar rate reaches a stratified renewal rather than raising a
    # `MethodError`.
    # Everything here is deterministic, so the two runs differ only by the
    # rate.
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 20
    rt = Replicate(FixedIntercept(log(1.0)); n_strata)
    seeds = Normal(log(1.0), 0.0)
    rate = 0.5

    plain = Renewal(gen_int; rt = rt, initialisation = seeds)
    shared = Renewal(
        gen_int, ImportedCases(Dirac(log(rate)));
        rt = rt, initialisation = seeds
    )

    I_plain = as_turing_model(plain, (n_strata, n_time))(Xoshiro(5)).I_t
    I_shared = as_turing_model(shared, (n_strata, n_time))(Xoshiro(5)).I_t

    @test size(I_shared) == (n_strata, n_time)
    @test all(I_shared .> I_plain)
    # The first step has no imported history behind it, so the whole lift is
    # the rate itself, the same in each stratum.
    @test I_shared[1, 1] - I_plain[1, 1] ≈ rate
    @test I_shared[2, 1] - I_plain[2, 1] ≈ rate
end

@testitem "each stratum has its own infection noise, fitted and forecast" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL
    using ComposableTuringIDModels: Renewal, Replicate, forecast
    using LogDensityProblems: dimension, logdensity
    using Random: Xoshiro
    using Turing: Prior, sample

    # With one lag, no growth and no overdispersion each step is a log-normal
    # around the last one, so the path follows from the draws by hand.
    renewal = Renewal(
        [1.0], InfectionNoise(; overdispersion = 0.0, cv_cap = Inf);
        rt = Replicate(FixedIntercept(0.0), 2),
        initialisation = FixedIntercept(log(100.0))
    )
    z = [0.5 -1.0 0.3 0.0; -0.4 0.8 1.2 -2.0]
    by_hand = map(1:2) do g
        level = 100.0
        map(1:4) do t
            spread = sqrt(log(1 + 1 / level))
            level *= exp(spread * z[g, t] - spread^2 / 2)
        end
    end
    draws = Dict(@varname(modifier_1.I_raw.ϵ_t) => vec(z))
    I_t = fix(as_turing_model(renewal, (2, 4)), draws)().I_t
    @test I_t ≈ permutedims(stack(by_hand))

    model = IDModel(renewal, SplitObservations(PoissonError()))
    y = fill(100, 2, 6)
    posterior = as_turing_model(model, y)
    f = LogDensityFunction(posterior)
    @test isfinite(@inferred logdensity(f, zeros(dimension(f))))

    # A longer series keeps the fitted infections of every stratum.
    chain = sample(Xoshiro(1), posterior, Prior(), 3; progress = false)
    fc = forecast(Xoshiro(2), model, y, chain, 3)
    infections(chain, n) = first(
        returned(as_turing_model(renewal, (2, n)), chain)
    ).I_t
    @test infections(fc, 9)[:, 1:6] ≈ infections(chain, 6)
end
