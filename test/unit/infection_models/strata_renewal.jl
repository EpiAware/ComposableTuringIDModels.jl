# A `Renewal` over several strata: one recursion each, sharing the window and
# the modifiers of a single series.

@testsnippet Strata begin
    using ComposableTuringIDModels: renewal_recurrence
    using LinearAlgebra: I

    g = [0.2, 0.3, 0.5]
    # Strata with the same fixed R_t, from fixed levels.
    fixed(R, levels) = (;
        rt = Replicate(FixedIntercept(log(R)); n_strata = 2),
        initialisation = [Dirac(log(float(level))) for level in levels],
    )
    run(modifiers...; R = 1.0, levels = (1, 1), n = 20) = simulate(
        Renewal(g, modifiers...; fixed(R, levels)...), (2, n)
    ).I_t
end

@testitem "each stratum runs its own recursion" setup = [Common, Strata] begin
    # One stratum is the single series.
    path(rt, n) = as_turing_model(renewal(; rt), n)(Xoshiro(42)).I_t
    single = path(walk(), 20)
    @test path(Stratify(walk(), FixedIntercept(0.0)), (1, 20)) ≈ single'

    # Levels and growth of their own.
    model = renewal(;
        rt = Stratify(walk(), Hierarchy()),
        initialisation = IID(Normal(log(20.0), 1.0))
    )
    I_t = as_turing_model(model, (3, 30))(Xoshiro(702)).I_t
    @test size(I_t) == (3, 30)
    @test allunique(I_t[:, 1])
    ratio = I_t[1, :] ./ I_t[2, :]
    @test std(ratio) / mean(ratio) > 0.01
    @test_throws DimensionMismatch C._seed([1.0, 2.0, 3.0], (2, 10))

    # And a generation interval, here for strata alike in all else.
    intervals = [0.1 0.3 0.6; 0.6 0.3 0.1]
    window, Rt = [1.0 2.0 3.0; 1.0 2.0 3.0], fill(1.5, 2, 10)
    both = renewal_recurrence(intervals, I, ())(Rt; history = window)
    for s in 1:2
        alone = renewal_recurrence(intervals[s, :], I, ())
        @test both[s, :] ≈ alone(Rt[s, :]; history = window[s, :])
    end
end

@testitem "strata share an estimated interval or pool their own" setup = [Common, Strata] begin
    for meanlog in (Normal(1.5, 0.2), Hierarchy())
        interval = UncertainDelay(
            LogNormal, [meanlog, truncated(Normal(0.3, 0.05), 0, Inf)];
            max_delay = 10
        )
        model = renewal(;
            generation_time = interval,
            rt = Stratify(walk(), FixedIntercept(0.0)),
            initialisation = IID(Normal(log(20.0), 0.3))
        )
        I_t = as_turing_model(model, (3, 15))(Xoshiro(708)).I_t
        @test size(I_t) == (3, 15)
        @test all(x -> isfinite(x) && x >= 0, I_t)
    end
end

@testitem "each stratum has a pool of susceptibles" setup = [Common, Strata] begin
    # One number is the size of every pool.
    @test run(SusceptibleDepletion(200.0); R = 1.6) ≈
        run(SusceptibleDepletion([200.0, 200.0]); R = 1.6)
    # A smaller pool holds its stratum back more.
    share = run(SusceptibleDepletion([200.0, 20_000.0]); R = 1.6) ./
        run(; R = 1.6)
    @test all(<=(1 + 1.0e-8), share)
    @test share[1, end] < share[2, end]
    # Neither depends on the other.
    alone = simulate(
        Renewal(
            g, SusceptibleDepletion(200.0);
            rt = FixedIntercept(log(1.6)), initialisation = Dirac(0.0)
        ), 20
    ).I_t
    @test run(SusceptibleDepletion([200.0, 20_000.0]); R = 1.6)[1, :] ≈ alone

    @test_throws DimensionMismatch run(SusceptibleDepletion([1.0, 2.0, 3.0]))
    @test_throws ArgumentError simulate(SusceptibleDepletion([1.0, 2.0]), 20)
end

@testitem "imported cases are shared by the strata or their own" setup = [Common, Strata] begin
    half, level = FixedIntercept(log(0.5)), FixedIntercept(0.0)
    shared = run(ImportedCases(Dirac(log(0.5)))) .- run()
    # The first day has no imports behind it, so the rise is the rate.
    @test shared[:, 1] ≈ [0.5, 0.5]
    @test all(>(0), shared)
    @test run(ImportedCases(Stratify(half, level))) .- run() ≈ shared
    own = run(ImportedCases(Stratify(half, Hierarchy()))) .- run()
    @test all(>(0), own)
    @test own[1, 1] != own[2, 1]

    # Imports after the depletion are not scaled by it.
    pool = SusceptibleDepletion([200.0, 200.0])
    imports = ImportedCases(Dirac(log(0.5)))
    after = run(pool, imports; R = 1.2, levels = (5, 5))
    before = run(imports, pool; R = 1.2, levels = (5, 5))
    @test all(after[:, end] .> before[:, end])
end

@testitem "noise in a stratified renewal follows the depletion" setup = [Common, Strata] begin
    pop, R, n = [800.0, 1200.0], 1.4, 12
    noisy(pop) = RecordExpectedInfections(
        Renewal(
            g, SusceptibleDepletion(pop), InfectionNoise();
            fixed(R, (100, 100))...
        )
    )
    model = as_turing_model(noisy(pop), (2, n))
    # The draws are one vector, with every stratum of a step together.
    @test "modifier_2.I_raw.ϵ_t" in variables(model)
    out = model(Xoshiro(11))
    @test size(out.I_t) == size(out.exp_I_t) == (2, n)
    @test size(out.I_seed) == (2, 3)

    # The recorded expectation is after the depletion and before the noise,
    # which the next days build on.
    function expected(s)
        past, S = [out.I_seed[s, :]; out.I_t[s, :]], pop[s]
        return map(1:n) do t
            force = R * sum(g[l] * past[3 + t - l] for l in 1:3)
            depleted = max(S / pop[s], 1.0e-6) * force
            S -= depleted
            depleted
        end
    end
    @test out.exp_I_t ≈ stack(expected.(1:2); dims = 1)
    @test !isapprox(out.exp_I_t, out.I_t)

    # Strata alike in all else are told apart by the noise alone.
    twin = as_turing_model(noisy([1000.0, 1000.0]), (2, n))(Xoshiro(3))
    @test twin.exp_I_t[1, 1] ≈ twin.exp_I_t[2, 1]
    @test all(twin.I_t[1, :] .!= twin.I_t[2, :])
end

@testitem "each stratum has its own infection noise, fitted and forecast" setup = [Common, LogDensities] begin
    using Turing: Prior, sample

    # With one lag, no growth and no overdispersion each step is a log-normal
    # around the last one, so the path follows from the draws by hand.
    noisy = Renewal(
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
    I_t = fix(as_turing_model(noisy, (2, 4)), draws)().I_t
    @test I_t ≈ permutedims(stack(by_hand))

    model = IDModel(noisy, SplitObservations(PoissonError()))
    y = fill(100, 2, 6)
    posterior = as_turing_model(model, y)
    density, x = log_density(posterior)
    @test isfinite(@inferred LDP.logdensity(density, x))

    # A longer series keeps the fitted infections of every stratum.
    chain = sample(Xoshiro(1), posterior, Prior(), 3; progress = false)
    fc = forecast(Xoshiro(2), model, y, chain, 3)
    infections(chain, n) = first(
        returned(as_turing_model(noisy, (2, n)), chain)
    ).I_t
    @test infections(fc, 9)[:, 1:6] ≈ infections(chain, 6)
end
