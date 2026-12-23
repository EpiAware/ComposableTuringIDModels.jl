# `StochasticRenewal`: a renewal whose infections are parameters, drawn around
# what the renewal expects.

@testsnippet Stochastic begin
    g = [0.2, 0.3, 0.5]
    # The infections of a noisy renewal at a fixed R_t from a fixed level.
    fixed(R, level) = (;
        rt = FixedIntercept(log(R)), initialisation = Dirac(log(level)),
    )
    path(model, n, seed) = as_turing_model(model, n)(Xoshiro(seed)).I_t
end

@testitem "StochasticRenewal draws each day's infections" setup = [Common, Stochastic] begin
    model = StochasticRenewal(g; fixed(1.0, 500.0)...)
    built = as_turing_model(model, 12)
    @test filter(startswith("I_t"), variables(built)) ==
        ["I_t[$t]" for t in 1:12]
    @test DebugUtils.check_model(built; error_on_failure = false)
    I_t = path(model, 12, 1)
    @test all(x -> isfinite(x) && x > 0, I_t)
    @test !isapprox(I_t, path(model, 12, 2))

    # With many infections the noise is small, so they follow the renewal.
    large, quiet = fixed(1.2, 1.0e5), InfectionNoise(; overdispersion = 0.0)
    noisy = StochasticRenewal(g; noise = quiet, large...)
    average = mean(path(noisy, 10, seed) for seed in 1:60)
    expected = path(Renewal(g; large...), 10, 1)
    @test all(isapprox.(average, expected; rtol = 0.05))

    # It runs one series.
    strata = StochasticRenewal(g; rt = Stratify(walk(), Hierarchy()))
    @test_throws ErrorException as_turing_model(strata, (3, 10))
end

@testitem "noise is drawn around infections that a modifier has changed" setup = [Common, Stochastic] begin
    pool = SusceptibleDepletion(2000.0)
    growing = fixed(2.0, 50.0)
    for (free, bounded) in (
            (
                StochasticRenewal(g; growing...),
                StochasticRenewal(g, pool; growing...),
            ),
            (
                Renewal(g, InfectionNoise(); growing...),
                Renewal(g, pool, InfectionNoise(); growing...),
            ),
        )
        @test path(bounded, 20, 4)[end] < path(free, 20, 4)[end]
        @test all(>(0), path(bounded, 20, 4))
    end
end

@testitem "the steps of the centred loop make the recurrence" setup = [Common] begin
    using ComposableTuringIDModels: _commit_step, renewal_recurrence
    using LinearAlgebra: I
    import ComposableRecurrences as CR

    # Keeping what each step proposes gives the whole run.
    g, Rt = [0.2, 0.3, 0.5], [1.4, 1.3, 1.2, 1.1]
    seed = CR.exponential_history(10.0, 0.1, length(g))
    for modifiers in ((), (CR.Depletion(1000.0, CR.Floor()),))
        r = renewal_recurrence(g, I, modifiers)
        state = r(; history = seed, stop = 0, record = CR.Resume()).state
        steps = map(eachindex(Rt)) do t
            out = CR.advance!(r, state, Rt; stop = t)
            new = only(out.y)
            t < length(Rt) && (state = _commit_step(out.state, new, length(g)))
            new
        end
        @test steps ≈ r(Rt; history = seed)
    end
end

@testitem "both renewal models name their variables alike" setup = [Common, Stochastic] begin
    # A prefix added to the setup they share would rename every chain, and
    # nothing else would fail.
    interval = UncertainDelay(
        LogNormal, [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)];
        max_delay = 14
    )
    seeding = SeedingPath(walk(; init = Normal(log(50), 0.5)))
    walked = ["init", "std", "ϵ_t"]
    noise = InfectionNoise(; overdispersion = Exponential(0.1))
    imports = ImportedCases(Normal(-1, 0.5))
    strata = Stratify(walk(), Hierarchy())
    n = 12
    drawn = ["I_t[$t]" for t in 1:n]
    names(model, n) = string.(keys(VarInfo(as_turing_model(model, n))))
    for (changes, setup) in (
            ((;), ["init_incidence"]),
            ((; initialisation = seeding), "init_incidence." .* walked),
            (
                (; generation_time = interval),
                [
                    "generation_time.param1", "generation_time.param2",
                    "init_incidence",
                ],
            ),
            (
                (; modifiers = imports),
                ["init_incidence", "modifier_1.import_rates"],
            ),
        )
        slots = (;
            generation_time = g, rt = walk(), initialisation = Normal(),
            changes...,
        )
        @test names(Renewal(; slots...), n) == [walked; setup]
        @test names(StochasticRenewal(; slots...), n) == [walked; setup; drawn]
        # An overdispersion with a prior comes between the two.
        @test names(StochasticRenewal(; slots..., noise), n) ==
            [walked; setup; "ξ"; drawn]
    end
    @test names(renewal(; rt = strata), (3, n)) == [
        walked; "across.mean"; "across.group_effects.ϵ_t"; "init_incidence"
    ]
    # In a `Renewal` the noise is a modifier, with a standard normal a day.
    @test names(renewal(; modifiers = InfectionNoise()), n) ==
        [walked; "init_incidence"; "modifier_1.I_raw.ϵ_t"]
    @test "modifier_1.ξ" in names(renewal(; modifiers = noise), n)
end

@testitem "renewals with noise score and differentiate" setup = [Common, LogDensities, Stochastic] begin
    using ForwardDiff: gradient

    n = 10
    y = fill(5, n)
    for model in (
            StochasticRenewal(g; rt = walk(), initialisation = Normal()),
            renewal(; modifiers = InfectionNoise()),
        )
        density, x = log_density(
            as_turing_model(IDModel(model, NegativeBinomialError()), y, n)
        )
        # The noise of each day is a dimension beside those of the setup.
        @test length(x) > 2n
        @test isfinite(LDP.logdensity(density, x))
        gradients = gradient(v -> LDP.logdensity(density, v), x)
        @test all(isfinite, gradients)
        @test !any(iszero, gradients)
    end
end
