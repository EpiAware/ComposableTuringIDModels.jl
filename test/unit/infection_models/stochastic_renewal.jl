# `StochasticRenewal`: a renewal whose infections are parameters, drawn around
# what the renewal expects.

@testsnippet Stochastic begin
    g = [0.2, 0.3, 0.5]
    # The infections of a noisy renewal at a fixed R_t from a fixed level.
    fixed(R, level) = (;
        rt = FixedIntercept(log(R)), initialisation = Dirac(log(level)),
    )
    path(model, n, seed) = as_turing_model(model, n)(Xoshiro(seed)).I_t

    # The infections and the expectations that a series of draws makes, a day
    # at a time, in a population of `N` with `imported` more each day.
    # `same_day` infections happen on the day of the one that led to them, and
    # `arrived` are added before the noise.
    function by_hand(
            seed, drawn; R = 3.0, N = Inf, imported = 0.0, g = g,
            same_day = 0.0, arrived = 0.0
        )
        past, S = copy(seed), N
        days = map(drawn) do x
            earlier = sum(g[l] * past[end + 1 - l] for l in eachindex(g))
            expected = (R * earlier + arrived) / (1 - R * same_day)
            infected = isinf(N) ? x : S * (1 - exp(-x / N))
            S -= infected
            push!(past, infected + imported)
            (; expected, infected = infected + imported)
        end
        return getfield.(days, :expected), getfield.(days, :infected), S
    end
end

@testitem "StochasticRenewal draws each day's infections" setup = [Common, Stochastic] begin
    model = StochasticRenewal(g; fixed(1.0, 500.0)...)
    built = as_turing_model(model, 12)
    @test filter(contains("I_t"), variables(built)) == ["drawn_I_t"]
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

@testitem "a pool bounds a noisy renewal" setup = [Common, Stochastic] begin
    pool = SusceptibleDepletion(2000.0)
    growing = fixed(2.0, 50.0)
    for (free, bounded) in (
            (
                StochasticRenewal(g; growing...),
                StochasticRenewal(g, pool; growing...),
            ),
            (
                Renewal(g, InfectionNoise(); growing...),
                Renewal(g, InfectionNoise(), pool; growing...),
            ),
        )
        @test path(bounded, 20, 4)[end] < path(free, 20, 4)[end]
        @test all(>(0), path(bounded, 20, 4))
    end
end

@testitem "infections drawn with noise leave the pool" setup = [Common, Stochastic] begin
    import ComposableRecurrences as CR

    # Large noise in a small population, most of which is infected.
    N, R, n = 400.0, 3.0, 30
    noise = InfectionNoise(; overdispersion = 0.5)
    pool, imports = SusceptibleDepletion(N), ImportedCases(Normal(0.0, 0.1))
    level = fixed(R, 20.0)
    recorded(model) = as_turing_model(RecordExpectedInfections(model), n)

    model = recorded(StochasticRenewal(g, pool; noise, level...))
    values = rand(Xoshiro(1), model)
    drawn = values[@varname(drawn_I_t)]
    out = fix(model, values)()
    expected, infected, left = by_hand(out.I_seed, drawn; N)
    @test out.I_t ≈ infected
    @test out.exp_I_t ≈ expected
    @test sum(out.I_t) ≈ N - left
    @test sum(drawn) > N > sum(out.I_t) > 0.9N

    # What follows the pool is added to what leaves it.
    model = recorded(StochasticRenewal(g, pool, imports; noise, level...))
    values = rand(Xoshiro(2), model)
    drawn = values[@varname(drawn_I_t)]
    out = fix(model, values)()
    imported = exp(values[@varname(modifier_2.import_rates)])
    expected, infected, _ = by_hand(out.I_seed, drawn; N, imported)
    @test out.I_t ≈ infected
    @test out.exp_I_t ≈ expected

    # The same numbers drawn inside the recurrence make the same infections.
    model = recorded(Renewal(g, noise, pool; level...))
    out = model(Xoshiro(3))
    S = N .- cumsum([0.0; out.I_t[1:(end - 1)]])
    drawn = -N .* log1p.(-out.I_t ./ S)
    expected, infected, _ = by_hand(out.I_seed, drawn; N)
    @test out.I_t ≈ infected
    @test out.exp_I_t ≈ expected
    @test sum(out.I_t) < N
end

@testitem "a noisy renewal scores each day around the ones before" setup = [Common, Stochastic] begin
    using ComposableTuringIDModels: _noise_dist
    using DynamicPPL: logprior

    # By the last day nearly all of the population has been infected.
    N, n, ξ = 400.0, 30, 0.3
    pool, imports = SusceptibleDepletion(N), ImportedCases(Normal(0.0, 0.1))
    seeding = SeedingPath(walk(; init = Normal(log(20), 0.5)))
    level = fixed(3.0, 20.0)
    cases = (
        ((), level, (;)),
        ((pool,), level, (; N)),
        ((pool,), (; level..., initialisation = seeding), (; N)),
        ((pool, imports), level, (; N)),
    )
    for dist in (LogNormal, Gamma, Weibull, Normal),
            (modifiers, start, population) in cases

        dist === Normal && !isempty(modifiers) && continue
        noise = InfectionNoise(; dist, overdispersion = ξ)
        model = as_turing_model(
            StochasticRenewal(g, modifiers...; noise, start...), n
        )
        values = rand(Xoshiro(1), model)
        name = @varname(drawn_I_t)
        drawn = abs.(values[name])
        rest = Dict(k => v for (k, v) in pairs(values) if k != name)
        others = isempty(rest) ? model : fix(model, rest)
        out = fix(others, (; drawn_I_t = drawn))()
        imported = length(modifiers) < 2 ? 0.0 :
            exp(values[@varname(modifier_2.import_rates)])
        expected, infected, left = by_hand(
            out.I_seed, drawn; imported, population...
        )
        @test out.I_t ≈ infected
        isempty(modifiers) || @test 0 < left < 0.05N
        @test logprior(others, (; drawn_I_t = drawn)) ≈
            sum(logpdf.(_noise_dist.(Ref(noise), expected, ξ), drawn))
    end
end

@testitem "noise is drawn around the infections of the same day too" setup = [Common, Stochastic] begin
    using ComposableTuringIDModels: _noise_dist
    using DynamicPPL: logprior

    # A tenth of the infections happen on the day of the one that led to them.
    N, n, ξ, delay = 2000.0, 25, 0.3, Gamma(2, 1.2)
    noise, pool = InfectionNoise(; overdispersion = ξ), SusceptibleDepletion(N)
    level = fixed(2.0, 20.0)
    (; kernel, same_day) = Renewal(; generation_time = delay).generation_time
    @test same_day > 0.05
    # Those who arrive lead to others on the day they do.
    arrivals = ImportedCases(Dirac(log(5.0)))
    for (before, modifiers, population) in (
            ((), (), (;)), ((), (pool,), (; N)),
            ((arrivals,), (pool,), (; N, arrived = 5.0)),
        )
        centred = StochasticRenewal(
            delay, before..., modifiers...; noise, level...
        )
        model = as_turing_model(RecordExpectedInfections(centred), n)
        values = rand(Xoshiro(1), model)
        drawn = values[@varname(drawn_I_t)]
        out = fix(model, values)()
        hand(x) = by_hand(
            out.I_seed, x; R = 2.0, g = kernel, same_day, population...
        )
        expected, infected, _ = hand(drawn)
        @test out.exp_I_t ≈ expected rtol = 1.0e-6
        @test out.I_t ≈ infected rtol = 1.0e-6
        @test logprior(as_turing_model(centred, n), values) ≈
            sum(logpdf.(_noise_dist.(Ref(noise), expected, ξ), drawn)) rtol =
            1.0e-6

        # The noise inside the recurrence makes the same infections.
        out = as_turing_model(
            RecordExpectedInfections(
                Renewal(delay, before..., noise, modifiers...; level...)
            ), n
        )(Xoshiro(3))
        S = N .- cumsum([0.0; out.I_t[1:(end - 1)]])
        drawn = isempty(modifiers) ? out.I_t : -N .* log1p.(-out.I_t ./ S)
        expected, _, _ = hand(drawn)
        @test out.exp_I_t ≈ expected rtol = 1.0e-6
    end
end

@testitem "a forecast continues infections drawn with noise" setup = [Common, Stochastic] begin
    using ComposableTuringIDModels: forecast
    using Turing: Prior, sample

    N, ξ, n, h = 5000.0, 0.3, 10, 5
    noise = InfectionNoise(; overdispersion = ξ, cv_cap = Inf)
    pooled = StochasticRenewal(
        g, SusceptibleDepletion(N); noise, fixed(1.5, 50.0)...
    )
    model = IDModel(pooled, PoissonError())
    y = fill(50, n)
    chain = sample(
        Xoshiro(1), as_turing_model(model, y, n), Prior(), 400;
        progress = false
    )
    ahead = forecast(Xoshiro(2), model, y, chain, h)

    # Each new day is drawn around what the days before it make likely, so
    # what is left after taking that away is a standard normal.
    seed = as_turing_model(pooled, n)().I_seed
    left = map(vec(chain[:drawn_I_t]), vec(ahead[:drawn_I_t])) do fitted, longer
        @test longer[1:n] == fitted
        ι = by_hand(seed, longer; R = 1.5, N)[1][(n + 1):end]
        σ² = @. log1p(inv(ι) + ξ^2)
        @. (log(longer[(n + 1):end]) - log(ι) + σ² / 2) / sqrt(σ²)
    end
    for day in 1:h
        z = getindex.(left, day)
        @test abs(mean(z)) < 0.2
        @test std(z) ≈ 1 rtol = 0.15
    end

    # The longer chain is one of the longer model.
    longer = returned(as_turing_model(model, missing, n + h), ahead)
    fitted = returned(as_turing_model(model, y, n), chain)
    @test first(longer).I_t[1:n] ≈ first(fitted).I_t

    # So it is inside the models that hold others.
    held = CombineInfections(
        [RecordExpectedInfections(pooled), pooled], ["a", "b"]
    )
    parts = IDModel(held, PoissonError())
    y = fill(50, 2, n)
    chain = sample(
        Xoshiro(1), as_turing_model(parts, y, n), Prior(), 3; progress = false
    )
    ahead = forecast(Xoshiro(2), parts, y, chain, h)
    longer = returned(as_turing_model(parts, missing, (2, n + h)), ahead)
    fitted = returned(as_turing_model(parts, y, n), chain)
    @test size(first(longer).I_t) == (2, n + h)
    @test first(longer).I_t[:, 1:n] ≈ first(fitted).I_t
end

@testitem "both forms of noise with a pool have the same spread" setup = [Common, Stochastic] begin
    noise = InfectionNoise(; overdispersion = 0.3)
    pool, level = SusceptibleDepletion(500.0), fixed(2.0, 20.0)
    totals = map(
        (
            StochasticRenewal(g, pool; noise, level...),
            Renewal(g, noise, pool; level...),
        )
    ) do model
        [sum(path(model, 8, seed)) for seed in 1:4000]
    end
    @test mean(totals[1]) ≈ mean(totals[2]) rtol = 0.02
    @test std(totals[1]) ≈ std(totals[2]) rtol = 0.06
end

@testitem "noise that would not add up with a pool is refused" setup = [Common, Stochastic] begin
    import ComposableRecurrences as CR

    noise, pool = InfectionNoise(), SusceptibleDepletion(100.0)
    floored = SusceptibleDepletion(100.0; depletion = CR.Floor())
    negative = InfectionNoise(; dist = Normal)
    raw = CR.Depletion(100.0, CR.Floor())
    for late in (pool, CR.Depletion(100.0))
        @test_throws "noise first" Renewal(g, late, noise)
    end
    for overdrawn in (floored, raw)
        @test_throws "Hazard()" Renewal(g, noise, overdrawn)
        @test_throws "Hazard()" StochasticRenewal(g, overdrawn)
        @test only(Renewal(g, overdrawn).modifiers) === overdrawn
    end
    @test_throws "LogNormal" Renewal(g, negative, pool)
    @test_throws "LogNormal" StochasticRenewal(g, pool; noise = negative)
    accepted = Renewal(g, noise, ImportedCases(Normal()), pool)
    @test length(accepted.modifiers) == 3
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
        max_delay = 14, cutoff = nothing
    )
    seeding = SeedingPath(walk(; init = Normal(log(50), 0.5)))
    walked = ["init", "std", "ϵ_t"]
    noise = InfectionNoise(; overdispersion = Exponential(0.1))
    imports = ImportedCases(Normal(-1, 0.5))
    strata = Stratify(walk(), Hierarchy())
    n = 12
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
        @test names(StochasticRenewal(; slots...), n) ==
            [walked; setup; "drawn_I_t"]
        # An overdispersion with a prior comes between the two.
        @test names(StochasticRenewal(; slots..., noise), n) ==
            [walked; setup; "ξ"; "drawn_I_t"]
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

@testitem "infections that overflow have no density" setup = [Common, LogDensities] begin
    model = IDModel(
        StochasticRenewal(
            [0.2, 0.5, 0.3]; rt = LatentSeries(RandomWalk()),
            initialisation = Normal(3.0, 0.3)
        ), NegativeBinomialError()
    )
    y = round.(Int, range(20, 90; length = 20))
    density, x = log_density(as_turing_model(model, y))
    # Reproduction numbers here reach 1e239.
    @test LDP.logdensity(density, 4 .* randn(Xoshiro(5), length(x))) == -Inf
end
