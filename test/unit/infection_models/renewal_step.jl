# The renewal recurrence, checked against renewal loops written by hand.

@testsnippet RenewalReference begin
    using ComposableTuringIDModels: renewal_recurrence, with_expected_infections
    using LinearAlgebra: I, dot
    import ComposableRecurrences as CR

    g = [0.2, 0.3, 0.5]
    # I_t = R_t Σ_i g_i I_{t-i}, from a window of past incidence, oldest first,
    # drawn as a hazard from a pool of `N`.
    function by_hand(window, Rt; N = Inf)
        window, S = copy(window), N
        return map(Rt) do R
            asked = R * dot(window, reverse(g))
            new = isinf(N) ? asked : S * (1 - exp(-asked / N))
            S -= new
            window = [window[2:end]; new]
            new
        end
    end
end

@testitem "the renewal recurrence matches a loop written by hand" setup = [Common, RenewalReference] begin
    using ForwardDiff: gradient
    using ReproductionNumber: GrowthRate, growth_rate

    Rt = [1.6, 1.4, 1.2, 1.0, 0.9, 0.8]
    # The window decays into the seed at the growth rate the first R_t implies.
    r = growth_rate(GrowthRate(g), first(Rt))
    window = CR.exponential_history(5.0, r, length(g))
    @test window ≈ 5.0 .* exp.(-r .* [2, 1, 0])
    # The last pool all but runs out.
    for (N, scale) in ((Inf, 1), (1000.0, 1), (20.0, 10))
        modifiers = isinf(N) ? () : (simulate(SusceptibleDepletion(N), 6),)
        run(Rt) = renewal_recurrence(g, I, modifiers)(Rt; history = window)
        @test run(scale .* Rt) ≈ by_hand(window, scale .* Rt; N)
        @test gradient(sum ∘ run, scale .* Rt) ≈
            gradient(R -> sum(by_hand(window, R; N)), scale .* Rt)
    end
end

@testitem "a Renewal takes any generation time with any modifiers" setup = [Common, RenewalReference] begin
    depletion = SusceptibleDepletion(1000.0)
    @test isempty(Renewal(g; rt = walk()).modifiers)
    # One modifier, a tuple and a vector are all taken, by keyword or position.
    built = [
        Renewal(; generation_time = g, modifiers)
            for modifiers in (depletion, (depletion,), [depletion])
    ]
    for model in [built; Renewal(g, depletion)]
        @test only(model.modifiers) === depletion
    end
    for wrong in ((Normal(),), [depletion, 1])
        @test_throws "AbstractRenewalModifier" Renewal(;
            generation_time = g, modifiers = wrong
        )
    end

    # A distribution is made into the same interval with or without them.
    interval = Renewal(;
        generation_time = Gamma(2, 1.5), max_delay = 15
    ).generation_time
    @test sum(interval.kernel) + interval.same_day ≈ 1 atol = 1.0e-3
    positional = Renewal(Gamma(2, 1.5), depletion; max_delay = 15)
    @test positional.generation_time == interval

    # An estimated interval is drawn each time under its own name.
    estimated = UncertainDelay(
        LogNormal, [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)];
        max_delay = 14, cutoff = nothing
    )
    @test Renewal(estimated).generation_time isa UncertainDelay
    level = (; rt = FixedIntercept(log(2.0)), initialisation = Dirac(log(10.0)))
    for generation_time in (g, Gamma(2, 1.5), estimated)
        run(modifiers...) = as_turing_model(
            Renewal(generation_time, modifiers...; level...), 25
        )(Xoshiro(51)).I_t
        # A small population turns the epidemic over.
        plain, depleted = run(), run(SusceptibleDepletion(50.0))
        @test issorted(plain)
        @test all(>=(0), depleted)
        @test sum(depleted) <= 50 + 1.0e-3
        @test last(depleted) < maximum(depleted)
    end
end

@testitem "a Renewal widens its rt slot by every constructor" setup = [Common, RenewalReference] begin
    d = Normal(0, 0.1)
    keyword = renewal(; rt = d)
    positional = Renewal(g, exp, d, Normal(), keyword.mixing, ())
    for model in (keyword, positional)
        @test model.rt isa Intercept
        # A bare distribution would give an R_t with no time axis.
        @test length(simulate(model, 20).I_t) == 20
    end
    @test_throws TypeError Renewal(
        g, exp, PoissonError(), Normal(), keyword.mixing, ()
    )
end

@testitem "the expectation stops at the first modifier that draws" setup = [Common, RenewalReference] begin
    # A modifier that says it draws and doubles, so that the force of infection,
    # the draw and the incidence after depletion can be told apart.
    struct Doubling <: C.AbstractRenewalModifier end
    CR.init(::Doubling, θ, history) = 0.0
    CR.step(::Doubling, θ, v, s) = (2 * v, s)
    CR.ntrace(::Doubling, S) = S
    CR.trace(::Doubling, θ, v, s, v′, s′) = (v,)
    C.is_noise(::Doubling) = true
    @model C.as_turing_model(d::Doubling, n) = d

    N, Rt = 1000.0, [1.6, 1.4, 1.2, 1.0, 0.9]
    model = Renewal(
        g, Doubling(), SusceptibleDepletion(N);
        rt = IID(Normal()), transformation = identity,
        initialisation = Normal(log(5.0), 0.0)
    )
    out = fix(with_expected_infections(model, length(Rt)), (; ϵ_t = Rt))()

    function expectations(window, S)
        return map(Rt) do R
            expected = R * dot(window, reverse(g))
            infected = S * (1 - exp(-2 * expected / N))
            S -= infected
            window = [window[2:end]; infected]
            (; expected, infected)
        end
    end
    days = expectations(out.I_seed, N)
    @test out.exp_I_t ≈ getfield.(days, :expected)
    @test out.I_t ≈ getfield.(days, :infected)
end

@testitem "renewal models return Rt, alone and composed" setup = [Common, RenewalReference] begin
    strata = Replicate(walk(); n_strata = 2)
    for (model, n) in (
            (Renewal(g; rt = walk()), 8),
            (StochasticRenewal(g; rt = walk()), 8),
            (Renewal(g; rt = strata), (2, 8)),
        )
        for built in (
                as_turing_model(model, n), with_expected_infections(model, n),
                as_turing_model(IDModel(model, PoissonError()), missing, n),
            )
            out = built(Xoshiro(1))
            @test size(out.Rt) == Tuple(n)
            @test out.Rt == exp.(out.Z_t)
        end
    end
end

@testitem "a renewal samples under NUTS with each kind of modifier" tags = [:sample] setup = [Common, RenewalReference] begin
    using Turing
    Random.seed!(482)
    for modifiers in (
            (), (SusceptibleDepletion(1000.0),),
            (ImportedCases(Normal(0.0, 0.1)),),
        )
        model = IDModel(renewal(; modifiers), PoissonError())
        y = simulate(model, missing, 20).generated_y_t
        chain = sample(
            as_turing_model(model, y, 20), NUTS(), 30; progress = false
        )
        @test size(chain, 1) == 30
        modifiers isa Tuple{ImportedCases} || continue
        rates = vec(chain[@varname(modifier_1.import_rates)])
        @test all(isfinite, rates)
    end
end

@testitem "a generation time given as a distribution keeps day 0" setup = [Common, RenewalReference] begin
    using ReproductionNumber: Incidence, reproduction_number

    n, days = 30, Gamma(2, 1.2)
    Rt = exp.(0.3 .* cos.((1:n) ./ 5))
    path(x) = TransformLatentModel(FixedIntercept(0.0), _ -> x)
    run(generation_time; kwargs...) = simulate(
        Renewal(;
            generation_time, rt = path(log.(Rt)), initialisation = Dirac(3.0),
            kwargs...
        ), n
    ).I_t
    for (generation_time, same_day) in (
            (days, true), (g, false), (truncated(days, 1, 14), false),
        )
        stored = Renewal(; generation_time).generation_time
        @test (stored isa NamedTuple && stored.same_day !== nothing) ==
            same_day
        @test run(generation_time) ≈ reproduction_number(
            Incidence(generation_time), Rt; seed = exp(3.0)
        ) rtol = 1.0e-6
        # What is stored is taken as it is.
        @test run(stored) == run(generation_time)
    end

    # Infections stay level at a reproduction number of one.
    level = Renewal(;
        generation_time = truncated(days, 0, 10), rt = FixedIntercept(0.0),
        initialisation = Dirac(3.0)
    )
    @test simulate(level, n).I_t ≈ fill(exp(3.0), n)

    # An uncertain delay keeps day 0, and a pmf of the user's own starts at 1.
    uncertain = UncertainDelay(Gamma, [Dirac(2.0), Dirac(1.2)]; max_delay = 14)
    @test run(uncertain) ≈ run(days; max_delay = 14)
    struct OwnPmf <: C.AbstractPriorModel end
    @model C.as_turing_model(::OwnPmf) = g
    @test run(OwnPmf()) ≈ run(g)

    # A distribution on whole days gives its probabilities, and one with nothing
    # on day 0 has no infections on the same day.
    whole = Renewal(Poisson(3)).generation_time
    @test [whole.same_day; whole.kernel] ≈
        pdf.(Poisson(3), 0:length(whole.kernel))
    later = truncated(Poisson(3); lower = 1)
    @test Renewal(later).generation_time.same_day === nothing
    @test run(later) ≈ run(pdf.(later, 1:40)) rtol = 1.0e-2
end

@testitem "strata that mix grow from the first day" setup = [Common, RenewalReference] begin
    using ReproductionNumber: Incidence, reproduction_number

    K, R = [1.2 0.4; 0.3 0.9], [1.3, 1.1]
    for generation_time in (g, Gamma(2, 1.2))
        model = Renewal(;
            generation_time, mixing = K, initialisation = Dirac(3.0),
            rt = Stratify(FixedIntercept(0.0), Dirac.(log.(R)))
        )
        out = simulate(model, (2, 40))
        seed = fill(exp(3.0), 2)
        @test out.I_t ≈ reproduction_number(
            Incidence(generation_time; coupling = K), out.Rt; seed
        ) rtol = 1.0e-6
        # The seeding window grows as the days well after it do.
        window = diff(log.(out.I_seed); dims = 2)
        @test all(window .≈ window[1])
        later = diff(log.(out.I_t); dims = 2)[:, end]
        @test all(isapprox.(later, window[1]; rtol = 1.0e-3))
    end
end

@testitem "a generation time distribution discretises into its masses" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal
    interval(d; kwargs...) =
        Renewal(; generation_time = d, kwargs...).generation_time
    g = interval(Gamma(2.0, 1.0))
    @test g.same_day + sum(g.kernel) ≈ 1 atol = 1.0e-3
    @test all(>=(0), g.kernel)
    # A bound of 15 days gives 15 lags after the day of infection.
    bounded = interval(truncated(Gamma(2.0, 1.0); upper = 15))
    @test length(bounded.kernel) == 15
    @test_throws "max_delay = 2" interval(Gamma(2.0, 1.0); max_delay = 2)
end

@testitem "a day whose infections have no limit is rejected" setup = [Common, LogDensities] begin
    generation_time = Gamma(1.4, 1 / 0.38)
    g₀ = renewal(; generation_time).generation_time.same_day
    for (R, possible) in ((0.9 / g₀, true), (1.1 / g₀, false))
        infections = renewal(; generation_time, rt = FixedIntercept(log(R)))
        model = as_turing_model(IDModel(infections, PoissonError()), [2, 5])
        density, x = log_density(model)
        @test (LDP.logdensity(density, x) > -1.0e6) == possible
    end
end

@testitem "a sampler moves the average infections and nothing else changes" setup = [Common, RenewalReference, LogDensities] begin
    using Accessors: @set
    using ComposableTuringIDModels: InfectionNoise
    using DynamicPPL: InitFromParams
    using Statistics: mean

    # The point a sampler has for one draw of the model.
    function linked(model, drawn)
        density = LogDensityFunction(model, getlogjoint_internal, LinkAll())
        info = last(
            DynamicPPL.init!!(
                model, VarInfo(), InitFromParams(drawn), LinkAll()
            )
        )
        return LDP.logdensity(density, info[:]), info[:]
    end
    seed = @varname(init_incidence)
    around(; options...) = renewal(; around_average = true, options...)
    shared = Stratify(walk(), Hierarchy())
    fitted = UncertainDelay(
        LogNormal, [Normal(1, 0.1), Gamma(4, 0.1)]; max_delay = 9
    )
    for (moved, n) in (
            around() => 9,
            around(; generation_time = Gamma(2, 1.2)) => 9,
            around(; generation_time = fitted) => 9,
            around(; generation_time = fitted, rt = shared) => (2, 9),
            around(; rt = shared) => (2, 9),
            around(; rt = shared, mixing = [0.9 0.1; 0.2 0.8]) => (2, 9),
        )
        plain = @set moved.around_average = false
        on, off = as_turing_model(moved, n), as_turing_model(plain, n)
        drawn = rand(Xoshiro(1), on)
        @test logjoint(on, drawn) ≈ logjoint(off, drawn)
        @test fix(on, drawn)().I_t ≈ fix(off, drawn)().I_t
        (at_on, x), (at_off, y) = linked(on, drawn), linked(off, drawn)
        @test at_on ≈ at_off
        i = only(findall(.!(x .≈ y)))
        @test y[i] ≈ drawn[seed]
    end

    # With one generation a day the coordinate is the average itself.
    daily = as_turing_model(around(; generation_time = [1.0]), 9)
    drawn = rand(Xoshiro(1), daily)
    average = mean(log.(fix(daily, drawn)().I_t))
    @test any(≈(average), last(linked(daily, drawn)))

    # Nothing moves where the link between the seed and the average breaks, or
    # the average means nothing on the scale of the seed.
    for still in (
            around(; modifiers = InfectionNoise()),
            around(; modifiers = SusceptibleDepletion(1.0e4)),
            around(; modifiers = CR.Depletion(1.0e4, CR.Hazard())),
            around(; initialisation = truncated(Normal(), -5, 5)),
            around(; transformation = x -> exp(x)),
        )
        on = as_turing_model(still, 9)
        off = as_turing_model((@set still.around_average = false), 9)
        drawn = rand(Xoshiro(1), on)
        @test last(linked(on, drawn)) ≈ last(linked(off, drawn))
    end
end

@testitem "moving the average infections gives the same fit" tags = [:sample] setup = [Common] begin
    using Turing: NUTS

    # Two strata that mix, simulated from the model and fitted both ways.
    model(around_average) = IDModel(
        Renewal(;
            generation_time = [0.2, 0.5, 0.3], mixing = [0.9 0.1; 0.2 0.8],
            rt = Stratify(
                LatentSeries(
                    RandomWalk(); init = Normal(0, 0.2),
                    ϵ_t = IID(Normal(0, 0.1)), around_average
                ), Hierarchy()
            ),
            initialisation = Normal(log(100), 0.3), around_average
        ), PoissonError()
    )
    truth = as_turing_model(model(true), fill(missing, 2, 15))(Xoshiro(3))
    y = Int.(truth.generated_y_t)
    fits = map((true, false)) do around_average
        posterior = as_turing_model(model(around_average), y)
        chain = sample(
            Xoshiro(1), posterior, NUTS(300, 0.9), 1000; progress = false
        )
        vec(returned(posterior, chain))
    end
    for field in (:Z_t, :I_t), i in eachindex(truth.I_t)
        on, off = map(fit -> [getproperty(r, field)[i] for r in fit], fits)
        sd = std(off)
        @test mean(on) ≈ mean(off) atol = 0.3 * sd
        @test std(on) ≈ sd rtol = 0.3
        @test abs(getproperty(truth, field)[i] - mean(on)) < 4 * sd
    end
end
