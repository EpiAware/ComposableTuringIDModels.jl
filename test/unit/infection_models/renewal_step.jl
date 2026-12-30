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
    @test sum(interval) ≈ 1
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
    for (moved, n) in (
            around() => 9,
            around(;
                generation_time = UncertainDelay(
                    LogNormal, [Normal(1, 0.1), Gamma(4, 0.1)]; max_delay = 9
                )
            ) => 9,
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
