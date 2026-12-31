# `InfectionNoise`: how much infections vary around their expectation, and the
# step that draws them inside a renewal.

@testsnippet Noise begin
    using ComposableTuringIDModels: _infection_noise_step, _noise_dist,
        _noise_sd, _time_param
    import ComposableRecurrences as CR

    # The infections drawn around `ι` from the standard normal `z`.
    function drawn(noise, ι, z)
        ξ = noise.overdispersion
        step = _infection_noise_step(noise, ξ, _time_param([z]))
        θ = (;
            overdispersion = ξ, raw = z, inv_cap4 = inv(noise.cv_cap^4),
        )
        state = CR.init(step, (;), [10.0])
        value, next = @inferred CR.step(step, θ, ι, state)
        # The step carries nothing and records what it was centred on.
        @test next == state
        @test CR.trace(step, θ, ι, state, value, next) == (ι,)
        return value
    end
end

@testitem "InfectionNoise has the moments of a negative binomial" setup = [Common, Noise] begin
    for ι in (5.0, 250.0, 4000.0), ξ in (0.0, 0.1, 0.4)
        noise = InfectionNoise(; overdispersion = ξ, cv_cap = Inf)
        d = _noise_dist(noise, ι, ξ)
        @test mean(d) ≈ ι rtol = 1.0e-10
        @test var(d) ≈ ι * (1 + ι * ξ^2) rtol = 1.0e-10
        @test _noise_sd(noise, ι, ξ) ≈ std(d) rtol = 1.0e-10
    end
    # Its default family cannot go below zero.
    @test InfectionNoise().dist === LogNormal
    @test minimum(_noise_dist(InfectionNoise(), 100.0, 0.1)) == 0
    # Infections are sampled as real numbers.
    @test_throws "continuous family" InfectionNoise(; dist = NegativeBinomial)
end

@testitem "InfectionNoise limits how much few infections vary" setup = [Common, Noise] begin
    cv(noise, ι) = _noise_sd(noise, ι, noise.overdispersion) / ι
    limited, exact = (
        InfectionNoise(; overdispersion = 0.1, cv_cap) for cv_cap in (0.5, Inf)
    )
    @test InfectionNoise().cv_cap == 0.5
    @test drawn(InfectionNoise(LogNormal, 0.1, 1), 10.0, 0.5) > 0
    @test cv(exact, 1.0e-4) ≈ sqrt(1.0e4 + 0.01)
    for ι in (1.0e-4, 1.0, 4.0, 1.0e4)
        c = cv(exact, ι)
        @test cv(limited, ι) ≈ c / (1 + (c / 0.5)^4)^(1 / 4)
    end
    @test cv(limited, 1.0e-4) ≈ 0.5
    @test cv(limited, 1.0e-200) ≈ 0.5
    @test cv(limited, 1.0e4) ≈ cv(exact, 1.0e4) rtol = 1.0e-3
    # The limit never turns back, so more infections always vary less.
    @test issorted(cv.(Ref(limited), exp10.(8:-0.1:-8)))

    # Many infections keep the variation of a Poisson.
    none = InfectionNoise(; overdispersion = 0.0)
    for ι in (1.0e5, 2.1e6, 3.0e6, 1.0e8)
        @test cv(none, ι) ≈ sqrt(1 / ι)
    end
    level = (;
        rt = FixedIntercept(log(1.5)),
        initialisation = FixedIntercept(log(3.0e6)),
    )
    for model in (
            Renewal([0.2, 0.3, 0.5], none; level...),
            StochasticRenewal([0.2, 0.3, 0.5]; noise = none, level...),
        )
        I_t = as_turing_model(model, 12)(Xoshiro(3)).I_t
        @test all(x -> isfinite(x) && x > 0, I_t)
    end

    # Infections that are not positive have no variation, which is not an error
    # in the middle of a gradient.
    for ι in (-1.0, 0.0)
        @test isnan(_noise_sd(limited, ι, 0.1))
    end
end

@testitem "InfectionNoise turns a standard normal into infections" setup = [Common, Noise] begin
    for cv_cap in (0.5, Inf), ι in (7.0, 400.0, 2500.0), z in (-1.25, 0.5, 2.0)
        positive = InfectionNoise(; overdispersion = 0.1, cv_cap)
        cv = _noise_sd(positive, ι, 0.1) / ι
        σ² = log1p(cv^2)
        @test drawn(positive, ι, z) ≈ exp(log(ι) - σ² / 2 + z * sqrt(σ²))
        linear = InfectionNoise(; dist = Normal, overdispersion = 0.1, cv_cap)
        @test drawn(linear, ι, z) ≈ ι * (1 + z * cv)
    end
    # The default stays positive however far out the normal is, and the linear
    # one does not.
    for z in (-50.0, -8.0, 0.0, 8.0), ι in (1.0e-3, 1.0, 1.0e4)
        value = drawn(InfectionNoise(; cv_cap = Inf), ι, z)
        @test 0 < value < Inf
    end
    @test drawn(InfectionNoise(; dist = Normal, cv_cap = Inf), 1.0, -6.0) < 0
    for family in (LogNormal, Normal)
        @test Base.isdispatchelem(
            fieldtype(typeof(InfectionNoise(; dist = family)), :dist)
        )
    end
end

@testitem "the two forms of a noisy renewal draw the same infections" setup = [Common, Noise] begin
    # They differ in what is sampled and not in the model.
    g, ι = [0.2, 0.3, 0.5], 200.0
    noise = InfectionNoise(; overdispersion = 0.2, cv_cap = Inf)
    level = (; rt = FixedIntercept(0.0), initialisation = Dirac(log(ι)))
    for model in (
            StochasticRenewal(g; noise, level...), Renewal(g, noise; level...),
        )
        built = as_turing_model(model, 1)
        first_day = [only(built(Xoshiro(s)).I_t) for s in 1:4000]
        @test mean(first_day) ≈ ι rtol = 0.05
        @test std(first_day) ≈ sqrt(ι * (1 + ι * 0.2^2)) rtol = 0.1
    end
end

@testitem "is_noise marks the modifier that draws infections" setup = [Common, Noise] begin
    using ComposableTuringIDModels: is_noise

    for modifier in (
            SusceptibleDepletion(1000.0), ImportedCases(Normal()),
            CR.Transform(+, CR.TimeVarying([1.0])),
        )
        @test !is_noise(modifier)
    end
    @test is_noise(InfectionNoise())
    # Resolved too, as that is what a renewal holds when it looks.
    @test is_noise(
        _infection_noise_step(InfectionNoise(), 0.1, _time_param([0.0]))
    )
end
