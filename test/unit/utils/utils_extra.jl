@testitem "continuous distributions discretise into valid PMFs (CensoredDistributions)" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal
    # Renewal and LatentDelay discretise a continuous distribution into a PMF
    # via
    # ComposableRecurrences.delay_masses (internal `_discretised_pmf`).
    pmf = ComposableTuringIDModels._discretised_pmf(Gamma(2.0, 1.0); D = 10.0)
    @test isapprox(sum(pmf), 1.0)
    @test all(>=(0), pmf)

    renewal = Renewal(; generation_time = Gamma(2.0, 1.0), D_gen = 10.0)
    @test isapprox(sum(renewal.gen_int), 1.0)
    @test all(>=(0), renewal.gen_int)

    obs = LatentDelay(PoissonError(), truncated(Normal(5.0, 2.0), 0.0, Inf))
    @test isapprox(sum(obs.delay), 1.0)
    @test all(>=(0), obs.delay)
end

@testitem "_discretised_pmf takes D from a truncated distribution's support" begin
    using ComposableTuringIDModels, Distributions
    # When `D` is not supplied, a finite `maximum(dist)` (e.g. a
    # caller-truncated distribution) should set the horizon directly rather
    # than being re-derived from a quantile, which silently shortens the PMF.
    gen = Gamma(1.5625, 1.92) + 1.0 # mean 3, sd 2.4, shifted
    truncated_gen = truncated(gen, nothing, 15.0)

    explicit = ComposableTuringIDModels._discretised_pmf(
        gen; Δd = 1.0, D = 15.0
    )
    from_support = ComposableTuringIDModels._discretised_pmf(
        truncated_gen; Δd = 1.0
    )
    explicit_upper = ComposableTuringIDModels._discretised_pmf(
        truncated_gen; Δd = 1.0, upper = 1.0
    )

    @test length(explicit) == 15
    @test length(from_support) == 15
    @test length(explicit_upper) == 15
    # Truncating at `D` leaves the pmf unchanged, to the accuracy the interval
    # cdf is integrated to.
    # CensoredDistributions.jl#964 changed that integration, which moved the two
    # pmfs apart by about 5e-11, so the tolerance is 1e-9 rather than 1e-12.
    @test isapprox(explicit, from_support; atol = 1.0e-9)
    # A finite support fixes the horizon, so `upper` is not used.
    @test isapprox(from_support, explicit_upper; atol = 1.0e-12)
end

@testitem "_discretised_pmf rounds a misaligned support bound up to Δd" begin
    using ComposableTuringIDModels, Distributions
    # A bounded distribution's `maximum` need not land on a Δd grid point
    # (e.g. truncating at 15.5 with Δd = 1.0). The PMF horizon must still be
    # a multiple of Δd, or the bins `0, Δd, …, D-Δd` misalign with the
    # right-truncation applied to the delay and the
    # final bin covers a partial, non-Δd-wide interval.
    gen = Gamma(1.5625, 1.92) + 1.0
    truncated_gen = truncated(gen, nothing, 15.5)

    pmf = ComposableTuringIDModels._discretised_pmf(truncated_gen; Δd = 1.0)

    # Horizon rounds 15.5 up to 16.0, giving 16 unit-width bins, so no mass
    # between the true bound (15.5) and the rounded horizon (16.0) is lost:
    # the distribution has no density past its own maximum.
    @test length(pmf) == 16
    @test isapprox(sum(pmf), 1.0)
    @test all(>=(0), pmf)

    # A non-unit Δd that also does not divide the bound exactly.
    truncated_small = truncated(gen, nothing, 15.5)
    pmf_small = ComposableTuringIDModels._discretised_pmf(
        truncated_small; Δd = 0.3
    )
    # ceil(15.5 / 0.3) = 52, so the horizon is 15.6 and there are 52 bins.
    @test length(pmf_small) == 52
    @test isapprox(sum(pmf_small), 1.0)
    @test all(>=(0), pmf_small)
end

@testitem "expected_Rt inverts the renewal relationship" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: expected_Rt
    gen_int = [0.2, 0.3, 0.5]
    rt = expected_Rt(gen_int, [100.0, 200, 300, 400, 500])
    @test length(rt) == 2
    @test all(>(0), rt)
end

@testitem "r_to_R is the reciprocal of the discounted interval" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: r_to_R
    gen_int = [0.2, 0.3, 0.5]
    for r in (-0.2, 0.0, 0.1, 0.5)
        @test r_to_R(r, gen_int) ≈ 1 / sum(gen_int .* exp.(-r .* (1:3)))
    end
    @test r_to_R(0.0, gen_int) ≈ 1.0
end

@testitem "_safe_int_floor rejects non-finite input with a clear DomainError" begin
    using ComposableTuringIDModels: _safe_int_floor
    # A non-finite value must raise a `DomainError` naming the offending value,
    # not an `InexactError` from the eventual `BigInt` conversion.
    for x in (Inf, -Inf, NaN)
        @test_throws DomainError _safe_int_floor(x)
    end
    # Finite values, including ones outside the `Int` range, are unaffected.
    @test _safe_int_floor(3.7) == 3
    @test _safe_int_floor(exp(48.0)) == floor(BigInt, exp(48.0))
end

@testitem "SafePoisson and SafeNegativeBinomial reject non-finite rates" begin
    using ComposableTuringIDModels, Distributions
    # The message says the value is not finite, for `NaN` as well as `Inf`.
    for d in (
            SafePoisson(Inf), SafePoisson(NaN),
            SafeNegativeBinomial(Inf, 0.5), SafeNegativeBinomial(NaN, 0.5),
            SafeNegativeBinomial(1.0, NaN), NegativeBinomialMeanClust(NaN, 0.1),
            NegativeBinomialMeanClust(Inf, 0.1),
            NegativeBinomialMeanClust(10.0, NaN),
        )
        @test_throws ["DomainError", "non-finite"] rand(d)
    end
    # A finite value out of range is named as such.
    @test_throws "non-negative" rand(SafePoisson(-1.0))
    @test_throws "success probability" rand(SafeNegativeBinomial(1.0, 0.0))
    @test_throws "mean must not" rand(NegativeBinomialMeanClust(-1.0, 0.1))
    @test_throws "cluster factor must not" rand(
        NegativeBinomialMeanClust(10.0, -0.1)
    )
end

@testitem "quantile and mode reject non-finite parameters, not just rand" begin
    using ComposableTuringIDModels, Distributions
    # `quantile` (both types) and `SafeNegativeBinomial`'s `mode` delegate to
    # the wrapped `Distributions.Poisson` / `NegativeBinomial`, which floor
    # internally without passing through `_safe_int_floor`. They must raise the
    # same `DomainError` naming the offending value on a non-finite parameter.
    for λ in (Inf, NaN)
        @test_throws DomainError quantile(SafePoisson(λ), 0.5)
    end
    for (r, p) in ((Inf, 0.5), (NaN, 0.5), (1.0, Inf), (1.0, NaN))
        @test_throws DomainError quantile(SafeNegativeBinomial(r, p), 0.5)
        @test_throws DomainError mode(SafeNegativeBinomial(r, p))
    end
    # The guard must be transparent for finite parameters: each guarded entry
    # point still delegates to the wrapped distribution and returns its value.
    for q in (0.1, 0.5, 0.9)
        @test quantile(SafePoisson(4.0), q) == quantile(Poisson(4.0), q)
        @test quantile(SafeNegativeBinomial(3.0, 0.4), q) ==
            quantile(NegativeBinomial(3.0, 0.4), q)
    end
    @test mode(SafeNegativeBinomial(3.0, 0.4)) ==
        mode(NegativeBinomial(3.0, 0.4))
end

@testitem "the safe counts censor and truncate as their families do" begin
    using ComposableTuringIDModels, Distributions

    pairs = (
        (SafePoisson(5.0), Poisson(5.0)),
        (SafeNegativeBinomial(5.0, 0.5), NegativeBinomial(5.0, 0.5)),
    )
    for (safe, plain) in pairs
        for bounds in ((; lower = 2), (; upper = 6), (; lower = 2, upper = 6))
            for f in (censored, truncated), x in 0:8
                @test logpdf(f(safe; bounds...), x) ≈
                    logpdf(f(plain; bounds...), x)
            end
        end
        @test sum(pdf.(truncated(safe; lower = 2, upper = 6), 2:6)) ≈ 1
        # A count distribution has a cdf between the integers too.
        for g in (cdf, ccdf, logcdf, logccdf)
            @test g(safe, 2.5) ≈ g(plain, 2.5)
        end
        @test !insupport(safe, 2.5)
        @test eltype(safe) == Union{Int, BigInt}
    end
    # A draw past the `Int` range is still a whole number.
    @test rand(SafePoisson(1.0e30)) isa BigInt
end
