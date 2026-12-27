# `SafePoisson` and `SafeNegativeBinomial`, which score and draw counts at any
# mean a sampler proposes.

@testitem "a safe count agrees with its family" setup = [Common] begin
    using Statistics: var

    native = NegativeBinomial(5.0, 0.5)
    for (safe, plain) in (
            (SafePoisson(5.0), Poisson(5.0)),
            (SafeNegativeBinomial(5.0, 0.5), native),
            # The same distribution by its mean and cluster factor.
            (NegativeBinomialMeanClust(5.0, 0.2), native),
        )
        for f in (mean, var, std, mode, skewness, kurtosis)
            @test f(safe) ≈ f(plain)
        end
        for q in (0.1, 0.5, 0.9)
            @test quantile(safe, q) == quantile(plain, q)
        end
        for f in (logpdf, pdf, cdf, ccdf, logcdf, logccdf)
            @test f(safe, 8) ≈ f(plain, 8)
        end
        # A count distribution has a cdf between the integers too.
        for f in (cdf, ccdf, logcdf, logccdf)
            @test f(safe, 2.5) ≈ f(plain, 2.5)
        end
        @test !insupport(safe, 2.5)
        @test eltype(safe) == Union{Int, BigInt}

        for bounds in ((; lower = 2), (; upper = 6), (; lower = 2, upper = 6))
            for f in (censored, truncated), x in 0:8
                @test logpdf(f(safe; bounds...), x) ≈
                    logpdf(f(plain; bounds...), x)
            end
        end
        @test sum(pdf.(truncated(safe; lower = 2, upper = 6), 2:6)) ≈ 1
    end
    counts = NegativeBinomialMeanClust(10.0, 0.1)
    @test params(counts) == (10.0, 0.1)
    @test Distributions.partype(counts) == Float64
end

@testitem "safe counts draw with the right mean and spread" setup = [Common] begin
    using Statistics: var

    Random.seed!(7)
    draws(d) = [rand(d) for _ in 1:20_000]
    # Small and large means are drawn in different ways.
    for μ in (0.5, 10.0)
        y = draws(SafePoisson(μ))
        @test mean(y) ≈ μ rtol = 0.02
        @test var(y) ≈ μ rtol = 0.06
    end
    for cf in (0.0, 1.0e-9, 1.0e-6, 0.3)
        y = draws(NegativeBinomialMeanClust(10.0, cf^2))
        @test mean(y) ≈ 10 rtol = 0.02
        @test var(y) ≈ 10 + cf^2 * 100 rtol = 0.06
    end

    # A draw past the `Int` range is still a whole number.
    huge = exp(48.0)
    for d in (
            SafePoisson(huge), SafePoisson(1.0e30),
            SafeNegativeBinomial(20.0, 1 / (1 + 0.05 * huge)),
            NegativeBinomialMeanClust(1.0e30, 0.01),
        )
        @test rand(d) isa BigInt
        @test rand(d) >= 0
    end
    # The edges of the parameters are allowed.
    @test rand(SafePoisson(0.0)) == 0
    @test rand(SafeNegativeBinomial(1.0, 1.0)) == 0
end

@testitem "a safe count refuses to draw from bad parameters" setup = [Common] begin
    poisson, native = SafePoisson, SafeNegativeBinomial
    by_mean = NegativeBinomialMeanClust
    # They are only checked here, because a sampler can propose them and they
    # then have to score. The error names the value.
    for (d, value, reason) in (
            (poisson(-1.0), "-1.0", "SafePoisson: λ (the mean)"),
            (poisson(Inf), "Inf", "non-finite"),
            (poisson(NaN), "NaN", "non-finite"),
            (native(-1.0, 0.5), "-1.0", "SafeNegativeBinomial: r (the shape"),
            (native(0.0, 0.5), "0.0", "r (the shape"),
            (native(1.0, 0.0), "0.0", "p (the success probability)"),
            (native(1.0, 1.5), "1.5", "p (the success probability)"),
            (native(Inf, 0.5), "Inf", "non-finite"),
            (native(NaN, 0.5), "NaN", "non-finite"),
            (native(1.0, NaN), "NaN", "non-finite"),
            (by_mean(-1.0, 0.1), "-1.0", "mean must not"),
            (by_mean(10.0, -0.1), "-0.1", "cluster factor must not"),
            (by_mean(Inf, 0.1), "Inf", "non-finite"),
            (by_mean(NaN, 0.1), "NaN", "non-finite"),
            (by_mean(10.0, NaN), "NaN", "non-finite"),
        )
        @test_throws ["DomainError with $value", reason] rand(d)
    end

    # These go through the family's own methods, which round without a check.
    for λ in (Inf, NaN)
        @test_throws DomainError quantile(poisson(λ), 0.5)
    end
    for (r, p) in ((Inf, 0.5), (NaN, 0.5), (1.0, Inf), (1.0, NaN))
        @test_throws DomainError quantile(native(r, p), 0.5)
        @test_throws DomainError mode(native(r, p))
    end
end

@testitem "a safe count scores any mean with a finite slope" setup = [Common] begin
    using ForwardDiff: derivative

    for count in (SafePoisson, μ -> NegativeBinomialMeanClust(μ, 0.04))
        density(logμ, y) = logpdf(count(exp(logμ)), y)
        slope(logμ, y) = derivative(x -> density(x, y), logμ)
        for exponent in (-280, -300, -308, -320)
            logμ = exponent * log(10)
            @test isfinite(slope(logμ, 3))
            @test isfinite(density(logμ, 3)) == (exponent > -290)
            @test density(logμ, 0) ≈ 0 atol = 1.0e-200
        end
        @test slope(-280 * log(10), 3) ≈ 3

        # There is no density at a negative mean.
        for μ in (-5.0, -20.0, -1.0e-8), k in (0, 3)
            @test logpdf(count(μ), k) == -Inf
            @test pdf(count(μ), k) == 0
            @test isfinite(derivative(m -> logpdf(count(m), k), -μ))
        end
        @test logpdf(count(0.0), 0) == 0
        @test derivative(μ -> logpdf(count(μ), 0), 1.0) < 0
    end
    for (μ, α) in ((NaN, 0.1), (Inf, 0.1), (10.0, NaN))
        @test logpdf(NegativeBinomialMeanClust(μ, α), 8) == -Inf
    end
end

@testitem "_safe_int_floor takes any finite number" begin
    using ComposableTuringIDModels: _safe_int_floor
    for x in (Inf, -Inf, NaN)
        @test_throws DomainError _safe_int_floor(x)
    end
    @test _safe_int_floor(3.7) == 3
    @test _safe_int_floor(exp(48.0)) == floor(BigInt, exp(48.0))
end
