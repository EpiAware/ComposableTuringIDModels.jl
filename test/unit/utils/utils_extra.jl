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

@testitem "a count scores with a finite slope at any mean" begin
    using ComposableTuringIDModels: NegativeBinomialMeanClust, SafePoisson
    using Distributions, ForwardDiff

    for count in (SafePoisson, μ -> NegativeBinomialMeanClust(μ, 0.04))
        density(logμ, y) = logpdf(count(exp(logμ)), y)
        slope(logμ, y) = ForwardDiff.derivative(x -> density(x, y), logμ)
        for exponent in (-280, -300, -308, -320)
            logμ = exponent * log(10)
            @test isfinite(slope(logμ, 3))
            @test isfinite(density(logμ, 3)) == (exponent > -290)
            @test density(logμ, 0) ≈ 0 atol = 1.0e-200
        end
        @test slope(-280 * log(10), 3) ≈ 3
    end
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

@testitem "a count has no density at a negative mean" begin
    using ComposableTuringIDModels, Distributions
    using ForwardDiff: derivative
    for count in (SafePoisson, μ -> NegativeBinomialMeanClust(μ, 0.1))
        for μ in (-5.0, -20.0, -1.0e-8), k in (0, 3)
            @test logpdf(count(μ), k) == -Inf
            @test pdf(count(μ), k) == 0
            @test isfinite(derivative(m -> logpdf(count(m), k), -μ))
        end
        @test logpdf(count(0.0), 0) == 0
        @test derivative(μ -> logpdf(count(μ), 0), 1.0) < 0
    end
end

@testitem "a path below zero infections is rejected and not favoured" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL

    level(x) = DirectInfections(;
        Z = FixedIntercept(x), transformation = identity,
        initialisation = FixedIntercept(0.0)
    )
    score(x, error) = loglikelihood(
        as_turing_model(IDModel(level(x), error), zeros(Int, 5), 5), (;)
    )
    counts = NegativeBinomialError(; cluster_factor = FixedIntercept(0.3))
    for error in (PoissonError(), counts)
        @test score(-2.0, error) == -Inf
        @test isfinite(score(2.0, error))
    end
end
