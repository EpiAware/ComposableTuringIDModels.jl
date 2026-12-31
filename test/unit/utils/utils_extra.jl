@testitem "a generation time distribution discretises into a valid PMF" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal
    interval(d; kwargs...) =
        Renewal(; generation_time = d, kwargs...).generation_time
    g = interval(Gamma(2.0, 1.0))
    @test sum(g) ≈ 1
    @test all(>=(0), g)
    # Lag 0 is dropped, so a bound of 15 days gives 15 lags.
    @test length(interval(truncated(Gamma(2.0, 1.0); upper = 15))) == 15
    @test_throws "max_delay = 2" interval(Gamma(2.0, 1.0); max_delay = 2)
end
