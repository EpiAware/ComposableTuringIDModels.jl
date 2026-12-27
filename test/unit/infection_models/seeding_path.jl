# The window of infections a renewal starts from: decayed from one level, or
# given by a `SeedingPath`.

@testsnippet Seeding begin
    g = [0.2, 0.3, 0.5]
    # Every part is fixed, so the window and the infections are exact.
    fixed(initialisation, modifiers...) = simulate(
        Renewal(
            g, modifiers...; rt = FixedIntercept(log(1.5)), initialisation
        ), 10
    )
    estimated = SeedingPath(walk(; init = Normal(log(50), 0.5)))
end

@testitem "a level decays into the seeding window" setup = [Common, Seeding] begin
    using ComposableTuringIDModels: _seed
    using ReproductionNumber: GrowthRate, growth_rate

    out = fixed(Dirac(log(10.0)))
    r = growth_rate(GrowthRate(g), 1.5)
    @test out.I_seed ≈ 10.0 .* exp.(-r .* [2, 1, 0])
    # The window comes before the infections.
    @test length(out.I_t) == 10

    @test _seed([2.0], 5) == _seed(2.0, 5) == 2.0
    @test_throws "SeedingPath" _seed([1.0, 2.0], 5)
end

@testitem "a SeedingPath is the seeding window" setup = [Common, Seeding] begin
    flat = SeedingPath(FixedIntercept(log(10.0)))
    out = fixed(flat)
    @test out.I_seed ≈ fill(10.0, 3)
    @test out.I_t[1] ≈ 1.5 * 10.0
    # A modifier starts from the same window.
    depleted = fixed(flat, SusceptibleDepletion(100.0))
    @test depleted.I_seed == out.I_seed
    @test depleted.I_t[1] ≈ 100 * (1 - exp(-out.I_t[1] / 100))
    @test last(depleted.I_t) < last(out.I_t)

    @test SeedingPath(Normal()).model isa Intercept
    # It means nothing outside a renewal.
    for n in (5, (2, 5))
        @test_throws "only" as_turing_model(flat, n)
    end
end

@testitem "a SeedingPath draws a value for each lag" setup = [Common, Seeding] begin
    interval = UncertainDelay(
        LogNormal, [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)];
        max_delay = 14, cutoff = nothing
    )
    strata = Stratify(walk(), Hierarchy())
    for (model, n, window) in (
            (renewal(; initialisation = estimated), 12, (3,)),
            # An estimated interval has as many lags as its longest delay.
            (
                renewal(;
                    generation_time = interval, initialisation = estimated
                ), 12, (14,),
            ),
            (
                renewal(; rt = strata, initialisation = SeedingPath(strata)),
                (3, 12), (3, 3),
            ),
        )
        out = as_turing_model(model, n)(Xoshiro(263))
        @test size(out.I_seed) == window
        @test allunique(out.I_seed)
        @test all(>(0), out.I_seed)
        @test size(out.I_t) == Tuple(n)
        composed = simulate(IDModel(model, PoissonError()), missing, n)
        @test size(composed.I_seed) == window
    end
    # A model without a window does not return one.
    @test keys(simulate(IDModel(direct(), PoissonError()), missing, 12)) ==
        (:generated_y_t, :expected_y_t, :I_t, :Z_t)
end
