# `RecordExpectedInfections` tracks `exp_I_t`, the infections a model expects
# before any noise.

@testitem "RecordExpectedInfections records what goes into the noise" setup = [Common] begin
    g, pool = [0.2, 0.3, 0.5], SusceptibleDepletion(5.0e3)
    level = (; initialisation = Normal(log(100.0), 0.0))
    strata = Stratify(walk(), FixedIntercept(0.0))
    for (model, n, noisy) in (
            (direct(), 20, false), (renewal(), 20, false),
            (renewal(; modifiers = pool), 20, false),
            (renewal(; rt = strata, modifiers = pool), (2, 20), false),
            (
                Renewal(g, InfectionNoise(), pool; rt = walk(), level...), 20,
                true,
            ),
            (StochasticRenewal(g; rt = walk(), level...), 20, true),
            (StochasticRenewal(g, pool; rt = walk(), level...), 20, true),
        )
        recorded = as_turing_model(RecordExpectedInfections(model), n)
        out = recorded(Xoshiro(11))
        @test size(out.exp_I_t) == Tuple(n)
        # A model with no noise has the infections it expects.
        @test (out.exp_I_t == out.I_t) == !noisy
        @test all(x -> isfinite(x) && x > 0, out.exp_I_t)
        # The wrapper renames nothing.
        @test keys(VarInfo(recorded)) ==
            keys(VarInfo(as_turing_model(model, n)))
    end
end

@testitem "exp_I_t comes back from a chain" tags = [:sample] setup = [Common] begin
    using Turing
    Random.seed!(482)
    model = IDModel(
        RecordExpectedInfections(
            renewal(; modifiers = SusceptibleDepletion(1000.0))
        ), PoissonError()
    )
    y = simulate(model, missing, 20).generated_y_t
    chain = sample(as_turing_model(model, y, 20), NUTS(), 15; progress = false)
    draws = stack(vec(chain[:exp_I_t]))
    @test size(draws) == (20, 15)
    @test all(isfinite, draws)
end

@testitem "RecordExpectedInfections differentiates with fixed priors" setup = [Common] begin
    using ForwardDiff: gradient
    using LogDensityProblems: logdensity

    y = [120, 145, 160, 190]
    # The expectations of a model with fixed priors start as plain numbers and
    # have to take derivatives later in the series.
    model(modifiers...) = as_turing_model(
        IDModel(
            RecordExpectedInfections(
                StochasticRenewal(
                    [0.2, 0.3, 0.5], modifiers...;
                    rt = FixedIntercept(0.0),
                    initialisation = FixedIntercept(log(100.0)),
                    noise = InfectionNoise(; overdispersion = 0.2)
                )
            ), NegativeBinomialError()
        ), y, 4
    )
    for fitted in (
            model(), model(ImportedCases(Normal(-1.0, 0.5))),
            fix(model(), Dict(@varname(I_t[1]) => 100.0)),
        )
        density = DynamicPPL.LogDensityFunction(fitted)
        g = gradient(x -> logdensity(density, x), VarInfo(fitted)[:])
        @test all(isfinite, g)
    end
end
