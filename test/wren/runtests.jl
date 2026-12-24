# Tests of fitting with Wren.
# They have an environment of their own, because Turing and Wren need different
# versions of FlexiChains.
#
#   julia --project=test/wren test/wren/runtests.jl

using ADTypes: AutoForwardDiff
using ComposableTimeSeries: RandomWalk
using ComposableTuringIDModels, Distributions, DynamicPPL, Random, Statistics
using ComposableTuringIDModels: Renewal, forecast
using ComposedDistributions: sequential, uncertain
import DistributionsInference, LoweredDistributions
import Enzyme, ForwardDiff
using Optimization: Optimization
using OptimizationOptimJL: LBFGS
using Test
using Wren: @vn, MAP, MLE, WrenCore, nuts, parameters

simulate(model, n) =
    as_turing_model(model, missing, n)(Xoshiro(1)).generated_y_t

@testset "nuts draws the parameters of the model under their names" begin
    model = IDModel(
        Renewal(;
            generation_time = [0.2, 0.5, 0.3], rt = LatentSeries(RandomWalk()),
            initialisation = Normal(3, 0.5)
        ),
        NegativeBinomialError()
    )
    problem = IDProblem(model, Int.(simulate(model, 12)))
    turing_model = as_turing_model(problem)
    draw(seed) = nuts(Xoshiro(seed), problem, 50, 2; progress = false)
    chain = draw(1)
    @test size(chain) == (50, 2)
    values = rand(turing_model)
    for name in keys(values)
        @test size(first(chain[name])) == size(values[name])
    end
    @test all(>(0), chain[@varname(std)])
    @test isequal(chain[@varname(ϵ_t)], draw(1)[@varname(ϵ_t)])
    @test all(isfinite, chain[:logjoint])
    @test all(>(0), chain[:step_size])

    # The rest of the package takes the chain as it takes one from Turing.
    fitted = returned(turing_model, chain)
    @test all(x -> length(x.I_t) == 12, fitted)
    @test size(forecast(Xoshiro(1), problem, chain, 3)) == (50, 2)
end

# A mean with a normal prior and a known observation error, so the posterior is
# known.
level(std) = IDModel(
    DirectInfections(;
        Z = FixedIntercept(0.0), transformation = identity,
        initialisation = Normal(1.0, 2.0)
    ),
    NormalError(; std)
)
y = 3 .+ 0.5 .* randn(Xoshiro(2), 30)

@testset "nuts, MAP and MLE find a known posterior" begin
    problem = IDProblem(level(FixedIntercept(0.5)), y)
    precision = 1 / 2^2 + length(y) / 0.5^2
    centre = (1 / 2^2 + sum(y) / 0.5^2) / precision
    chain = nuts(
        Xoshiro(1), problem, 1000, 2;
        adtype = AutoForwardDiff(), progress = false
    )
    draws = chain[@varname(init_incidence)]
    @test mean(draws) ≈ centre atol = 0.02
    @test std(draws) ≈ 1 / sqrt(precision) rtol = 0.1

    best(find) = parameters(find(problem, LBFGS(); adtype = AutoForwardDiff()))
    @test only(values(best(MAP))) ≈ centre rtol = 1.0e-6
    @test only(values(best(MLE))) ≈ mean(y) rtol = 1.0e-6
end

@testset "a positive parameter does not move the mode" begin
    problem = IDProblem(level(Exponential(0.4)), y)
    find(f) = parameters(f(problem, LBFGS(); adtype = AutoForwardDiff()))
    @test find(MLE)[@vn(σ)] ≈ std(y; corrected = false) rtol = 1.0e-4
    # At the mode the log joint is flat in the standard deviation.
    mode = find(MAP)
    s, m = mode[@vn(σ)], mode[@vn(init_incidence)]
    slope = -length(y) / s + sum(abs2, y .- m) / s^3 - 1 / 0.4
    @test slope ≈ 0 atol = 1.0e-3
end

# Enzyme only types the first 512 bytes of a value, and this model holds more.
@testset "the default backend takes a renewal model with two delays" begin
    delay(meanlog) = UncertainDelay(
        LogNormal,
        [Normal(meanlog, 0.1), truncated(Normal(0.5, 0.05); lower = 0)];
        max_delay = 8
    )
    model = IDModel(
        Renewal(;
            generation_time = delay(1.4), rt = LatentSeries(RandomWalk()),
            initialisation = Normal(4, 1)
        ),
        LatentDelay(
            LatentDelay(
                ascertainment_dayofweek(NegativeBinomialError()), delay(0.8)
            ),
            truncated(LogNormal(1.6, 0.42); upper = 14)
        )
    )
    problem = IDProblem(model, Int.(simulate(model, 20)))
    extension = Base.get_extension(
        ComposableTuringIDModels, :ComposableTuringIDModelsWrenExt
    )
    target = extension._Density(problem, DynamicPPL.getlogjoint_internal)
    @test sizeof(target) > 512
    # Throws if the gradient is not that of ForwardDiff.
    WrenCore.test_ad(
        extension._wren_model(target), extension._DEFAULT_ADTYPE;
        latent_source = extension._FromModelPrior(target, Xoshiro(1)),
        reference = WrenCore.WithBackend(AutoForwardDiff()),
        atol = 1.0e-6, rtol = 1.0e-6, verbose = false
    )
    chain = nuts(Xoshiro(1), problem, 10, 1; progress = false)
    @test all(isfinite, chain[:logjoint])
    fit = MAP(problem, LBFGS(); rng = Xoshiro(1), maxiters = 5)
    @test isfinite(fit.lp)
end

@testset "the default backend takes counts and records of an event tree" begin
    report_delay = sequential(
        :onset_report => uncertain(
            LogNormal(1.0, 0.5); mu = Normal(1, 0.5),
            sigma = truncated(Normal(0, 1); lower = 0)
        )
    )
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), initialisation = Normal(3, 0.5)
        ),
        ObservedEvents(
            truncated(report_delay; on = :report),
            (report = NegativeBinomialError(),); max_delay = 14
        )
    )
    records = (;
        onset = [0, 2, 2, 5, 5, 9], report = [3, 3, 3, 9, 5, 11],
        cut_off = fill(12, 6),
    )
    counts = [8, 12, 9, 15, 14, 18, 16, 21, 19, 24, 22, 27, 30]
    problem = IDProblem(model, (report = counts, records = records))
    extension = Base.get_extension(
        ComposableTuringIDModels, :ComposableTuringIDModelsWrenExt
    )
    target = extension._Density(problem, DynamicPPL.getlogjoint_internal)
    WrenCore.test_ad(
        extension._wren_model(target), extension._DEFAULT_ADTYPE;
        latent_source = extension._FromModelPrior(target, Xoshiro(1)),
        reference = WrenCore.WithBackend(AutoForwardDiff()),
        atol = 1.0e-6, rtol = 1.0e-6, verbose = false
    )
    chain = nuts(Xoshiro(1), problem, 10, 1; progress = false)
    @test size(chain[@varname(events.onset_report.mu)]) == (10, 1)
end
