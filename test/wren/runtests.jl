# Tests of fitting with Wren.
# They have an environment of their own, because Turing and Wren need different
# versions of FlexiChains.
#
#   julia --project=test/wren test/wren/runtests.jl

using ADTypes: AutoEnzyme, AutoForwardDiff
using ComposableTimeSeries: RandomWalk
using ComposableTuringIDModels, Distributions, DynamicPPL, Random, Statistics
using ComposableTuringIDModels: Gravity, Hierarchy, Renewal, Stratify, forecast
using ComposedDistributions: sequential, uncertain
import DistributionsInference, LoweredDistributions
import Enzyme, ForwardDiff
using DynamicPPL: LogDensityProblems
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

const EXTENSION = Base.get_extension(
    ComposableTuringIDModels, :ComposableTuringIDModelsWrenExt
)

# A component of a user's own that holds data, of which it uses `n` rows.
struct Regression{M} <: ComposableTuringIDModels.AbstractPriorModel
    x::M
end
@model function ComposableTuringIDModels.as_turing_model(m::Regression, n::Int)
    β ~ product_distribution(fill(Normal(0, 0.1), size(m.x, 2)))
    return view(m.x, 1:n, :) * β
end

@testset "a gradient does not copy the data of the model" begin
    θ = [0.1, 0.2, 0.3]
    function gradient_and_bytes(x, adtype; options...)
        model = IDModel(
            DirectInfections(;
                Z = Regression(x), initialisation = Normal(3, 0.2)
            ), PoissonError()
        )
        target = EXTENSION._Density(
            IDProblem(model, fill(20, 12)), DynamicPPL.getlogjoint_internal
        )
        density = WrenCore.VecModel(
            EXTENSION._wren_model(target), adtype;
            latent_source = EXTENSION._FromModelPrior(target, Xoshiro(1)),
            options...
        )
        run() = LogDensityProblems.logdensity_and_gradient(density, θ)
        run()
        return last(run()), @allocated(run())
    end
    large = randn(Xoshiro(1), 100_000, 2)
    small = large[1:12, :]
    enzyme = AutoEnzyme(; mode = Enzyme.Reverse)
    right, _ = gradient_and_bytes(small, AutoForwardDiff())
    for options in ((;), (; reduce_copies = false))
        _, bytes = gradient_and_bytes(small, enzyme; options...)
        gradient, more = gradient_and_bytes(large, enzyme; options...)
        @test gradient ≈ right
        # Coverage and bounds checks allocate too, but the same for both.
        @test more - bytes < sizeof(large) / 10
    end
end

@testset "the default backend takes models with every kind of part" begin
    delay(meanlog) = UncertainDelay(
        LogNormal,
        [Normal(meanlog, 0.1), truncated(Normal(0.5, 0.05); lower = 0)];
        max_delay = 8, cutoff = nothing
    )
    walk, level = LatentSeries(RandomWalk()), Normal(4, 0.3)
    counts, g = NegativeBinomialError(), [0.2, 0.5, 0.3]
    patches = Renewal(;
        generation_time = g, initialisation = level,
        rt = Stratify(walk, Hierarchy()),
        mixing = Gravity([1.0e6, 2.0e5], [0.0 50.0; 50.0 0.0])
    )
    delayed = LatentDelay(
        LatentDelay(ascertainment_dayofweek(counts), delay(0.8)),
        truncated(LogNormal(1.6, 0.42); upper = 14)
    )
    models = (;
        two_delays = IDModel(
            StochasticRenewal(
                delay(1.4), SusceptibleDepletion(5000.0); rt = walk,
                initialisation = level
            ), delayed
        ),
        patches = IDModel(
            patches, SplitObservations((north = counts, south = delayed))
        ),
    )
    whole(y) = Int.(y)
    whole(y::NamedTuple) = map(whole, y)
    problems = map(models, (; two_delays = 20, patches = (2, 20))) do model, n
        IDProblem(model, whole(simulate(model, n)))
    end
    for (name, problem) in pairs(problems)
        target = EXTENSION._Density(problem, DynamicPPL.getlogjoint_internal)
        # Enzyme only types the first 512 bytes of a value.
        name === :two_delays && @test sizeof(target) > 512
        # Throws if the gradient is not that of ForwardDiff.
        WrenCore.test_ad(
            EXTENSION._wren_model(target), AutoEnzyme(; mode = Enzyme.Reverse);
            latent_source = EXTENSION._FromModelPrior(target, Xoshiro(1)),
            reference = WrenCore.WithBackend(AutoForwardDiff()),
            atol = 1.0e-6, rtol = 1.0e-6, verbose = false
        )
    end

    problem = problems.two_delays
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
    target = EXTENSION._Density(problem, DynamicPPL.getlogjoint_internal)
    WrenCore.test_ad(
        EXTENSION._wren_model(target), AutoEnzyme(; mode = Enzyme.Reverse);
        latent_source = EXTENSION._FromModelPrior(target, Xoshiro(1)),
        reference = WrenCore.WithBackend(AutoForwardDiff()),
        atol = 1.0e-6, rtol = 1.0e-6, verbose = false
    )
    chain = nuts(Xoshiro(1), problem, 10, 1; progress = false)
    @test size(chain[@varname(events.onset_report.mu)]) == (10, 1)

    # The records alone, with no infections.
    listed = IDProblem(
        ObservedEvents(truncated(report_delay; on = :report)), (; records)
    )
    chain = nuts(Xoshiro(1), listed, 10, 1; progress = false)
    @test size(chain[@varname(events.onset_report.mu)]) == (10, 1)
end
