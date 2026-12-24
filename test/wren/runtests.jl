# Tests of fitting with Wren.
# They have an environment of their own, because Turing and Wren need different
# versions of FlexiChains.
#
#   julia --project=test/wren test/wren/runtests.jl

using ADTypes: AutoEnzyme, AutoForwardDiff
using ComposableTimeSeries: RandomWalk
using ComposableTuringIDModels, Distributions, DynamicPPL, Random, Statistics
using ComposableTuringIDModels: Gravity, Hierarchy, Renewal, Stratify, forecast
# An ODE model needs SciMLSensitivity, which is never called by name.
import Enzyme, ForwardDiff, SciMLSensitivity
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

@testset "the default backend takes models of every kind" begin
    delay(meanlog) = UncertainDelay(
        LogNormal,
        [Normal(meanlog, 0.1), truncated(Normal(0.5, 0.05); lower = 0)];
        max_delay = 8
    )
    walk, level = LatentSeries(RandomWalk()), Normal(4, 0.3)
    counts, g = NegativeBinomialError(), [0.2, 0.5, 0.3]
    renewal = Renewal(; generation_time = g, rt = walk, initialisation = level)
    patches = Renewal(;
        generation_time = g, initialisation = level,
        rt = Stratify(walk, Hierarchy()),
        mixing = Gravity([1.0e6, 2.0e5], [0.0 50.0; 50.0 0.0])
    )
    epidemic = ODEProcess(;
        params = SIRParams(;
            tspan = (0.0, 19.0), infectiousness = LogNormal(log(0.4), 0.1),
            recovery_rate = LogNormal(log(0.2), 0.1),
            initial_prop_infected = Beta(2, 98)
        ),
        sol2infs = sol -> 1000.0 .* sol[2, :],
        solver_options = (; saveat = 1.0, reltol = 1.0e-10, abstol = 1.0e-10)
    )
    two_delays = LatentDelay(
        LatentDelay(ascertainment_dayofweek(counts), delay(0.8)),
        truncated(LogNormal(1.6, 0.42); upper = 14)
    )
    models = (;
        two_delays = IDModel(
            Renewal(;
                generation_time = delay(1.4), rt = walk, initialisation = level
            ), two_delays
        ),
        noisy_pool = IDModel(
            StochasticRenewal(
                g, SusceptibleDepletion(5000.0); rt = walk,
                initialisation = level
            ), counts
        ),
        nowcast = IDModel(renewal, RightTruncate(counts, delay(1.0))),
        patches = IDModel(
            patches, SplitObservations((north = counts, south = two_delays))
        ),
        ode = IDModel(epidemic, PoissonError()),
    )
    whole(y) = Int.(y)
    whole(y::NamedTuple) = map(whole, y)
    fit_to_draw(name) = IDProblem(
        models[name],
        whole(simulate(models[name], name === :patches ? (2, 20) : 20))
    )
    for name in keys(models)
        problem = fit_to_draw(name)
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

    problem = fit_to_draw(:two_delays)
    chain = nuts(Xoshiro(1), problem, 10, 1; progress = false)
    @test all(isfinite, chain[:logjoint])
    fit = MAP(problem, LBFGS(); rng = Xoshiro(1), maxiters = 5)
    @test isfinite(fit.lp)
end
