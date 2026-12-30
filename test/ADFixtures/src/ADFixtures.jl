# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# AD-fixture registry implementing the EpiAwarePackageTools `ADRegistry`
# contract. The scenarios are REAL differentiable log-densities from the
# package: the (linked) log-joint of representative latent processes and of
# composed `IDModel`s conditioned on simulated data — the gradients an AD
# backend must get right for NUTS to work. Each scenario carries a ForwardDiff
# reference gradient. The shared harness (driven from `test/ad/setup.jl`)
# consumes this registry.
module ADFixtures

using ADTypes: AutoForwardDiff
using AbstractMCMC: MCMCSerial, MCMCThreads
using DifferentiationInterface: DifferentiationInterface
import DifferentiationInterfaceTest as DIT
import ForwardDiff
using ComposableTuringIDModels
using ComposableTuringIDModels: Hierarchy, IID,
    MissingObservations, Renewal, Aggregate, Stratify, Replicate, Gravity
using ComposableTimeSeries: AR, ARIMA, Differencing, MA, RandomWalk
using ComposableTuringIDModels: Intercept, pairwise_generation_time
using ComposableTuringIDModels: Matern52Kernel
# Loading these three gives `ObservedEvents` its method for an event tree.
using ComposedDistributions: resolve, sequential, uncertain
using Distributions
import DistributionsInference, LoweredDistributions
using Random: Random, MersenneTwister
using DynamicPPL: DynamicPPL, LogDensityFunction, VarInfo, filldist,
    getlogjoint, link
import LogDensityProblems as LDP
# Reverse-mode differentiation through an ODE solve needs SciMLSensitivity
# loaded; it is never called by name.
import SciMLSensitivity

export scenarios, sampling_scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios

# Turn a DynamicPPL model into a real differentiable scalar log-density.
#
# We link the model's `VarInfo` so every constrained variable (truncated damping
# priors, positive standard deviations, simplex-free reals, ...) maps to an
# unconstrained real coordinate. The returned `f(θ)` is then the log-joint
# (including the linking log-Jacobian) at the flat unconstrained vector `θ`, and
# is finite and smooth over all of ``ℝ^d`` — exactly the target a gradient-based
# sampler differentiates. Returns `(f, θ0, dim)`.
function _logdensity(model; seed::Int = 1)
    vi = link(VarInfo(model), model)
    ldf = LogDensityFunction(model, getlogjoint, vi)
    dim = LDP.dimension(ldf)
    f = θ -> LDP.logdensity(ldf, θ)
    θ0 = 0.3 .* randn(MersenneTwister(seed), dim)
    return f, θ0, dim
end

# Shared line prefix for sampling smoke child-parent communication.
const SMOKE_MARKER = "SMOKE"

# A representative generation interval shared by the infection-model scenarios.
const _GEN_INT = [0.2, 0.3, 0.5]

# A model whose gradient is also right far from the data, where a warm-up can
# take a sampler.
# Much further out the infections overflow, and the density is `-Inf`.
const _FAR_OUT = (;
    name = "StochasticRenewal far from the data",
    point = 3 .* randn(Random.Xoshiro(5), 43),
)

# `Normal` noise allows negative infections, where the density is `-Inf`, so
# this model is differentiated at a draw from its prior.
const _NORMAL_NOISE = "StochasticRenewal+Normal noise posterior"
function _prior_draw(model)
    return link(VarInfo(Random.Xoshiro(1), model), model)[:]
end

# A series with a gap, in a model that reads what the `Aggregate` returns.
# The gradient goes through a value in the data and through the expected
# values, so it is wrong if either is taken for a constant.
DynamicPPL.@model function _reads_aggregate(aggregate)
    report ~ Normal(3.0, 1.0)
    level ~ Normal()
    y = MissingObservations(
        [0.0, report, 0.0, 0.0, 0.0, 2 * report],
        [true, true, true, false, true, true]
    )
    z ~ as_turing_submodel(aggregate, y, exp(level) .* (1:6))
    total = sum(z.expected)
    20.0 ~ Normal(total, 2.0)
    return nothing
end

# Build the registry's models once. Conditioned (posterior) scenarios use data
# simulated from the prior with a fixed seed so the target is deterministic.
function _models()
    gen_int = _GEN_INT
    n = 8

    # Coalesce warm-up `missing` entries into a concrete observed vector. We do
    # not infer missing events, so conditioning on a concrete `Vector{Int}` /
    # `Vector{Float64}` keeps the gradient path off a `Union{Missing, T}`
    # eltype. Non-array outputs (`ReportingTriangle`) pass through.
    _coalesce_warmup(x::AbstractArray) = eltype(x) >: Missing ?
        coalesce.(x, zero(nonmissingtype(eltype(x)))) : x
    _coalesce_warmup(x::NamedTuple) = map(_coalesce_warmup, x)
    _coalesce_warmup(x) = x
    # Simulate observations from a composed model's prior. The seed is per
    # scenario so every backend process conditions on identical data.
    sim(m, nn, seed) = _coalesce_warmup(
        as_turing_model(m, missing, nn)(MersenneTwister(seed)).generated_y_t
    )

    # --- latent-process log-joints (prior only)
    # ---------------------------------
    rw = as_turing_model(LatentSeries(RandomWalk()), n)
    ar = as_turing_model(LatentSeries(AR(1)), n)
    arima = as_turing_model(LatentSeries(ARIMA(2, 1, 1)), n)
    # Priors of different types for the values of one parameter.
    mixed_ar = as_turing_model(
        LatentSeries(
            AR(2); φ = [Normal(0.5, 0.1), truncated(Normal(0.2, 0.1), 0, 1)]
        ), n
    )
    hsgp = as_turing_model(
        HilbertSpaceGP(; length_scale = Gamma(2, 3), m = 8), n
    )
    hsgp_matern = as_turing_model(
        HilbertSpaceGP(
            ; length_scale = Gamma(2, 3), m = 8, kernel = Matern52Kernel()
        ), n
    )
    # At a long length scale the density of the last waves rounds to zero.
    hsgp_long = as_turing_model(
        HilbertSpaceGP(; length_scale = truncated(Normal(90, 1); lower = 1)),
        30
    )
    # The exact GP the Hilbert-space model approximates. Its gradient runs
    # through `kernelmatrix` and a `cholesky(Symmetric(...))` of a matrix built
    # from the sampled `ℓ`/`σ` — the most AD-sensitive path of the two GPs, and
    # the one the Gaussian-process case study drives under Mooncake.
    exactgp = as_turing_model(ExactGP(; length_scale = Gamma(2, 3)), n)
    # Moving-average: exercises the causal `Convolution` of the innovations
    # with `[1; θ]`.
    ma = as_turing_model(LatentSeries(MA(1)), 8)
    ma_walk = as_turing_model(
        LatentSeries(MA(1); θ = LatentSeries(RandomWalk())), 8
    )
    # Non-centred hierarchical normal: `σ ~ prior`, `η = σ ⋅ ϵ` — the simplest
    # scale-mixture latent (and the default innovation model everything reuses).
    hier = as_turing_model(HierarchicalNormal(), 8)
    # A Gaussian process as the second differences of a series.
    diffgp = as_turing_model(
        LatentSeries(
            Differencing(2);
            ϵ_t = HilbertSpaceGP(; length_scale = Gamma(2, 3), m = 8)
        ), 8
    )
    # Day-of-week broadcast: a `TransformLatentModel` (7·softmax) inner process
    # repeated across a 7-day period (`RepeatEach`).
    bdow = as_turing_model(broadcast_dayofweek(LatentSeries(RandomWalk())), 14)
    # Weekly broadcast: a piecewise-constant weekly process (`RepeatBlock`).
    bweek = as_turing_model(broadcast_weekly(LatentSeries(RandomWalk())), 14)
    # Concatenate an `Intercept` segment and a `RandomWalk` segment along time.
    concat = as_turing_model(
        ConcatLatentModels(
            [Intercept(Normal(2, 0.2)), LatentSeries(RandomWalk())]
        ), 10
    )
    # Sum an `Intercept` and an `AR` over the full length (prefix-separated).
    combine = as_turing_model(
        CombineLatentModels(
            [Intercept(Normal(2, 0.2)), LatentSeries(AR(1))]
        ), 10
    )
    # Non-centred partial pooling across groups: a shared level `mean` plus
    # `IID` group deviations from `across` (the default cross-group prior,
    # otherwise untested on its own). Exercises the two-submodel-slot
    # (`mean`, `across`) threading distinct from every other manipulator here.
    hierarchy = as_turing_model(
        Hierarchy(; mean = Normal(2, 0.5), across = IID(Normal(0, 0.5))), 6
    )

    # --- prior slots
    # -----------------------------------------------------------
    # A vector of damping distributions: one i.i.d. draw per lag.
    ar_vec = as_turing_model(
        LatentSeries(
            AR(2);
            φ = [
                truncated(Normal(0, 0.05), 0, 1),
                truncated(Normal(0, 0.05), 0, 1),
            ],
            init = [Normal(), Normal()]
        ), 8
    )
    # A process as the prior of a coefficient, which changes over time.
    ar_lat = as_turing_model(
        LatentSeries(AR(1); φ = LatentSeries(RandomWalk())), 8
    )

    # --- infection posteriors
    # ---------------------------------------------------
    direct = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    renewal = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        NegativeBinomialError()
    )
    # Both renewal modifier kinds at once: `SusceptibleDepletion` samples
    # nothing, `ImportedCases` draws its rate in the pre-scan seam.
    modifiers = IDModel(
        Renewal(
            gen_int, SusceptibleDepletion(2_000.0),
            ImportedCases(Normal(0.0, 0.5));
            rt = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        NegativeBinomialError()
    )
    # Stochastic infections, both parameterisations. The centred one scores the
    # infections drawn against one run of the recurrence; the non-centred one
    # transforms standard normals against the expectation inside the scan.
    centred_noise = IDModel(
        StochasticRenewal(
            gen_int; rt = LatentSeries(RandomWalk()), initialisation = Normal(),
            noise = InfectionNoise(
                ; overdispersion = truncated(Normal(0, 0.125); lower = 0)
            )
        ),
        NegativeBinomialError()
    )
    noncentred_noise = IDModel(
        Renewal(
            gen_int, InfectionNoise(
                ; overdispersion = truncated(Normal(0, 0.125); lower = 0)
            );
            rt = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        NegativeBinomialError()
    )

    # A generation time with a share on the day of infection, which each day is
    # solved for.
    same_day = Gamma(2.0, 1.2)
    in_a_day(model, modifiers...; kwargs...) = IDModel(
        model(
            same_day, modifiers...; initialisation = Normal(),
            rt = LatentSeries(RandomWalk()), kwargs...
        ), NegativeBinomialError()
    )
    day_centred = in_a_day(
        StochasticRenewal, ImportedCases(Normal(-1.0, 0.5)),
        SusceptibleDepletion(3_000.0)
    )
    day_noncentred = in_a_day(
        Renewal, InfectionNoise(), SusceptibleDepletion(3_000.0)
    )
    day_mixing = in_a_day(
        Renewal; mixing = [0.9 0.1; 0.2 0.8],
        rt = Stratify(LatentSeries(RandomWalk()), Hierarchy())
    )

    # Scored at `_FAR_OUT`, where infections range over many orders of
    # magnitude.
    centred_far = IDModel(
        StochasticRenewal(
            [0.2, 0.5, 0.3]; rt = LatentSeries(RandomWalk()),
            initialisation = Normal(3.0, 0.3)
        ), NegativeBinomialError()
    )
    y_far = round.(Int, range(20, 90; length = 20))

    # Infections drawn from the other noise families.
    noise_family(dist) = IDModel(
        StochasticRenewal(
            gen_int; rt = LatentSeries(AR(1)),
            initialisation = Normal(log(50.0), 0.2),
            noise = InfectionNoise(; dist)
        ), NegativeBinomialError()
    )
    gamma_noise, normal_noise = noise_family(Gamma), noise_family(Normal)
    y_gamma = sim(gamma_noise, n, 131)
    y_normal = sim(normal_noise, n, 132)

    # Noise whose draws go through a pool of susceptibles.
    noisy_pool(model, modifiers...; kwargs...) = IDModel(
        model(
            gen_int, modifiers...; rt = LatentSeries(RandomWalk()),
            initialisation = Normal(), kwargs...
        ), NegativeBinomialError()
    )
    centred_pool = noisy_pool(StochasticRenewal, SusceptibleDepletion(3_000.0))
    noncentred_pool = noisy_pool(
        Renewal, InfectionNoise(), SusceptibleDepletion(3_000.0)
    )

    # Exponential-growth-rate infections: a cumulative growth-rate path
    # exponentiated.
    egr = IDModel(
        ExpGrowthRate(
            ; rt = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )

    # Nowcasting, marginal: right-truncation correction from a reporting-delay
    # distribution, scaling the inner error.
    nowcast = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        RightTruncate(
            NegativeBinomialError(),
            truncated(Normal(4.0, 1.5), 0.0, Inf)
        )
    )

    # Nowcasting, joint: a per-cell Poisson likelihood over the masked
    # reporting triangle (`t + d ≤ now`).
    triangle = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        ReportTriangle(PoissonError(), [0.6, 0.25, 0.15])
    )

    # The same two with the reporting delay estimated: one delay for every
    # reference day in the truncation, and one per day in the triangle.
    nowcast_udelay = IDModel(
        nowcast.infection_model,
        RightTruncate(
            NegativeBinomialError(),
            UncertainDelay(
                LogNormal,
                [Normal(1.0, 0.3), truncated(Normal(0.4, 0.2), 0, Inf)];
                max_delay = 6, cutoff = nothing
            )
        )
    )
    triangle_tvdelay = IDModel(
        triangle.infection_model,
        ReportTriangle(
            PoissonError(),
            UncertainDelay(
                LogNormal,
                [
                    LatentSeries(RandomWalk()),
                    truncated(Normal(0.4, 0.2), 0, Inf),
                ];
                max_delay = 3
            )
        )
    )

    # Both nowcasts with a day-of-week effect on the day of the report.
    report_effects(meanlog, sdlog; options...) = ReportEffects(
        UncertainDelay(LogNormal, [meanlog, sdlog]; options...);
        report_day = broadcast_dayofweek(HierarchicalNormal(); link = identity)
    )
    effects = report_effects(
        Normal(1.0, 0.3), truncated(Normal(0.4, 0.2), 0, Inf); max_delay = 3,
        cutoff = nothing
    )
    nowcast_effects = IDModel(
        nowcast.infection_model, RightTruncate(NegativeBinomialError(), effects)
    )
    # Hardly anything is left to report for most of these days.
    nowcast_short_delay = IDModel(
        nowcast.infection_model, RightTruncate(
            NegativeBinomialError(),
            report_effects(
                Normal(log(2.0), 0.01), truncated(Normal(0.07, 0.001), 0, Inf);
                max_delay = 30
            )
        )
    )
    triangle_effects = IDModel(
        triangle.infection_model,
        ReportTriangle(NegativeBinomialError(), effects)
    )

    # --- observation modifiers / error families over a composed model
    # ----------
    # Reporting delay: convolves the expected observations with a delay PMF
    # (a causal `Convolution`) before the inner error.
    latdelay = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        LatentDelay(NegativeBinomialError(), [0.3, 0.4, 0.3])
    )
    # An effect inside an aggregation, which counts windows.
    aggregate_effect = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        LatentDelay(
            Aggregate(
                Ascertainment(
                    PoissonError(),
                    broadcast_weekly(LatentSeries(RandomWalk())),
                    (x, y) -> x .* exp.(y), "Window"
                ),
                [0, 0, 3]
            ),
            [0.3, 0.4, 0.3]
        )
    )
    # Effects counted from the first observation, which come after the days the
    # delay adds: a reproduction number that changes each week and a day-of-week
    # effect on reporting.
    weekly = IDModel(
        Renewal(
            ; generation_time = gen_int,
            rt = broadcast_weekly(LatentSeries(RandomWalk())),
            initialisation = Normal()
        ),
        SplitObservations(
            (
                cases = ascertainment_dayofweek(PoissonError()),
                deaths = LatentDelay(PoissonError(), [0.3, 0.4, 0.3]),
            )
        )
    )
    # Uncertain reporting delay: the delay parameters are prior slots, so the
    # pmf is rediscretised per draw. Differentiates through the discretisation.
    udelay = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        LatentDelay(
            NegativeBinomialError(),
            UncertainDelay(
                LogNormal,
                [Normal(1.0, 0.3), truncated(Normal(0.4, 0.2), 0, Inf)];
                max_delay = 6, cutoff = nothing
            )
        )
    )
    # Time-varying reporting delay: the meanlog is a `RandomWalk`, so the pmf is
    # rebuilt per time step and convolved through a `TimeVarying` kernel.
    tvdelay = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        LatentDelay(
            NegativeBinomialError(),
            UncertainDelay(
                LogNormal,
                [
                    LatentSeries(RandomWalk()),
                    truncated(Normal(0.4, 0.2), 0, Inf),
                ];
                max_delay = 6
            )
        )
    )
    # Uncertain generation interval: inferred and rediscretised per draw (lag-0
    # bin dropped, renormalised) before the renewal step is built.
    ugen = IDModel(
        Renewal(;
            generation_time = UncertainDelay(
                LogNormal,
                [Normal(0.7, 0.3), truncated(Normal(0.4, 0.2), 0, Inf)];
                max_delay = 6, cutoff = nothing
            ),
            rt = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    # The cdfs of the Gamma and the Weibull have their own gradient code.
    gamma_delay = UncertainDelay(
        Gamma,
        [
            truncated(Normal(2.0, 0.5), 0, Inf),
            truncated(Normal(1.2, 0.4), 0, Inf),
        ]; max_delay = 6, cutoff = nothing
    )
    weibull_delay = UncertainDelay(
        Weibull,
        [
            truncated(Normal(1.5, 0.4), 0, Inf),
            truncated(Normal(3.0, 0.6), 0, Inf),
        ]; max_delay = 6, cutoff = nothing
    )
    delayed(delay) = IDModel(
        Renewal(; generation_time = gen_int, initialisation = Normal()),
        LatentDelay(PoissonError(), delay)
    )
    generated(delay) = IDModel(
        Renewal(; generation_time = delay, initialisation = Normal()),
        PoissonError()
    )
    # Day-of-week ascertainment: scales the expected observations by a broadcast
    # latent (an `Ascertainment` wrapping `broadcast_dayofweek`).
    ascert = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        ascertainment_dayofweek(PoissonError())
    )
    # Aggregation: sum the expected observations over weekly reporting windows
    # (only the window endpoints are scored).
    aggregate = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        Aggregate(PoissonError(), [0, 0, 0, 0, 0, 0, 7])
    )
    # The same with a report that is blank, scored by a non-count error.
    aggregate_gap = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        Aggregate(NormalError(), [0, 2])
    )
    # Partially-missing observations: the blank entries are marginalised out,
    # so the gradient covers the carrier's scoring loop skipping them.
    partialmiss = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        NormalError()
    )
    # Transform-the-expected-observations: softplus applied before the error.
    transobs = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        TransformObservationModel(PoissonError())
    )
    # The same model fully observed: the minimal non-count likelihood.
    normalobs = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        NormalError()
    )

    # `:=`-tracked pass-throughs on both the latent and the observation side.
    recordexp = IDModel(
        DirectInfections(;
            Z = RecordExpectedLatent(
                LatentSeries(RandomWalk())
            ), initialisation = Normal()
        ),
        RecordExpectedObs(PoissonError())
    )
    # `PrefixLatentModel` / `PrefixObservationModel` as standalone wrappers,
    # rather than the prefixing `SplitObservations` and the prior seam do
    # inline.
    prefixmods = IDModel(
        DirectInfections(;
            Z = PrefixLatentModel(
                ; model = LatentSeries(RandomWalk()), prefix = "zpre"
            ),
            initialisation = Normal()
        ),
        PrefixObservationModel(; model = PoissonError(), prefix = "obspre")
    )

    # Binomial error: a standalone observation model whose success PROBABILITY
    # is
    # a latent process (a `HierarchicalNormal` pushed through a logistic link
    # via
    # `Ascertainment`), with the number of trials supplied as data. This is the
    # meaningful way to reach a `BinomialError` gradient (its `Y_t` is a
    # probability, not a count, so it is not fed by an infection model here).
    binom_obs = Ascertainment(
        BinomialError(), HierarchicalNormal();
        transform = (Y_t, x) -> 1 ./ (1 .+ exp.(-x)), latent_prefix = ""
    )
    n_b = 10
    N_b = fill(20, n_b)
    Ybase_b = fill(1.0, n_b)
    y_binom = _coalesce_warmup(
        as_turing_model(binom_obs, (y = missing, N = N_b), Ybase_b)(
            MersenneTwister(124)
        ).y_t
    )

    # `SplitObservations` observation composition: a renewal model observed
    # through two
    # streams, with `deaths` cascaded downstream of `cases` by sharing the case
    # delay and splitting after it. Exercises the per-stream prefixing and the
    # expected-series threading gradient path.
    split = IDModel(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        LatentDelay(
            SplitObservations(
                (
                    cases = NegativeBinomialError(),
                    deaths = LatentDelay(
                        Ascertainment(
                            NegativeBinomialError(), FixedIntercept(log(0.1))
                        ),
                        [0.2, 0.3, 0.5]
                    ),
                )
            ),
            [0.4, 0.3, 0.2, 0.1]
        )
    )

    # --- ODE infection family
    # ---------------------------------------------------
    # Differentiating through an ODE solve: the parameter model draws `(u0, p)`,
    # the template problem is remade and solved. `CatalystODEParams` needs the
    # Catalyst extension, which this environment does not load.
    sir_params = SIRParams(;
        tspan = (0.0, 7.0),
        infectiousness = LogNormal(log(0.4), 0.1),
        recovery_rate = LogNormal(log(0.2), 0.1),
        initial_prop_infected = Beta(2, 98)
    )
    sir_process = ODEProcess(;
        params = sir_params,
        sol2infs = sol -> 1_000.0 .* sol[2, :],
        # Tight tolerances, so the gradient is the solve's own and not its
        # truncation error: the backends take different routes through the
        # solve and agree with the reference only to the solver's accuracy.
        solver_options = (; saveat = 1.0, reltol = 1.0e-10, abstol = 1.0e-10)
    )
    sir = IDModel(sir_process, TransformObservationModel(PoissonError()))

    # --- CombineInfections into a weighted SplitObservations
    # --------------------------------
    # Two separate infection processes stacked into one `strata x time` series,
    # then aggregated many-to-one through a weight map (the `StrataMap`
    # projection `SplitObservations` builds from it).
    north = DirectInfections(;
        Z = LatentSeries(RandomWalk()), initialisation = Normal(log(30.0), 0.2)
    )
    south = DirectInfections(;
        Z = LatentSeries(RandomWalk()), initialisation = Normal(log(15.0), 0.2)
    )
    combine_strata = IDModel(
        CombineInfections([north, south], ["north", "south"]),
        SplitObservations((total = NegativeBinomialError(),), [1.0 1.0])
    )

    # --- SusceptibleDepletion on its own
    # ----------------------------------------
    # The depletion modifier alone: it samples nothing, and scales incidence by
    # the remaining susceptible fraction inside the recursion.
    deplete_only = IDModel(
        Renewal(
            gen_int, SusceptibleDepletion(3_000.0);
            rt = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        NegativeBinomialError()
    )

    # --- per-pair generation interval
    # -------------------------------------------
    # A coupled two-stratum renewal whose mixing is a `strata x strata x lags`
    # array, so each pair carries its own interval.
    K_mix = [0.9 0.1; 0.2 0.8]
    pairwise = IDModel(
        Renewal(;
            generation_time = gen_int,
            rt = Stratify(
                LatentSeries(RandomWalk()), Hierarchy(
                    ; across = IID(Normal(0.0, 0.3))
                )
            ),
            initialisation = Normal(log(20.0), 0.3),
            mixing = pairwise_generation_time(K_mix, gen_int)
        ),
        NegativeBinomialError()
    )

    # Counts of reports and single records that share one delay, and records
    # of a tree with two outcomes.
    fitted_delay(mu, sigma) = uncertain(
        LogNormal(mu, sigma); mu = Normal(mu, 0.5),
        sigma = truncated(Normal(0, 1); lower = 0)
    )
    counts_and_records = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), initialisation = Normal(3.0, 0.5)
        ),
        ObservedEvents(
            truncated(
                sequential(:onset_report => fitted_delay(1.0, 0.5));
                on = :report
            ),
            (report = NegativeBinomialError(),); max_delay = 14
        )
    )
    reports = (;
        onset = [0, 2, 2, 5, 5, 9], report = [3, 3, 3, 9, 5, 11],
        cut_off = fill(12, 6),
    )
    outcomes = ObservedEvents(
        sequential(
            :onset_admit => fitted_delay(1.0, 0.5),
            :admit_out => resolve(
                :death => (fitted_delay(2.0, 0.5), Beta(1, 1)),
                :discharge => fitted_delay(1.5, 0.4)
            )
        )
    )
    admitted = (;
        onset = [0, 1, 4, 6], admit = [2, 5, 6, missing],
        death = [9, missing, missing, missing],
        discharge = [missing, 8, missing, missing], cut_off = fill(12, 4),
    )

    y_gamma_delay = sim(delayed(gamma_delay), n, 140)
    y_weibull_delay = sim(delayed(weibull_delay), n, 141)
    y_gamma_gen = sim(generated(gamma_delay), n, 142)
    y_weibull_gen = sim(generated(weibull_delay), n, 143)
    y_direct = sim(direct, n, 101)
    y_renewal = sim(renewal, n, 102)
    y_modifiers = sim(modifiers, n, 103)
    y_egr = sim(egr, n, 104)
    y_centred = sim(centred_noise, n, 130)
    y_noncentred = sim(noncentred_noise, n, 131)
    y_nowcast = sim(nowcast, n, 105)
    y_triangle = sim(triangle, n, 106)
    y_nowcast_udelay = sim(nowcast_udelay, n, 141)
    y_triangle_tvdelay = sim(triangle_tvdelay, n, 142)
    y_nowcast_effects = sim(nowcast_effects, n, 143)
    y_triangle_effects = sim(triangle_effects, n, 144)
    y_latdelay = sim(latdelay, n, 107)
    y_weekly = (cases = fill(3, 14), deaths = fill(2, 14))
    y_udelay = sim(udelay, n, 108)
    y_tvdelay = sim(tvdelay, n, 109)
    y_ugen = sim(ugen, n, 110)
    y_ascert = sim(ascert, 14, 111)
    y_aggregate = sim(aggregate, 14, 112)
    # Blank two entries so the scenario really is partially missing.
    y_partialmiss = Vector{Union{Missing, Float64}}(sim(partialmiss, n, 113))
    y_partialmiss[[3, 7]] .= missing
    y_aggregate_gap = Vector{Union{Missing, Float64}}(
        sim(aggregate_gap, 14, 134)
    )
    y_aggregate_gap[4] = missing
    y_transobs = sim(transobs, n, 114)
    y_normalobs = sim(normalobs, n, 115)
    y_split = sim(split, n, 116)
    y_recordexp = sim(recordexp, n, 117)
    y_prefixmods = sim(prefixmods, n, 118)
    y_sir = sim(sir, 8, 130)
    y_combine = sim(combine_strata, 10, 131)
    y_deplete = sim(deplete_only, n, 132)
    y_pairwise = sim(pairwise, (2, 8), 133)
    # A sampler moves the average of the walk and of the infections.
    average_walk = LatentSeries(RandomWalk(); around_average = true)
    averaged(generation_time; rt = average_walk, options...) = IDModel(
        Renewal(;
            generation_time, rt, initialisation = Normal(log(20.0), 0.3),
            around_average = true, options...
        ),
        NegativeBinomialError()
    )

    # --- coupled / stratified 'patch' models (the patch-models tutorial) -----
    # Stratified latent seams (2-D `Dims{2}` shapes): a shared `RandomWalk` with
    # partially pooled per-stratum deviations (`Stratify`), and fully
    # independent
    # per-stratum paths (`Replicate`).
    strat_lat = as_turing_model(
        Stratify(
            LatentSeries(RandomWalk()),
            Hierarchy(; across = IID(Normal(0.0, 0.3)))
        ),
        (3, 8)
    )
    repl_lat = as_turing_model(
        Replicate(LatentSeries(RandomWalk()); n_strata = 3), (3, 8)
    )
    # A fixed diagonally-dominant off-diagonal coupling matrix and a `Gravity`
    # operator with inferred exponent priors, the two `mixing` choices.
    patch_K = [
        1.0 0.1 0.05
        0.1 1.0 0.1
        0.05 0.1 1.0
    ]
    patch_pop = [1.0e5, 5.0e4, 2.0e5]
    patch_dist = [
        0.0 10.0 30.0
        10.0 0.0 25.0
        30.0 25.0 0.0
    ]
    rt_process = Stratify(
        LatentSeries(RandomWalk()),
        Hierarchy(; across = IID(Normal(0.0, 0.3)))
    )
    # Stratified `Renewal` posteriors over a 3-stratum x 12-time panel:
    # independent patches, shared/partially-pooled `R_t`, fixed `K` mixing,
    # `Gravity` mixing, and stratified exogenous `ImportedCases`.
    strat_panel = (3, 8)
    patch_independent = IDModel(
        Renewal(;
            generation_time = gen_int,
            rt = Replicate(LatentSeries(RandomWalk()); n_strata = 3),
            initialisation = Normal(log(50.0), 0.2)
        ),
        PoissonError()
    )
    patch_pooled = IDModel(
        Renewal(;
            generation_time = gen_int, rt = rt_process,
            initialisation = Normal(log(50.0), 0.2)
        ),
        PoissonError()
    )
    # The same strata, each observed as a stream of one template.
    patch_template = IDModel(
        patch_pooled.infection_model, SplitObservations(PoissonError())
    )
    patch_mixk = IDModel(
        Renewal(;
            generation_time = gen_int, rt = rt_process,
            initialisation = Normal(log(50.0), 0.2), mixing = patch_K
        ),
        PoissonError()
    )
    patch_mixg = IDModel(
        Renewal(;
            generation_time = gen_int, rt = rt_process,
            initialisation = Normal(log(50.0), 0.2),
            mixing = Gravity(
                patch_pop, patch_dist;
                α = truncated(Normal(0, 1.25); lower = 0),
                β = truncated(Normal(0, 1.25); lower = 0),
                γ = truncated(Normal(0, 2.51); lower = 0)
            )
        ),
        PoissonError()
    )
    patch_imports = IDModel(
        Renewal(
            gen_int, ImportedCases(
                Stratify(FixedIntercept(-2.0), IID(Normal(0.0, 0.3)))
            );
            rt = rt_process, initialisation = Normal(log(50.0), 0.2)
        ),
        PoissonError()
    )
    # Noise of its own for each stratum.
    patch_noise = IDModel(
        Renewal(
            gen_int, InfectionNoise(); rt = rt_process,
            initialisation = Normal(log(50.0), 0.2)
        ),
        PoissonError()
    )
    # A seed for each stratum, all from one prior.
    patch_seeds = IDModel(
        DirectInfections(;
            Z = rt_process,
            initialisation = filldist(
                truncated(Normal(3.0, 0.5); lower = 0), strat_panel[1]
            )
        ),
        PoissonError()
    )
    y_noise = sim(patch_noise, strat_panel, 124)
    y_seeds = sim(patch_seeds, strat_panel, 125)
    y_independent = sim(patch_independent, strat_panel, 119)
    y_pooled = sim(patch_pooled, strat_panel, 120)
    y_mixk = sim(patch_mixk, strat_panel, 121)
    y_mixg = sim(patch_mixg, strat_panel, 122)
    y_imports = sim(patch_imports, strat_panel, 123)

    return [
        # latent-process log-joints
        ("RandomWalk latent logjoint", rw),
        ("AR latent logjoint", ar),
        ("ARIMA latent logjoint", arima),
        ("AR latent with mixed priors logjoint", mixed_ar),
        ("HilbertSpaceGP latent logjoint", hsgp),
        ("HilbertSpaceGP Matern latent logjoint", hsgp_matern),
        ("HilbertSpaceGP long length scale logjoint", hsgp_long),
        ("ExactGP latent logjoint", exactgp),
        ("MA latent logjoint", ma),
        ("MA random walk coefficient logjoint", ma_walk),
        ("HierarchicalNormal latent logjoint", hier),
        ("Differenced GP latent logjoint", diffgp),
        ("BroadcastLatentModel day-of-week latent logjoint", bdow),
        ("BroadcastLatentModel weekly latent logjoint", bweek),
        ("ConcatLatentModels latent logjoint", concat),
        ("CombineLatentModels latent logjoint", combine),
        ("Hierarchy latent logjoint", hierarchy),
        # prior slots
        ("AR vector-prior latent logjoint", ar_vec),
        ("AR latent-model-as-prior latent logjoint", ar_lat),
        # infection posteriors
        (
            "DirectInfections+Poisson posterior",
            as_turing_model(direct, y_direct, n),
        ),
        (
            "Renewal+NegativeBinomial posterior",
            as_turing_model(renewal, y_renewal, n),
        ),
        (
            "Renewal+ImportedCases posterior",
            as_turing_model(modifiers, y_modifiers, n),
        ),
        (
            "ExpGrowthRate+Poisson posterior",
            as_turing_model(egr, y_egr, n),
        ),
        (
            "StochasticRenewal+NegativeBinomial posterior",
            as_turing_model(centred_noise, y_centred, n),
        ),
        (
            "Renewal+InfectionNoise posterior",
            as_turing_model(noncentred_noise, y_noncentred, n),
        ),
        (
            "StochasticRenewal+SusceptibleDepletion posterior",
            as_turing_model(centred_pool, y_centred, n),
        ),
        (
            "Renewal+InfectionNoise+SusceptibleDepletion posterior",
            as_turing_model(noncentred_pool, y_noncentred, n),
        ),
        # nowcasting
        (
            "Renewal+RightTruncate nowcast posterior",
            as_turing_model(nowcast, y_nowcast, n),
        ),
        (
            "Renewal+ReportTriangle posterior",
            as_turing_model(triangle, y_triangle, n),
        ),
        (
            "Renewal+RightTruncate uncertain delay posterior",
            as_turing_model(nowcast_udelay, y_nowcast_udelay, n),
        ),
        (
            "Renewal+ReportTriangle time-varying delay posterior",
            as_turing_model(triangle_tvdelay, y_triangle_tvdelay, n),
        ),
        (
            "Renewal+RightTruncate report day effects posterior",
            as_turing_model(nowcast_effects, y_nowcast_effects, n),
        ),
        (
            "Renewal+RightTruncate report day effects short delay posterior",
            as_turing_model(nowcast_short_delay, y_nowcast_effects, n),
        ),
        (
            "Renewal+ReportTriangle report day effects posterior",
            as_turing_model(triangle_effects, y_triangle_effects, n),
        ),
        # observation modifiers / error families
        (
            "Renewal+LatentDelay posterior",
            as_turing_model(latdelay, y_latdelay, n),
        ),
        (
            "DirectInfections+Aggregate effect by window posterior",
            as_turing_model(aggregate_effect, fill(4, 24), 24),
        ),
        (
            "Renewal+weekly effects from the first observation posterior",
            as_turing_model(weekly, y_weekly, 14),
        ),
        (
            "Renewal+UncertainLatentDelay posterior",
            as_turing_model(udelay, y_udelay, n),
        ),
        (
            "Renewal+TimeVaryingLatentDelay posterior",
            as_turing_model(tvdelay, y_tvdelay, n),
        ),
        (
            "Renewal+UncertainGenInterval posterior",
            as_turing_model(ugen, y_ugen, n),
        ),
        (
            "DirectInfections+Ascertainment day-of-week posterior",
            as_turing_model(ascert, y_ascert, 14),
        ),
        (
            "DirectInfections+Aggregate posterior",
            as_turing_model(aggregate, y_aggregate, 14),
        ),
        (
            "DirectInfections+PartiallyMissing posterior",
            as_turing_model(partialmiss, y_partialmiss, n),
        ),
        (
            "DirectInfections+TransformObservation posterior",
            as_turing_model(transobs, y_transobs, n),
        ),
        (
            "DirectInfections+NormalError posterior",
            as_turing_model(normalobs, y_normalobs, n),
        ),
        (
            "DirectInfections+RecordExpected posterior",
            as_turing_model(recordexp, y_recordexp, n),
        ),
        (
            "DirectInfections+PrefixModifiers posterior",
            as_turing_model(prefixmods, y_prefixmods, n),
        ),
        (
            "BinomialError ascertainment posterior",
            as_turing_model(binom_obs, (y = y_binom, N = N_b), Ybase_b),
        ),
        # unified SplitObservations observation composition
        (
            "Renewal+SplitObservations cascade posterior",
            as_turing_model(split, y_split, n),
        ),
        # coupled / stratified 'patch' models (the patch-models tutorial)
        ("Stratify latent logjoint", strat_lat),
        ("Replicate latent logjoint", repl_lat),
        (
            "Renewal+IndependentPatches posterior",
            as_turing_model(patch_independent, y_independent, strat_panel),
        ),
        (
            "Renewal+StratifiedRt posterior",
            as_turing_model(patch_pooled, y_pooled, strat_panel),
        ),
        (
            "Renewal+SplitObservations template posterior",
            as_turing_model(
                patch_template, reshape(y_pooled, strat_panel), strat_panel
            ),
        ),
        (
            "Renewal+FixedMixingK posterior",
            as_turing_model(patch_mixk, y_mixk, strat_panel),
        ),
        (
            "Renewal+GravityMixing posterior",
            as_turing_model(patch_mixg, y_mixg, strat_panel),
        ),
        (
            "Renewal+StratifiedImportedCases posterior",
            as_turing_model(patch_imports, y_imports, strat_panel),
        ),
        (
            "Renewal+StratifiedInfectionNoise posterior",
            as_turing_model(patch_noise, y_noise, strat_panel),
        ),
        # ODE infection family
        (
            "SIR ODEProcess+Poisson posterior",
            as_turing_model(sir, y_sir, 8),
        ),
        # CombineInfections + matrix-weight SplitObservations/StrataMap
        (
            "CombineInfections+SplitObservations many-to-one posterior",
            as_turing_model(combine_strata, y_combine, 10),
        ),
        # SusceptibleDepletion alone
        (
            "Renewal+SusceptibleDepletion posterior",
            as_turing_model(deplete_only, y_deplete, n),
        ),
        # per-pair generation interval mixing
        (
            "Renewal+PairwiseGenInt mixing posterior",
            as_turing_model(pairwise, y_pairwise, (2, 8)),
        ),
        # uncertain delays from families with their own cdf gradients
        (
            "Renewal+UncertainDelay Gamma posterior",
            as_turing_model(delayed(gamma_delay), y_gamma_delay, n),
        ),
        (
            "Renewal+UncertainDelay Weibull posterior",
            as_turing_model(delayed(weibull_delay), y_weibull_delay, n),
        ),
        (
            "Renewal+UncertainGenInterval Gamma posterior",
            as_turing_model(generated(gamma_delay), y_gamma_gen, n),
        ),
        (
            "Renewal+UncertainGenInterval Weibull posterior",
            as_turing_model(generated(weibull_delay), y_weibull_gen, n),
        ),
        (_FAR_OUT.name, as_turing_model(centred_far, y_far, 20)),
        (
            "StochasticRenewal same day posterior",
            as_turing_model(day_centred, y_centred, n),
        ),
        (
            "Renewal+InfectionNoise same day posterior",
            as_turing_model(day_noncentred, y_noncentred, n),
        ),
        (
            "Renewal+FixedMixingK same day posterior",
            as_turing_model(day_mixing, reshape([5:20;], 2, 8), (2, 8)),
        ),
        # an event tree, with counts and alone
        (
            "DirectInfections+ObservedEvents counts and records posterior",
            as_turing_model(
                counts_and_records,
                (report = [8, 12, 9, 15, 14, 18, 16, 21], records = reports), 8
            ),
        ),
        (
            "ObservedEvents outcomes posterior",
            as_turing_model(outcomes, (records = admitted,), missing),
        ),
        # one prior for several values
        ("AR(2) latent logjoint", as_turing_model(LatentSeries(AR(2)), n)),
        ("AR(3) latent logjoint", as_turing_model(LatentSeries(AR(3)), n)),
        ("MA(2) latent logjoint", as_turing_model(LatentSeries(MA(2)), n)),
        (
            "DirectInfections+a seed for each stratum posterior",
            as_turing_model(patch_seeds, y_seeds, strat_panel),
        ),
        # noise families other than the default
        (
            "StochasticRenewal+Gamma noise posterior",
            as_turing_model(gamma_noise, y_gamma, n),
        ),
        (
            _NORMAL_NOISE,
            as_turing_model(normal_noise, y_normal, n),
        ),
        # a report that did not arrive, in a series of reporting windows
        (
            "DirectInfections+Aggregate partially-missing posterior",
            as_turing_model(aggregate_gap, y_aggregate_gap, 14),
        ),
        (
            "Aggregate with a gap, read by another model",
            _reads_aggregate(Aggregate(NormalError(), [0, 2])),
        ),
        # a sampler moves the average of the series
        (
            "RandomWalk around its average latent logjoint",
            as_turing_model(
                LatentSeries(RandomWalk(); around_average = true), n
            ),
        ),
        (
            "ARIMA around its average latent logjoint",
            as_turing_model(
                LatentSeries(ARIMA(2, 1, 1); around_average = true), n
            ),
        ),
        # and the average of the infections
        (
            "Renewal around its averages uncertain generation-time posterior",
            as_turing_model(
                averaged(ugen.infection_model.generation_time), y_ugen, n
            ),
        ),
        (
            "Renewal around its averages mixing strata posterior",
            as_turing_model(
                averaged(
                    gen_int; mixing = K_mix,
                    rt = Stratify(average_walk, Hierarchy())
                ), y_pairwise, (2, 8)
            ),
        ),
    ]
end

@doc """
    scenarios(; with_reference = false, category = :marginal)

The AD gradient scenarios — each a `DIT.Scenario{:gradient, :out}` over a real
package log-density (a latent process prior log-joint, or a composed
`IDModel` posterior conditioned on simulated data). When
`with_reference = true` each scenario carries its ForwardDiff reference gradient
in `res1`. `category` selects a group: `:marginal` is every scenario,
`:strict` the ones strict Enzyme differentiates and `:dynamicppl` the rest.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    category in (:marginal, :strict, :dynamicppl) || throw(
        ArgumentError("unknown scenario category $category")
    )
    out = DIT.Scenario{:gradient, :out}[]
    for (i, (name, model)) in enumerate(_models())
        _in_category(name, category) || continue
        f, θ0, _ = _logdensity(model; seed = i)
        name == _FAR_OUT.name && (θ0 = _FAR_OUT.point)
        name == _NORMAL_NOISE && (θ0 = _prior_draw(model))
        ref = with_reference ?
            DifferentiationInterface.gradient(f, AutoForwardDiff(), θ0) :
            nothing
        push!(
            out,
            DIT.Scenario{:gradient, :out}(f, θ0; name = name, res1 = ref)
        )
    end
    return out
end

# Scenarios that pass Enzyme in strict mode, forward and reverse.
# Every other scenario is a DynamicPPL model that holds a vector of priors in
# its arguments and returns a freshly allocated array, which strict Enzyme
# rejects with `EnzymeRuntimeActivityError`.
# The `"... (runtime activity)"` backends use the shared exception in
# EpiAwareADTools for those, and the reproduction is on the strict-Enzyme issue
# (https://github.com/EpiAware/ComposableTuringIDModels.jl/issues/491).
const _STRICT_ENZYME_SCENARIOS = Set(
    [
        "RandomWalk latent logjoint",
        "AR latent logjoint",
        "HierarchicalNormal latent logjoint",
        "BroadcastLatentModel day-of-week latent logjoint",
        "BroadcastLatentModel weekly latent logjoint",
        "Hierarchy latent logjoint",
        "AR latent-model-as-prior latent logjoint",
        "DirectInfections+Poisson posterior",
        "ExpGrowthRate+Poisson posterior",
        "DirectInfections+Aggregate posterior",
        "DirectInfections+TransformObservation posterior",
        "DirectInfections+RecordExpected posterior",
        "BinomialError ascertainment posterior",
        "Stratify latent logjoint",
        "Replicate latent logjoint",
    ]
)

function _in_category(name, category::Symbol)
    category === :marginal && return true
    strict = name in _STRICT_ENZYME_SCENARIOS
    return category === :strict ? strict : !strict
end

# Models the sampling smoke test drives, named as in `_models()`. Every extra
# entry costs a NUTS run in each of the seven per-backend CI jobs, and the
# failures this guards against need a sustained sampler loop rather than model
# variety.
const _SAMPLING_MODEL_NAMES = [
    "Renewal+NegativeBinomial posterior", "SIR ODEProcess+Poisson posterior",
]

# A backend can survive one ensemble strategy and not the other, so each is its
# own scenario.
const _SAMPLING_ENSEMBLES = (
    ("MCMCSerial", MCMCSerial()), ("MCMCThreads", MCMCThreads()),
)

# The NUTS budget shared by every sampling scenario. `ndraws` is per chain and
# `nadapts` warm-up steps are discarded ahead of them. The budget is small and
# `max_depth` is capped because the question is whether the sampler loop
# survives the backend, not whether it recovers anything.
const _SAMPLING_BUDGET = (;
    nchains = 2, ndraws = 10, nadapts = 25, max_depth = 4,
    target_acceptance = 0.8,
)

@doc """
    sampling_scenarios()

The NUTS sampling smoke scenarios, as `(; name, model_name, model, ensemble,
budget)` named tuples, each pairing a composed model from the gradient registry
with the ensemble strategy and the NUTS budget that sample it.

There is one scenario per model and ensemble strategy, named for the model's
gradient scenario with the strategy appended. A backend that samples correctly
under one strategy and not the other is then recorded precisely, and a sampling
entry in [`backend_broken_scenarios`](@ref) or [`backend_skip_scenarios`](@ref)
never collides with the gradient scenario of the same model. `model_name` is
that gradient scenario's name, so a backend listed as broken on the gradient is
also treated as broken on the sampling built from it.
"""
function sampling_scenarios()
    models = Dict(_models())
    out = NamedTuple[]
    for name in _SAMPLING_MODEL_NAMES
        haskey(models, name) || error(
            "sampling scenario \"" * name * "\" names no model in the " *
                "registry; keep `_SAMPLING_MODEL_NAMES` in step with " *
                "`_models()`."
        )
        for (label, ensemble) in _SAMPLING_ENSEMBLES
            push!(
                out, (
                    name = name * " (" * label * ")",
                    model_name = name,
                    model = models[name],
                    ensemble = ensemble,
                    budget = _SAMPLING_BUDGET,
                )
            )
        end
    end
    return out
end

@doc """
    backends()

The AD backends exercised against the scenarios, as `(; name, backend)` named
tuples: ForwardDiff (the reference), ReverseDiff (compiled), ReverseDiff (tape),
Mooncake reverse, Mooncake forward, Enzyme reverse, and Enzyme forward — the
full seven-backend matrix `ad.yaml` runs in CI. Failures are recorded in
[`backend_broken_scenarios`](@ref) rather than by trimming this list.
"""
function backends()
    return [
        (name = "ForwardDiff", backend = _forwarddiff()),
        (name = "ReverseDiff (compiled)", backend = _reversediff_compiled()),
        (name = "ReverseDiff (tape)", backend = _reversediff()),
        (name = "Mooncake reverse", backend = _mooncake()),
        (name = "Mooncake forward", backend = _mooncake_forward()),
        (name = "Enzyme reverse", backend = _enzyme()),
        (name = "Enzyme forward", backend = _enzyme_forward()),
        (
            name = "Enzyme reverse (runtime activity)",
            backend = _enzyme_runtime_activity(:Reverse),
        ),
        (
            name = "Enzyme forward (runtime activity)",
            backend = _enzyme_runtime_activity(:Forward),
        ),
    ]
end

# Backend constructors are written so that loading a backend package is only
# required when that backend is actually requested (the AD env loads them all,
# but this keeps the registry importable without every backend present).
_forwarddiff() = AutoForwardDiff()
function _reversediff_compiled()
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    return ADTypes.AutoReverseDiff(; compile = true)
end
function _reversediff()
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    return ADTypes.AutoReverseDiff(; compile = false)
end
function _mooncake()
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    return ADTypes.AutoMooncake(; config = nothing)
end
function _mooncake_forward()
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    return ADTypes.AutoMooncakeForward(; config = nothing)
end
function _enzyme()
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    Enzyme = Base.require(
        Base.PkgId(
            Base.UUID("7da242da-08ed-463a-9acd-ee780be4f1d9"), "Enzyme"
        )
    )
    # `function_annotation = Enzyme.Const`: the log-density closures carry no
    # derivative data, and without it Enzyme raises `EnzymeMutabilityException`
    # ("argument cannot be proven readonly") on every DynamicPPL log-density.
    return ADTypes.AutoEnzyme(;
        mode = Enzyme.Reverse,
        function_annotation = Enzyme.Const
    )
end
function _enzyme_forward()
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    Enzyme = Base.require(
        Base.PkgId(
            Base.UUID("7da242da-08ed-463a-9acd-ee780be4f1d9"), "Enzyme"
        )
    )
    # Same `function_annotation = Enzyme.Const` rationale as `_enzyme()`,
    # forward mode.
    return ADTypes.AutoEnzyme(;
        mode = Enzyme.Forward,
        function_annotation = Enzyme.Const
    )
end

# The shared exception for DynamicPPL models, from EpiAwareADTools.
function _enzyme_runtime_activity(direction::Symbol)
    ADTypes = Base.require(
        Base.PkgId(
            Base.UUID("47edcb42-4c32-4615-8424-f2b9edc5f35b"), "ADTypes"
        )
    )
    Enzyme = Base.require(
        Base.PkgId(
            Base.UUID("7da242da-08ed-463a-9acd-ee780be4f1d9"), "Enzyme"
        )
    )
    ADTools = Base.require(
        Base.PkgId(
            Base.UUID("908e2895-a690-4874-a954-ca006cb9734d"),
            "EpiAwareADTools"
        )
    )
    mode = getfield(Enzyme, direction)
    return ADTypes.AutoEnzyme(;
        mode = ADTools.dynamicppl_runtime_activity(mode),
        function_annotation = Enzyme.Const
    )
end

"Scenario names broken on every backend."
broken_scenario_names() = String[]

@doc """
    backend_broken_scenarios()

Per-backend broken scenario names (`Dict{String, Set{String}}`).

The harness's `check_broken` computes the pass/fail boolean itself and only
falls back to `@test_broken` when a listed scenario actually fails, so
over-listing is safe and under-listing reds CI. Listing every scenario for a
backend is not safe in a different sense: it empties the set the full
correctness sweep runs over, so that backend stops being tested.

Add an entry only with a measured failure.
"""
function backend_broken_scenarios()
    return Dict{String, Set{String}}()
end

@doc """
    replay_points()

The points to replay a compiled tape at, for a scenario that cannot use the
harness's own.

They are the harness's points with a shift of 0.8 in every element in place of
its 1.2.
The larger shift takes the infections of this scenario to about 1e306, where the
density is finite and its slope overflows in any backend.
"""
function replay_points()
    name = "Renewal+UncertainLatentDelay posterior"
    x = only(s.x for s in scenarios() if s.name == name)
    points = [x .+ d for d in (0.4, -0.4, 0.8, -1.2, 2.5, -2.5)]
    append!(points, [x .* m for m in (0.1, 0.3, 3, 10)])
    for i in 1:6, d in (1.5, -1.5, 0.3, -0.3)
        y = copy(x)
        y[i] += d
        push!(points, y)
    end
    return Dict(name => points)
end

@doc """
    backend_skip_scenarios()

Per-backend scenario names too unstable to even run (`Dict{String,
Set{String}}`), because they segfault or hang rather than fail.

This is where a backend whose sampling smoke run kills the process belongs. A
sampling scenario carries its ensemble strategy in its name (see
[`sampling_scenarios`](@ref)), so listing one leaves the same model's gradient
scenario running.

Add an entry only with a measured failure.
"""
backend_skip_scenarios() = Dict{String, Set{String}}()

end # module ADFixtures
