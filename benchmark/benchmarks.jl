# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Benchmark suite for ComposableTuringIDModels. Defines a BenchmarkTools
# `BenchmarkGroup`
# named `SUITE` that the managed `run.jl` / `compare.jl` consume.
#
# Groups:
#   "Model evaluation" — building + evaluating representative models: a prior
#       draw (`rand`) and the generated-quantities forward pass (`model()`) for
#       latent processes (AR, RandomWalk) and composed `IDModel`s
#       (DirectInfections+Poisson, Renewal+NegativeBinomial).
#   "Sampling"         — a short NUTS run on a composed model.
#   "AD gradients"     — gradient of a representative log-density across AD
#       backends, keyed `["AD gradients"][scenario][backend]` so `compare.jl`
#       folds it into a per-(scenario × backend) matrix.

using BenchmarkTools
using ComposableTuringIDModels
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk, AR
using Distributions
using Random: MersenneTwister
using Turing: NUTS, sample
import DifferentiationInterface as DI
import ADFixtures
import ForwardDiff, ReverseDiff, Mooncake, Enzyme

const SUITE = BenchmarkGroup()

# --- shared fixtures --------------------------------------------------------

const GEN_INT = [0.2, 0.3, 0.5]
const N = 30

# The representative models, each as a Turing model ready to evaluate. Posterior
# models are conditioned on data simulated from the prior with a fixed seed.
function _eval_models()
    direct = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    renewal = IDModel(
        Renewal(
            ; generation_time = GEN_INT, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        NegativeBinomialError()
    )
    y_direct = as_turing_model(direct, missing, N)(
        MersenneTwister(1)
    ).generated_y_t
    y_renewal = as_turing_model(renewal, missing, N)(
        MersenneTwister(2)
    ).generated_y_t
    return [
        ("AR latent", as_turing_model(LatentSeries(AR(1)), N)),
        ("RandomWalk latent", as_turing_model(LatentSeries(RandomWalk()), N)),
        ("DirectInfections+Poisson", as_turing_model(direct, y_direct, N)),
        ("Renewal+NegativeBinomial", as_turing_model(renewal, y_renewal, N)),
    ]
end

# --- Model evaluation -------------------------------------------------------

let eval_grp = SUITE["Model evaluation"] = BenchmarkGroup()
    for (name, model) in _eval_models()
        eval_grp[name] = BenchmarkGroup()
        # A prior draw (samples every random variable).
        eval_grp[name]["rand"] = @benchmarkable rand($model)
        # The forward pass returning the generated quantities.
        eval_grp[name]["forward"] = @benchmarkable $model()
    end
end

# --- Sampling ---------------------------------------------------------------

let samp_grp = SUITE["Sampling"] = BenchmarkGroup()
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    y = as_turing_model(model, missing, N)(MersenneTwister(3)).generated_y_t
    cond = as_turing_model(model, y, N)
    # A short NUTS run; `seconds` in run.jl caps wall time, and a low draw count
    # keeps this representative without dominating the suite.
    #
    # Both the data and the sampler are seeded. NUTS wall time is driven by
    # leapfrog steps per transition, which depend on the initial point and the
    # adaptation trajectory as well as on the dataset, so seeding the data
    # alone would leave every evaluation running a different chain. The RNG is
    # constructed inside the benchmarked expression so evaluations do not share
    # a mutated stream.
    #
    # This matters because a run whose trial blows past the `seconds` budget
    # collapses to a single timing sample, and AirspeedVelocity's history
    # plotter then errors: its `create_line_plot` tests for the "75" quantile
    # key in the first revision alone, then indexes "25"/"75" on every
    # revision. Seeding removes the variance this benchmark controls; it
    # cannot rule the collapse out, since runner contention alone can blow the
    # budget.
    samp_grp[
        "NUTS (DirectInfections+Poisson, 50 draws)",
    ] = @benchmarkable sample(
        MersenneTwister(4), $cond, NUTS(), 50; progress = false
    )
end

# --- AD gradients -----------------------------------------------------------

# The models and backends of the gradient tests, so a benchmark row and a
# test of the same name are the same thing.
const _AD_SCENARIOS = (
    "AR latent logjoint", "DirectInfections+Poisson posterior",
    "Renewal+NegativeBinomial posterior",
)

let ad_grp = SUITE["AD gradients"] = BenchmarkGroup()
    strict = Set(s.name for s in ADFixtures.scenarios(; category = :strict))
    for scenario in ADFixtures.scenarios()
        scenario.name in _AD_SCENARIOS || continue
        group = ad_grp[scenario.name] = BenchmarkGroup()
        for (; name, backend) in ADFixtures.backends()
            # Plain Enzyme only differentiates the strict scenarios.
            name in ("Enzyme reverse", "Enzyme forward") &&
                !(scenario.name in strict) && continue
            # `prep` is built once; the benchmark times the gradient itself.
            prep = DI.prepare_gradient(scenario.f, backend, scenario.x)
            group[name] = @benchmarkable DI.gradient(
                $(scenario.f), $prep, $backend, $(scenario.x)
            )
        end
    end
end
