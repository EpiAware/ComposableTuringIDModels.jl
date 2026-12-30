@doc raw"""
Composable probabilistic infectious disease modelling in Julia.

`ComposableTuringIDModels` builds epidemiological models from small, reusable
components — infection processes (each owning its own latent parameter process)
and observation models — each turned into a `Turing`/`DynamicPPL` model by the
single generic constructor [`as_turing_model`](@ref). Components compose by
sampling one another as submodels, so a full model is assembled rather than
hand-written.

This package is **ported and adapted** from the open-source, Apache-2.0 licensed
`EpiAware` package; see the `NOTICE` file for attribution.

# Examples
```jldoctest; output = false
using ComposableTuringIDModels, Distributions
using ComposableTimeSeries: RandomWalk
model = IDModel(
    DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal()),
    PoissonError())
rand(as_turing_model(model, missing, 20))
nothing
# output
```
"""
module ComposableTuringIDModels

# Distributions and Turing are deliberately not blanket-reexported, so users
# write `using ComposableTuringIDModels, Distributions, Turing`.
# Only the names the package itself uses or extends are imported below.

using DynamicPPL: DynamicPPL, @model, to_submodel, prefix, returned,
    filldist, predict
using DynamicPPL.Bijectors: Bijectors
using FlexiChains: FlexiChains
# Loading CensoredDistributions activates the ComposableRecurrences extension
# that builds the masses of a continuous delay.
using CensoredDistributions: CensoredDistributions
# The renewal and delay recursions run on ComposableRecurrences.
# Its modifiers and helpers are public but not exported, so they are qualified
# through `CR`.
using ComposableRecurrences: ComposableRecurrences, Recurrence, Convolution,
    TimeVarying, PerStratum, Pairwise
const CR = ComposableRecurrences
# `LatentSeries` runs these blocks. Their names clash with other packages, so
# they are qualified through `TS`.
using ComposableTimeSeries: ComposableTimeSeries
import ComposableTimeSeries: forecast
const TS = ComposableTimeSeries
using TransformVariables: dimension
# `Accessors` and `rewrap` rebuild a component through
# `ConstructionBase.constructorof`. No component here declares one. `rewrap`'s
# docstring says what a derived field needs instead.
using ConstructionBase: ConstructionBase
using LinearAlgebra: cholesky, Symmetric, I
using LogExpFunctions: softmax, xexpy, log1pexp, log1pmx
using OrdinaryDiffEqRosenbrock: Rodas5P
using OrdinaryDiffEqVerner: AutoVern7
using Random: AbstractRNG, randexp, default_rng

# `ReportTriangle` accepts reports as a long-form table of rows.
using Tables: rowtable

# Distributions names used (and, for many, extended) by the package, imported
# explicitly (not reexported).
using Distributions: Distributions, Distribution, Sampleable,
    UnivariateDistribution, DiscreteUnivariateDistribution,
    MultivariateDistribution, ContinuousMultivariateDistribution,
    ContinuousUnivariateDistribution, ContinuousDistribution,
    Normal, LogNormal, Poisson, NegativeBinomial, Binomial, Beta, Gamma,
    truncated,
    cdf, ccdf, logcdf, logccdf, logpdf, quantile,
    params, mean, std, mode,
    product_distribution
using Statistics: Statistics

# `reparameterise` solves a `(mean, sd)` pair for a family's native parameters,
# `to_native` is the same solve without the validity check,
# and `valid_moments` is the per-family predicate that says whether it can.
using ReparameterisedDistributions: Reparameterised, reparameterise, to_native,
    valid_moments
using ReproductionNumber: growth_rate, GrowthRate
using ModifiedDistributions: apply_hazard_effects
using SciMLBase: SciMLBase, AbstractSciMLSolution, ODEProblem, ODEFunction,
    ReturnCode, build_solution, remake, solve, successful_retcode

# --- core architecture ---
export as_turing_model, as_turing_submodel

# --- utilities and distributions ---
# Censoring comes from CensoredDistributions.jl and is not re-exported here.
export SafePoisson, SafeNegativeBinomial, NegativeBinomialMeanClust

# --- latent models ---
export LatentSeries, HierarchicalNormal, FixedIntercept, HilbertSpaceGP,
    ExactGP

# --- latent modifiers / manipulators / broadcasting ---
export TransformLatentModel, PrefixLatentModel, RecordExpectedLatent,
    CombineLatentModels, ConcatLatentModels, BroadcastLatentModel,
    broadcast_dayofweek, broadcast_weekly, broadcast_window

# --- infection models ---
export DirectInfections, ExpGrowthRate, StochasticRenewal, SeedingPath,
    SusceptibleDepletion, ImportedCases, InfectionNoise,
    RecordExpectedInfections
export CombineInfections

# --- ODE compartmental models ---
export SIRParams, SEIRParams, ODEProcess, CatalystODEParams

# --- observation models ---
export PoissonError, NegativeBinomialError, NormalError, LogNormalError,
    ObservationError, BinomialError, LatentDelay, UncertainDelay

# --- observation modifiers / manipulators ---
export Ascertainment, ascertainment_dayofweek, RightTruncate,
    ReportTriangle, ReportingTriangle, ReportEffects,
    PrefixObservationModel,
    RecordExpectedObs, TransformObservationModel

# --- observation composition ---
export SplitObservations, StrataMap, ObservedEvents

# --- observation diagnostics ---
# What data a model needs, and how much of the series its delays consume.
export data_requirements, data_fits, observation_lead_in

# --- composition ---
export IDModel

# --- inference orchestration ---
export IDProblem

# --- public, not exported ---
# Generic component names (`IID`, `Renewal`, `Gravity` and so on) are public so
# a `using` call does not claim them.
# Import the ones you need, for example `using ComposableTuringIDModels: IID`.

# --- extension points ---
# Names a component author implements against but rarely calls.
# Public but not exported, so they are documented and supported without crowding
# the namespace of a `using` call.
# Abstract supertypes and interface checks a component author implements
# against, helpers that sit under the exported constructors, and names that
# collide with common packages (`Null`, `Intercept`, `forecast`, and the
# kernels the Gaussian processes accept).
public Kernel, SqExponentialKernel, Matern32Kernel, Matern52Kernel,
    kernel_matrix, IID, Hierarchy,
    Stratify, Replicate, Renewal, Gravity, gravity, Aggregate,
    InWindow, RepeatEach, RepeatBlock,
    AbstractComposableModel, AbstractPriorModel, AbstractInfectionModel,
    AbstractObservationModel, AbstractObservationErrorModel,
    AbstractMixingModel,
    implements_prior_interface, implements_infection_interface,
    implements_observation_interface,
    generate_observation_error_priors, define_y_t, observation_error,
    broadcast_rule, broadcast_n, equal_dimensions,
    spectral_density, pairwise_generation_time,
    DataRequirements, StreamRequirement,
    Null, Intercept, forecast,
    ModelShape, across_shape, draws_strata, infection_strata,
    observation_streams,
    AbstractRenewalModifier, is_noise,
    resolve_coupling, resolve_modifiers, renewal_recurrence,
    with_expected_infections,
    MissingObservations, concrete_observations, AbstractBroadcastRule,
    at, path_prior, daily_slots,
    wrapped_models, observation_components, rewrap, swap

# --- core architecture ---
include("base/base.jl")
include("base/roles.jl")
include("base/shapes.jl")
include("base/interfaces.jl")
include("base/priors.jl")
include("base/sampled_around.jl")
include("base/moments.jl")
include("base/prettyprinting.jl")

# --- utilities and distributions ---
include("utils/SafeInt.jl")
include("utils/SafePoisson.jl")
include("utils/SafeNegativeBinomial.jl")
include("utils/draw_each.jl")

# --- latent models ---
include("latent_models/models/IID.jl")
include("latent_models/models/HierarchicalNormal.jl")
include("latent_models/models/LatentSeries.jl")
include("latent_models/kernels.jl")
include("latent_models/models/HilbertSpaceGP.jl")
include("latent_models/models/ExactGP.jl")
include("latent_models/models/Intercept.jl")
include("latent_models/models/Null.jl")
include("latent_models/modifiers/TransformLatentModel.jl")
include("latent_models/modifiers/PrefixLatentModel.jl")
include("latent_models/modifiers/RecordExpectedLatent.jl")
include("latent_models/manipulators/CombineLatentModels.jl")
include("latent_models/manipulators/ConcatLatentModels.jl")
include("latent_models/manipulators/Hierarchy.jl")
include("latent_models/manipulators/Stratify.jl")
include("latent_models/manipulators/Replicate.jl")
include("latent_models/manipulators/broadcast/LatentModel.jl")
include("latent_models/manipulators/broadcast/rules.jl")
include("latent_models/manipulators/broadcast/helpers.jl")

# --- infection models ---
include("infection_models/DirectInfections.jl")
include("infection_models/ExpGrowthRate.jl")
include("infection_models/SeedingPath.jl")
include("infection_models/renewal/modifiers.jl")
include("infection_models/renewal/mixing.jl")
include("infection_models/renewal/Gravity.jl")
include("infection_models/renewal/ImportedCases.jl")
include("infection_models/renewal/InfectionNoise.jl")
include("infection_models/Renewal.jl")
include("infection_models/StochasticRenewal.jl")
# `utils.jl` names both renewal models in a method signature, so it follows
# them.
include("infection_models/utils.jl")
include("infection_models/CombineInfections.jl")
include("infection_models/modifiers/RecordExpectedInfections.jl")

# --- ODE compartmental models ---
include("ode/SIRParams.jl")
include("ode/SEIRParams.jl")
include("ode/ODEProcess.jl")
include("ode/CatalystODEParams.jl")

# --- observation models ---
include("observation_models/ObservationErrorModels/methods.jl")
include("observation_models/ObservationErrorModels/PoissonError.jl")
include("observation_models/ObservationErrorModels/NegativeBinomialError.jl")
include("observation_models/ObservationErrorModels/NormalError.jl")
include("observation_models/ObservationErrorModels/ObservationError.jl")
include("observation_models/ObservationErrorModels/BinomialError.jl")
include("observation_models/modifiers/LatentDelay.jl")
include("observation_models/modifiers/ascertainment/Ascertainment.jl")
include("observation_models/modifiers/ascertainment/helpers.jl")
include("observation_models/modifiers/Aggregate.jl")
include("observation_models/modifiers/ReportEffects.jl")
include("observation_models/modifiers/RightTruncate.jl")
include("observation_models/modifiers/ReportTriangle.jl")
include("observation_models/modifiers/PrefixObservationModel.jl")
include("observation_models/modifiers/RecordExpectedObs.jl")
include("observation_models/modifiers/TransformObservationModel.jl")
include("observation_models/SplitObservations.jl")
include("observation_models/ObservedEvents.jl")

# --- composition ---
include("compose.jl")
include("first_observation.jl")

# Included after the composition so it can dispatch on `IDModel` as well as on
# every observation component.
include("observation_models/traversal.jl")

# What data an assembled model needs, read off the traversal seam above.
include("observation_models/requirements.jl")

# --- inference orchestration ---
include("inference/IDProblem.jl")
include("inference/forecast.jl")

end
