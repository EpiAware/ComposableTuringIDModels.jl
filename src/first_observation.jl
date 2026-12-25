# Count days, weeks and windows from the first observation.
#
# A model with a delay runs for more steps than it has observations, and the
# extra steps come first.
# An effect counted from the first step would move when a delay is added, so
# `IDModel` passes its number of observations down to every component that
# counts steps.

# A broadcast in a model of `observations` observations.
struct _FromFirstObservation{M <: BroadcastLatentModel} <: AbstractPriorModel
    model::M
    observations::Int
end

@model function as_turing_model(m::_FromFirstObservation, n::Int)
    (; model, period, broadcast_rule) = m.model
    rule, extra = _align_rule(
        broadcast_rule, period, n - m.observations, m.observations
    )
    latent_period ~ as_turing_submodel(
        model, broadcast_n(rule, n + extra, period)
    )
    return _drop_first(
        _broadcast(rule, latent_period, n + extra, period), extra
    )
end

# Named apart from the field `broadcast_rule` that the model above unpacks.
_broadcast(args...) = broadcast_rule(args...)
_drop_first(path, k) = path[(k + 1):end]

# The rule with `before` steps ahead of the first observation, and the number of
# steps to add at the start and then drop.
# `before` is negative for the innovations of a series, which start after its
# starting values.
# A repeating rule starts early enough for a period to begin at the first
# observation.
_align_rule(rule, period, before, observations) = rule, mod(-before, period)
function _align_rule(rule::InWindow, period, before, observations)
    _check_window(rule.window, observations)
    extra = max(-before, 0)
    return InWindow(rule.window .+ (before + extra)), extra
end

@doc raw"""
The fields of a component that hold something running over the days of the
series, as a `Tuple` of names.

An effect that counts days, such as [`broadcast_dayofweek`](@ref), starts at the
first observation of an [`IDModel`](@ref).
It is found by following these fields down from the model.
A field that runs over something else is left out: strata, the windows of a
seeding path, the ages of a reporting curve, or a single level.

A component of your own needs a method only if it can hold such an effect.
Without one, a model that has an effect inside the component raises an error.

# Arguments

  - `model`: a component of a model.

# Examples
A component that doubles another process, and so runs over the same days:

```jldoctest daily_slots; output = false
using ComposableTuringIDModels, DynamicPPL
using ComposableTuringIDModels: AbstractPriorModel
struct Doubled{M} <: AbstractPriorModel
    model::M
end
@model function ComposableTuringIDModels.as_turing_model(m::Doubled, n::Int)
    x ~ as_turing_submodel(m.model, n)
    return 2 .* x
end
ComposableTuringIDModels.daily_slots(::Doubled) = (:model,)
effect = Doubled(broadcast_window(FixedIntercept(1.0), 2:3))
infections = DirectInfections(; Z = effect, initialisation = FixedIntercept(0.0))
as_turing_model(
    IDModel(infections, LatentDelay(PoissonError(), [0.0, 1.0])), missing, 4
)().Z_t
# output
5-element Vector{Float64}:
 0.0
 0.0
 2.0
 2.0
 0.0
```
"""
daily_slots(model) = nothing

daily_slots(::IDModel) = (:infection_model, :observation_model)

daily_slots(::Union{ExactGP, FixedIntercept, HilbertSpaceGP, IID}) = ()
daily_slots(::Union{Intercept, Null, SeedingPath, ReportingPMF}) = ()
# Both parts are drawn once for each group.
daily_slots(::Hierarchy) = ()
daily_slots(::HierarchicalNormal) = (:std,)
daily_slots(::LatentSeries) = (:priors, :ϵ_t)
daily_slots(
    ::Union{
        PrefixLatentModel, RecordExpectedLatent, Replicate,
        TransformLatentModel,
    }
) = (:model,)
daily_slots(::CombineLatentModels) = (:models,)
# `across` has one value for each stratum, unless it asks for the full shape.
daily_slots(model::Stratify) = across_shape(model.across, (1, 1)) isa Tuple ?
    (:shared, :across) : (:shared,)
daily_slots(::UncertainDelay) = (:params,)
daily_slots(::ReportingCDF) = (:cdf,)

daily_slots(::Union{CatalystODEParams, Gravity, SEIRParams, SIRParams}) = ()
daily_slots(::ODEProcess) = ()
daily_slots(::DirectInfections) = (:Z,)
daily_slots(::ExpGrowthRate) = (:rt,)
daily_slots(::Renewal) = (:rt, :modifiers)
daily_slots(::StochasticRenewal) = (:rt, :modifiers, :noise)
daily_slots(::CombineInfections) = (:models,)
daily_slots(::RecordExpectedInfections) = (:model,)
daily_slots(::ImportedCases) = (:importation_rate,)
daily_slots(::InfectionNoise) = (:overdispersion,)
daily_slots(::SusceptibleDepletion) = ()

daily_slots(::Union{BinomialError, PoissonError}) = ()
daily_slots(::LogNormalError) = (:cv,)
daily_slots(::NegativeBinomialError) = (:cluster_factor,)
daily_slots(::NormalError) = (:std,)
daily_slots(::ObservationError) = (:sd,)
daily_slots(::Ascertainment) = (:model, :latent_model)
daily_slots(::LatentDelay) = (:model, :delay)
daily_slots(
    ::Union{
        PrefixObservationModel, RecordExpectedObs, TransformObservationModel,
    }
) = (:model,)
daily_slots(::ReportTriangle) = (:error_model, :delay_model)
# A reporting curve is by age, unless it is built from a delay for each day.
daily_slots(model::RightTruncate) = _by_day(model.cdf_model) ?
    (:model, :cdf_model) : (:model,)
_by_day(::ReportingCDF) = true
_by_day(cdf_model) = false
daily_slots(::SplitObservations) = (:streams,)
daily_slots(::ObservedEvents) = (:counts,)

# Whether anything in `x` counts days.
_counts_days(x) = false
_counts_days(::Union{BroadcastLatentModel, ConcatLatentModels, Aggregate}) =
    true
_counts_days(x::Union{Tuple, NamedTuple, AbstractVector}) =
    any(_counts_days, x)
_counts_days(x::Union{AbstractComposableModel, AbstractRenewalModifier}) =
    any(i -> _counts_days(getfield(x, i)), 1:fieldcount(typeof(x)))

_from_first_observation(x, observations) = x
function _from_first_observation(
        x::Union{Tuple, NamedTuple, AbstractVector}, observations
    )
    new = map(y -> _from_first_observation(y, observations), x)
    return all(splat(===), zip(x, new)) ? x : new
end
# The process inside a broadcast counts periods and not steps, so the walk stops
# here.
function _from_first_observation(model::BroadcastLatentModel, observations)
    return _FromFirstObservation(model, observations)
end
# The steps before the first observation join the first segment.
function _from_first_observation(model::ConcatLatentModels, observations)
    segments = model.dimension_adaptor(observations, model.no_models)
    function adaptor(n, no_models)
        dims = copy(segments)
        dims[1] += n - observations
        return dims
    end
    return ConcatLatentModels(
        map(_from_first_observation, model.models, Tuple(segments)),
        model.no_models, adaptor, model.prefixes
    )
end
function _from_first_observation(
        model::Union{AbstractComposableModel, AbstractRenewalModifier},
        observations
    )
    slots = daily_slots(model)
    if slots === nothing
        _counts_days(model) && _throw_unknown_slots(model)
        return model
    end
    names = fieldnames(typeof(model))
    fields = ntuple(i -> getfield(model, i), Val(length(names)))
    new = map(names, fields) do name, x
        name in slots ? _from_first_observation(x, observations) : x
    end
    all(splat(===), zip(fields, new)) && return model
    return ConstructionBase.constructorof(typeof(model))(new...)
end
function _throw_unknown_slots(model)
    name = nameof(typeof(model))
    throw(
        ArgumentError(
            "a $name holds an effect or an aggregation that counts days, and " *
                "does not say which of its fields run over the days of the " *
                "series. Define " *
                "`ComposableTuringIDModels.daily_slots(::$name)` to return " *
                "their names, such as `(:model,)`."
        )
    )
end
# An aggregation reads its windows from the first observation, and what is
# inside it counts windows.
struct _AggregateObservations{A <: Aggregate} <: AbstractObservationModel
    model::A
    observations::Int
end
function as_turing_model(m::_AggregateObservations, y_t, Y_t)
    return as_turing_model(m.model, _blank_days(y_t, m.observations), Y_t)
end
# A series to simulate can arrive as long as the expected one, which starts
# before the first observation.
_blank_days(::Union{Missing, AbstractVector{Missing}}, n) =
    Vector{Missing}(missing, n)
_blank_days(y_t::NamedTuple, n) = haskey(y_t, :y) ?
    merge(y_t, (; y = _blank_days(y_t.y, n))) : y_t
_blank_days(y_t, n) = y_t
function _from_first_observation(model::Aggregate, observations)
    windows = count(_present_mask(model, observations))
    inner = _from_first_observation(model.model, windows)
    return _AggregateObservations(
        Aggregate(inner, model.aggregation), observations
    )
end
