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
    n = fieldcount(typeof(model))
    fields = ntuple(i -> getfield(model, i), Val(n))
    new = map(x -> _from_first_observation(x, observations), fields)
    all(splat(===), zip(fields, new)) && return model
    return ConstructionBase.constructorof(typeof(model))(new...)
end
# An aggregation reads its windows from the first observation, and what is inside
# it counts windows.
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
# A seeding path has its own steps, before the ones counted here.
_from_first_observation(model::SeedingPath, observations) = model
