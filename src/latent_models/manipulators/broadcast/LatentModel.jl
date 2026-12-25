# Broadcasting of a shorter latent process to length `n`.

@doc raw"""
Abstract supertype for broadcast rules used by [`BroadcastLatentModel`](@ref).
A rule defines [`broadcast_n`](@ref) (how long an inner series to generate) and
[`broadcast_rule`](@ref) (how to expand it to length `n`).
"""
abstract type AbstractBroadcastRule end

@doc raw"""
Length of the inner series an [`AbstractBroadcastRule`](@ref) needs to produce a
length-`n` broadcasted series. Each rule implements its own method.

# Arguments

  - `rule`: the [`AbstractBroadcastRule`](@ref).
  - `n`: the length of the broadcasted output series.
  - `period`: the broadcast period.

# Examples
```jldoctest broadcast_n; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach, RepeatBlock
using ComposableTuringIDModels: broadcast_n
broadcast_n(RepeatEach(), 10, 7), broadcast_n(RepeatBlock(), 10, 7)
nothing
# output
```
"""
function broadcast_n end

@doc raw"""
Expand an inner latent series to length `n` under an
[`AbstractBroadcastRule`](@ref). Each rule implements its own method.

# Arguments

  - `rule`: the [`AbstractBroadcastRule`](@ref).
  - `latent`: the inner latent series to expand.
  - `n`: the length of the broadcasted output series.
  - `period`: the broadcast period.

# Examples
```jldoctest broadcast_rule; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(RepeatEach(), [1, 2], 5, 2)
nothing
# output
```
"""
function broadcast_rule end

@doc raw"""
Broadcast a shorter latent process to length `n` under a broadcast rule.

The inner model is generated over the length the rule requires
([`broadcast_n`](@ref)), then expanded to length `n` ([`broadcast_rule`](@ref)).

# Arguments

  - `model`: the [`BroadcastLatentModel`](@ref).
  - `n`: the length of the broadcasted series to generate.

# Examples
```jldoctest BroadcastLatentModel; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach
using ComposableTimeSeries: RandomWalk
each = BroadcastLatentModel(LatentSeries(RandomWalk()), 7, RepeatEach())
rand(as_turing_model(each, 10))
nothing
# output
```

The `model` slot is a length-`n` PATH slot: a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref), giving a constant inner path; a process,
an [`IID`](@ref), or a vector passes through. Use [`IID`](@ref) for `n`
independent draws. It is composed through [`as_turing_submodel`](@ref).

## Fields

  - `model`: the underlying latent model.
  - `period`: the broadcast period.
  - `broadcast_rule`: the [`AbstractBroadcastRule`](@ref) applied.
"""
struct BroadcastLatentModel{
        M <: PriorLike, P <: Integer,
        B <: AbstractBroadcastRule,
    } <: AbstractPriorModel
    "The underlying latent model."
    model::M
    "The period of the broadcast."
    period::P
    "The broadcast rule applied."
    broadcast_rule::B

    function BroadcastLatentModel(
            model, period::Integer,
            broadcast_rule::B
        ) where {B <: AbstractBroadcastRule}
        period > 0 || throw(ArgumentError("period must be greater than 0"))
        # `model` is a length-`n` PATH slot: a bare `Distribution` is wrapped in
        # an `Intercept` (a constant inner path), never left as a scalar.
        wrapped = path_prior(model)
        return new{typeof(wrapped), typeof(period), typeof(broadcast_rule)}(
            wrapped, period, broadcast_rule
        )
    end
end

function BroadcastLatentModel(
        model; period::Integer,
        broadcast_rule::AbstractBroadcastRule
    )
    return BroadcastLatentModel(model, period, broadcast_rule)
end

# How a rule appears in a model tree.
# Built here rather than from `show`, which module-qualifies the name outside
# the package's own scope.
_rule_label(rule::AbstractBroadcastRule) = string(nameof(typeof(rule)))

# What a `BroadcastLatentModel` does is set by its rule rather than by its own
# type, so the tree label carries the rule.
# Without it a day-of-week effect and a windowed effect print identically.
_node_label(m::BroadcastLatentModel) =
    string(nameof(typeof(m)), "(", _rule_label(m.broadcast_rule), ")")

@model function as_turing_model(model::BroadcastLatentModel, n::Int)
    m = broadcast_n(model.broadcast_rule, n, model.period)
    latent_period ~ as_turing_submodel(model.model, m)
    return broadcast_rule(model.broadcast_rule, latent_period, n, model.period)
end
