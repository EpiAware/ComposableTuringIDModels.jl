# Prefix-the-variables latent modifier, via `DynamicPPL.prefix`.

@doc raw"""
Wrap an inner latent model so its sampled variables are prefixed with `prefix`.

The inner model is prefixed with `DynamicPPL.prefix` before being sampled as a
submodel, so its variables appear as `prefix.varname`.

# Arguments

  - `model`: the inner latent model.
  - `n`: the shape to generate — a length or an `(n_strata, n_time)` shape,
    whatever the inner model accepts.

# Examples
```jldoctest PrefixLatentModel; output = false
using ComposableTuringIDModels
pm = PrefixLatentModel(; model = HierarchicalNormal(), prefix = "Test")
rand(as_turing_model(pm, 10))
nothing
# output
```

The `model` slot takes a raw component: a latent model, or a `Distribution` (or a
vector of them).

## Fields

  - `model`: the latent model to prefix.
  - `prefix`: the string prefix applied to the inner model's variables.
"""
struct PrefixLatentModel{M <: PriorLike, P <: String, S} <:
    AbstractPriorModel
    "The latent model."
    model::M
    "The prefix for the latent model."
    prefix::P

    # The prefix is also kept in the type, as the symbol `S`, because
    # `DynamicPPL.prefix` only infers a concrete model type from a `Val` or a
    # `VarName` and not from a run-time `String`.
    function PrefixLatentModel(model::M, prefix::P) where {M, P <: String}
        return new{M, P, Symbol(prefix)}(model, prefix)
    end
end

function PrefixLatentModel(; model, prefix)
    return PrefixLatentModel(model, prefix)
end

_prefix_name(::PrefixLatentModel{M, P, S}) where {M, P, S} = Val(S)

# `PrefixLatentModel` wraps whatever its inner model returns, so it serves both
# a length-`n` path and an `(n_strata, n_time)` shape.
# The two methods below delegate to one shared `@model`, which avoids a dispatch
# ambiguity against the `AbstractPriorModel`/`Dims{2}` guard.
@model function _prefix_latent(model::PrefixLatentModel, n)
    submodel ~ to_submodel(
        prefix(as_turing_model(model.model, n), _prefix_name(model)), false
    )
    return submodel
end
as_turing_model(model::PrefixLatentModel, n::Int) = _prefix_latent(model, n)
as_turing_model(model::PrefixLatentModel, n::Dims{2}) = _prefix_latent(model, n)

# Widen a raw prior into a path and namespace it under `prefix`, for the
# components that own a prefix slot and store the prior already wrapped.
# Idempotent, so the same call serves the public constructor and a rebuild.
# The slot's prefix is the single place its name is set, so a
# `PrefixLatentModel` put in the slot is re-prefixed to it rather than nested
# under it.
function _prefixed_path(model, prefix::AbstractString)
    prefix == "" && return path_prior(model)
    return PrefixLatentModel(path_prior(model), prefix)
end

function _prefixed_path(model::PrefixLatentModel, prefix::AbstractString)
    # A `PrefixLatentModel` holds a `PriorLike`, so unwrapping one can uncover a
    # bare `Distribution` the slot still has to widen.
    prefix == "" && return path_prior(model.model)
    prefix == model.prefix && return model
    return PrefixLatentModel(path_prior(model.model), prefix)
end
