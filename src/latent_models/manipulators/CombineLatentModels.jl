# Combine latent models by summing their outputs.

@doc raw"""
Combine several latent models of the same length by summing their outputs.

Each component is generated over the full length `n` and the results are added.
When a non-empty prefix is supplied for a component it is wrapped in a
[`PrefixLatentModel`](@ref) so its variables stay distinct.

# Arguments

  - `latent_models`: the [`CombineLatentModels`](@ref) collection.
  - `n`: the shape to generate — a length or an `(n_strata, n_time)` shape,
    whatever the component models accept.

# Examples
```jldoctest CombineLatentModels; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: AR
using ComposableTuringIDModels: Intercept
combined = CombineLatentModels([Intercept(Normal(2, 0.2)), AR()])
rand(as_turing_model(combined, 10))
nothing
# output
```

## Fields

  - `models`: the tuple of latent models (prefix-wrapped where a prefix is set).
  - `prefixes`: the vector of prefixes, one per model.
"""
struct CombineLatentModels{
        M <: Tuple, P <: AbstractVector{<:String},
    } <: AbstractPriorModel
    "A tuple of latent models."
    models::M
    "A vector of prefixes for the latent models."
    prefixes::P

    function CombineLatentModels(
            models::Union{AbstractVector, Tuple},
            prefixes::P
        ) where {P <: AbstractVector{<:String}}
        length(models) > 1 || throw(
            ArgumentError("At least two models are required")
        )
        length(models) == length(prefixes) || throw(
            DimensionMismatch("The number of models and prefixes must be equal")
        )
        # Each member is a length-`n` path slot, so a bare `Distribution` is
        # wrapped in an `Intercept` before it is namespaced.
        # A tuple, so each member keeps its own concrete type.
        prefix_models = Tuple(
            [_prefixed_path(models[i], prefixes[i]) for i in eachindex(models)]
        )
        return new{typeof(prefix_models), P}(prefix_models, prefixes)
    end
end

function CombineLatentModels(models::Union{AbstractVector, Tuple})
    prefixes = "Combine." .* string.(1:length(models))
    return CombineLatentModels(models, prefixes)
end

_define_draws(:_draw_combined)

# `CombineLatentModels` wraps whatever its member models return, so it serves
# both a length-`n` path and an `(n_strata, n_time)` shape.
# The two methods below delegate to one shared `@model`, which avoids a dispatch
# ambiguity against the `AbstractPriorModel`/`Dims{2}` guard.
_add_latent(total, latent) = total .+ latent

@model function _combine_latents(latent_models::CombineLatentModels, n)
    models = map(m -> as_turing_model(m, n), latent_models.models)
    latents ~ to_submodel(_draw_combined(models), false)
    return foldl(_add_latent, latents; init = fill(0.0, n))
end
function as_turing_model(latent_models::CombineLatentModels, n::Int)
    return _combine_latents(latent_models, n)
end
function as_turing_model(latent_models::CombineLatentModels, n::Dims{2})
    return _combine_latents(latent_models, n)
end
