# Concatenate latent models along time.

@doc raw"""
Concatenate several latent models along time into one length-`n` series.

The length `n` is partitioned across the component models by `dimension_adaptor`
(default [`equal_dimensions`](@ref)); each component generates its own segment
and the segments are concatenated.

# Arguments

  - `latent_models`: the [`ConcatLatentModels`](@ref) collection.
  - `n`: the total length of the latent series to generate.

# Examples
```jldoctest ConcatLatentModels; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: AR
using ComposableTuringIDModels: Intercept
combined = ConcatLatentModels([Intercept(Normal(2, 0.2)), AR()])
rand(as_turing_model(combined, 10))
nothing
# output
```

## Fields

  - `models`: the vector of latent models (prefix-wrapped where a prefix is set).
  - `no_models`: the number of models in the collection.
  - `dimension_adaptor`: maps `(n, no_models)` to a vector of segment lengths.
  - `prefixes`: the vector of prefixes, one per model.
"""
struct ConcatLatentModels{
        M <: AbstractVector, N <: Int, F <: Function,
        P <: AbstractVector{<:String},
    } <: AbstractPriorModel
    "A vector of latent models."
    models::M
    "The number of models in the collection."
    no_models::N
    "Maps `(n, no_models)` to a vector of per-model segment lengths."
    dimension_adaptor::F
    "A vector of prefixes for the latent models."
    prefixes::P

    function ConcatLatentModels(
            models::AbstractVector, _no_models,
            dimension_adaptor::F, prefixes::P
        ) where {
            F <: Function, P <: AbstractVector{<:String},
        }
        length(models) > 1 || throw(
            ArgumentError("At least two models are required")
        )
        # The count is read off `models` rather than taken, which keeps every
        # construction path agreeing on it. See `rewrap`'s docstring.
        no_models = length(models)
        check_dim = dimension_adaptor(no_models, no_models)
        typeof(check_dim) <: AbstractVector{Int} || throw(
            ArgumentError(
                "Output of dimension_adaptor must be a vector of " *
                    "integers"
            )
        )
        length(check_dim) == no_models || throw(
            DimensionMismatch(
                "The vector of dimensions must have the same length " *
                    "as the number of models"
            )
        )
        length(prefixes) == no_models || throw(
            DimensionMismatch("The number of models and prefixes must be equal")
        )
        # Each member is a length-`n` segment path slot, so a bare
        # `Distribution` is wrapped in an `Intercept` before it is namespaced.
        prefix_models = [
            _prefixed_path(models[i], prefixes[i]) for i in eachindex(models)
        ]
        return new{
            AbstractVector, Int, Function,
            AbstractVector{<:String},
        }(
            prefix_models, no_models, dimension_adaptor, prefixes
        )
    end
end

function ConcatLatentModels(
        models::AbstractVector, dimension_adaptor::Function;
        prefixes = nothing
    )
    no_models = length(models)
    if isnothing(prefixes)
        prefixes = "Concat." .* string.(1:no_models)
    end
    return ConcatLatentModels(models, no_models, dimension_adaptor, prefixes)
end

function ConcatLatentModels(
        models::AbstractVector;
        dimension_adaptor::Function = equal_dimensions, prefixes = nothing
    )
    return ConcatLatentModels(models, dimension_adaptor; prefixes = prefixes)
end

function ConcatLatentModels(;
        models::AbstractVector,
        dimension_adaptor::Function = equal_dimensions, prefixes = nothing
    )
    return ConcatLatentModels(models, dimension_adaptor; prefixes = prefixes)
end

@doc raw"""
Partition `n` elements into `m` segments of as-equal-as-possible length.

Each segment gets `floor(n / m)`, and the `n mod m` leftover elements are handed
out one apiece to the leading segments. The segment lengths therefore always sum
to exactly `n` (differing by at most one), which is required by
[`ConcatLatentModels`](@ref)'s `sum(dims) == n` check. This is the
default `dimension_adaptor` for [`ConcatLatentModels`](@ref).

# Arguments

  - `n`: the total number of elements.
  - `m`: the number of segments.

# Examples
```jldoctest equal_dimensions; output = false
using ComposableTuringIDModels
ComposableTuringIDModels.equal_dimensions(10, 3)
nothing
# output
```
"""
function equal_dimensions(n::Int, m::Int)::Vector{Int}
    base, r = divrem(n, m)
    return [base + (i <= r ? 1 : 0) for i in 1:m]
end

@model function as_turing_model(latent_models::ConcatLatentModels, n::Int)
    latent_models.no_models < n || throw(
        ArgumentError(
            "The number of latent variables must be greater than " *
                "the number of models"
        )
    )
    dims = latent_models.dimension_adaptor(n, latent_models.no_models)
    all(x -> x > 0, dims) || throw(
        ArgumentError("Non-positive dimensions are not allowed")
    )
    sum(dims) == n || throw(
        ArgumentError("Sum of dimensions must equal the latent dimension")
    )
    final_latent ~ to_submodel(
        _concat_latents(
            latent_models.models, 1, nothing, dims,
            latent_models.no_models
        ), false
    )
    return final_latent
end

@model function _concat_latents(
        models, index::Int, acc_latent, dims::AbstractVector{<:Int},
        n_models::Int,
    )
    if index > n_models
        return acc_latent
    else
        latent ~ as_turing_submodel(models[index], dims[index])
        acc_latent = isnothing(acc_latent) ? latent : vcat(acc_latent, latent)
        updated_latent ~ to_submodel(
            _concat_latents(models, index + 1, acc_latent, dims, n_models),
            false,
        )
        return updated_latent
    end
end
