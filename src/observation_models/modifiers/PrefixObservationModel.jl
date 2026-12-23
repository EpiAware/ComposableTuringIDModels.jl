# Prefix-the-variables observation modifier, via `DynamicPPL.prefix`.

@doc raw"""
Wrap an inner observation model so its sampled variables are prefixed with
`prefix`.

The inner model is prefixed with `DynamicPPL.prefix` before being sampled as a
submodel, so its variables appear as `prefix.varname`.

# Arguments

  - `observation_model`: the [`PrefixObservationModel`](@ref).
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest PrefixObservationModel; output = false
using ComposableTuringIDModels
pm = PrefixObservationModel(; model = PoissonError(), prefix = "Test")
mdl = as_turing_model(pm, missing, fill(10.0, 5))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the inner observation model to prefix.
  - `prefix`: the string prefix applied to the inner model's variables.
"""
struct PrefixObservationModel{
        M <: AbstractObservationModel, P <: String, S,
    } <: AbstractObservationModel
    "The observation model."
    model::M
    "The prefix for the observation model."
    prefix::P

    # The prefix is also kept in the type, as the symbol `S`, because
    # `DynamicPPL.prefix` only infers a concrete model type from a `Val` or a
    # `VarName` and not from a run-time `String`.
    function PrefixObservationModel(model::M, prefix::P) where {M, P <: String}
        return new{M, P, Symbol(prefix)}(model, prefix)
    end
end

function PrefixObservationModel(; model, prefix)
    return PrefixObservationModel(model, prefix)
end

_prefix_name(::PrefixObservationModel{M, P, S}) where {M, P, S} = Val(S)

@model function as_turing_model(
        observation_model::PrefixObservationModel, y_t, Y_t
    )
    # The inner model already returns the uniform `(; y_t, expected)` tuple; the
    # prefix only renames its sampled variables, so pass the return value
    # through.
    submodel ~ to_submodel(
        prefix(
            as_turing_model(observation_model.model, y_t, Y_t),
            _prefix_name(observation_model)
        ), false
    )
    return (; y_t = submodel.y_t, expected = submodel.expected)
end

# The prefix names whatever is inside.
_estimates_delay(::PrefixObservationModel) = false
