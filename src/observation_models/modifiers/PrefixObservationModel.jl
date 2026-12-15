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
@kwdef struct PrefixObservationModel{
        M <: AbstractObservationModel, P <: String,
    } <: AbstractObservationModel
    "The observation model."
    model::M
    "The prefix for the observation model."
    prefix::P
end

@model function as_turing_model(
        observation_model::PrefixObservationModel, y_t, Y_t
    )
    # The inner model already returns the uniform `(; y_t, expected)` tuple; the
    # prefix only renames its sampled variables, so pass the return value
    # through.
    submodel ~ to_submodel(
        prefix(
            as_turing_model(observation_model.model, y_t, Y_t),
            Symbol(observation_model.prefix)
        ), false
    )
    return (; y_t = submodel.y_t, expected = submodel.expected)
end
