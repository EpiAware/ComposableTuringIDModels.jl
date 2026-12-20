# The `as_turing_model` signature each role fixes for its members.
#
#   latent       as_turing_model(m, n)        ⇒ a DynamicPPL.Model
#   infection    as_turing_model(m, n)        ⇒ a DynamicPPL.Model returning at
#                                              least `I_t` and `Z_t`
#   observation  as_turing_model(m, y_t, Y_t) ⇒ a DynamicPPL.Model
#
# The helpers below construct the model but do not sample it, so they are cheap
# conformance checks.

@doc raw"""
Check that `model` satisfies the [`AbstractPriorModel`](@ref) interface: it is a
prior model and `as_turing_model(model, n)` returns a `DynamicPPL.Model`.

Every [`AbstractPriorModel`](@ref) is also an `AbstractPriorModel`, so this holds
for latent models (a latent process used directly as a prior) as well as for any
bespoke prior submodel. A bare `Distribution` is not a prior model (it composes
through [`as_turing_submodel`](@ref) instead), so this returns `false` for one.

# Arguments

  - `model`: the component to check.

# Keyword Arguments

  - `n`: the prior length used for the construction check (default `10`).

# Examples
```jldoctest; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RandomWalk
using ComposableTuringIDModels: implements_prior_interface
implements_prior_interface(RandomWalk())
nothing
# output
```
"""
function implements_prior_interface(model; n::Int = 10)
    model isa AbstractPriorModel || return false
    return as_turing_model(model, n) isa DynamicPPL.Model
end

@doc raw"""
Check that `model` satisfies the [`AbstractInfectionModel`](@ref) interface: it is
an infection model and `as_turing_model(model, n)` returns a `DynamicPPL.Model`.

The infection model owns its latent process internally, so the construction check
passes only a series length `n` (no external latent path).

# Arguments

  - `model`: the component to check.

# Keyword Arguments

  - `n`: the shape argument used for the construction check (default `10`).
    An `Int` draws a length-`n` path.
    A `Dims{2}` (`n_strata, n_time`) draws a `strata x time` matrix.
    Pass the matching value for a component that needs a strata axis.

# Examples
```jldoctest; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
using ComposableTuringIDModels: implements_infection_interface
implements_infection_interface(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal()))
nothing
# output
```
"""
function implements_infection_interface(model; n = 10)
    model isa AbstractInfectionModel || return false
    return as_turing_model(model, n) isa DynamicPPL.Model
end

@doc raw"""
Check that `model` satisfies the [`AbstractObservationModel`](@ref) interface: it
is an observation model and `as_turing_model(model, y_t, Y_t)` returns a
`DynamicPPL.Model`.

# Arguments

  - `model`: the component to check.

# Keyword Arguments

  - `y_t`: the observed series for the construction check (default `missing`,
    i.e. predictive simulation).
  - `Y_t`: the expected-observation series (default `fill(10.0, 10)`).

# Examples
```jldoctest; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: implements_observation_interface
implements_observation_interface(PoissonError())
nothing
# output
```
"""
function implements_observation_interface(
        model; y_t = missing, Y_t = fill(10.0, 10)
    )
    model isa AbstractObservationModel || return false
    return as_turing_model(model, y_t, Y_t) isa DynamicPPL.Model
end
