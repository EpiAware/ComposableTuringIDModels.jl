# The struct and its docstring live in `src/` so `CatalystODEParams` is an
# exported, `@ref`-able public component rather than something users dig out of
# `Base.get_extension`.
# Its fields name no `Catalyst` or `ModelingToolkit` types, so this file has no
# heavy-stack dependency.
# Everything that does need Catalyst lives in
# `ComposableTuringIDModelsCatalystExt`.

@doc raw"""
Declarative, model-agnostic ODE parameter component built from **any** `Catalyst`
`ReactionSystem`, usable as the parameter component of an [`ODEProcess`](@ref) in
place of the hand-coded [`SIRParams`](@ref) / [`SEIRParams`](@ref).

You declare a reaction network and give priors for its initial conditions and
rate parameters; `Catalyst` + `ModelingToolkit` generate the ODE system **and a
symbolic Jacobian** (`jac = true`), so there is no hand-written vector field or
Jacobian to keep in sync, and nothing here is specialised to a particular
compartmental model. Construct it for an SIR network, an SEIR network, or any
other network the same way — only the reactions change.

Each prior is sampled into a flat Turing variable named after its species or
parameter (e.g. `β`, `S`). The place of each value in the problem is found by
name, so the order you give the priors in does not matter. Read the solution by
name too, with a handle taken out of the network first: `infected = rn.I` and
`sol2infs = sol -> sol[infected, :]`.

!!! note "Optional extension"
    The constructor and sampling logic load only when `Catalyst` and
    `ModelingToolkit` are present (`using ComposableTuringIDModels, Catalyst,
    ModelingToolkit`). The heavy symbolic stack stays out of the default
    install; the hand-coded models remain the zero-latency default.
    Constructing a `CatalystODEParams` before loading `Catalyst` raises an
    informative error.

# Arguments

  - `rn`: the `Catalyst` `ReactionSystem` (e.g. from `@reaction_network`).

# Keyword Arguments

  - `tspan`: the ODE solution time span.
  - `u0_priors`: the initial conditions, as symbolic-handle ⇒ spec pairs
    (`[rn.S => Beta(...), rn.R => 0.0, ...]`). Each spec is either a
    `Distribution` (sampled, as a flat variable named after the species) or a
    plain `Real` (a fixed initial value, not sampled). Every species of `rn`
    must appear.
  - `p_priors`: the rate parameters, as symbolic-handle ⇒ spec pairs
    (`[rn.β => LogNormal(...), ...]`), each a `Distribution` (sampled) or a
    fixed `Real`. Every parameter of `rn` must appear.

# Fields

  - `prob`: the `ODEProblem` built from `rn` (auto symbolic Jacobian).
  - `u0_specs`: the name, the prior or fixed value and the place of each species.
  - `p_specs`: the same for each parameter.
  - `species`: the names of the species, in the order of the problem.

# Examples
```julia
using ComposableTuringIDModels, Catalyst, ModelingToolkit
using OrdinaryDiffEq, Distributions
sir = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end
params = CatalystODEParams(sir;
    tspan = (0.0, 30.0),
    u0_priors = [sir.S => Beta(99, 1), sir.I => Beta(1, 99), sir.R => 0.0],
    p_priors = [
        sir.β => LogNormal(log(0.3), 0.1), sir.γ => LogNormal(log(0.1), 0.1),
    ])
infected = sir.I
process = ODEProcess(params = params, sol2infs = sol -> sol[infected, :])
```
"""
struct CatalystODEParams{P, U, R, S} <: AbstractPriorModel
    "The `ODEProblem` built from the reaction network (auto symbolic Jacobian)."
    prob::P
    "The name, the prior or fixed value and the place of each species."
    u0_specs::U
    "The same for each parameter."
    p_specs::R
    "The names of the species, in the order of the problem."
    species::S
end

# The solution of a network, whose species are read by name.
# Finding the place of a name is kept to one function with no derivative, as
# the backends cannot follow symbolic code.
struct NetworkSolution{X, S}
    solution::X
    species::S
end
# `key` is the network's own handle or a `Symbol`.
function _species_place(species, key)
    place = findfirst(==(_flat_name(key)), species)
    place === nothing || return place
    throw(
        ArgumentError(
            "`sol2infs` reads the solution by the name of a species, and " *
                "$key is not one of $(join(species, ", ")). Combine species " *
                "after reading them, as in `sol[S, :] .+ sol[I, :]`"
        )
    )
end
# The flat variable name of a symbol, `S` for `S(t)`.
_flat_name(name::Symbol) = name
_flat_name(symbol) = Symbol(replace(string(symbol), "(t)" => ""))

_readable(params::CatalystODEParams, sol) =
    NetworkSolution(sol, params.species)

const _Position = Union{Integer, Colon, AbstractArray{<:Integer}}
_position(sol, key::_Position) = key
_position(sol, key) = _species_place(getfield(sol, :species), key)::Int
_position(sol, keys::AbstractVector) = Int[_position(sol, key) for key in keys]
Base.getindex(sol::NetworkSolution, key, others...) =
    getfield(sol, :solution)[_position(sol, key), others...]
Base.getindex(sol::NetworkSolution, key::_Position) =
    getfield(sol, :solution)[key]
Base.getindex(sol::NetworkSolution, key) = sol[key, :]
Base.lastindex(sol::NetworkSolution, dims...) =
    lastindex(getfield(sol, :solution), dims...)
Base.getproperty(sol::NetworkSolution, field::Symbol) =
    getproperty(getfield(sol, :solution), field)

# The numbers its equations hold were written in the network, so none is fitted.
_equation_holds_numbers(::CatalystODEParams) = false

# Fallback constructor: the real `ReactionSystem` method lives in the Catalyst
# extension. Reaching this means `Catalyst`/`ModelingToolkit` are not loaded.
function CatalystODEParams(rn; kw...)
    throw(
        ArgumentError(
            "CatalystODEParams requires the Catalyst extension. Run " *
                "`using Catalyst, ModelingToolkit` and pass a ReactionSystem."
        )
    )
end
