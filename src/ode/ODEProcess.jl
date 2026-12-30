# `ODEProcess` infection model: solve a compartmental ODE and map the solution
# to a latent-infection series.

@doc raw"""
Rebuild an `ODEProcess`'s `ODEProblem` with freshly sampled state `u0` and
parameters `p`.

This is the single seam through which `ODEProcess` re-instantiates its problem on
every sample. The default applies the plain-vector `remake(prob; u0, p)` that the
hand-coded [`SIRParams`](@ref) / [`SEIRParams`](@ref) problems expect.

Parameter models whose problem stores parameters differently — e.g. a
`ModelingToolkit`/`Catalyst`-built problem carrying a structured `MTKParameters`
object plus an initialization system — specialise this on their own type to inject
the remake form they need.
The Catalyst extension passes `symbol => value` maps for `u0` and `p`, with
`build_initializeprob = false` to skip the initialization system.
Dispatching on the parameter model keeps `ODEProcess` itself backend-agnostic.

# Arguments

  - `params`: the ODE parameter model (the `ODEProcess`'s `params` field).
  - `prob`: the template `ODEProblem` to rebuild.
  - `u0`: the sampled initial state, in the form `params` returns it.
  - `p`: the sampled parameters, in the form `params` returns them.
"""
remake_ode_problem(params::AbstractPriorModel, prob, u0, p) =
    remake(prob; u0 = u0, p = p)

@doc raw"""
An infection process defined by solving an ODE.

`ODEProcess` combines a parameter struct (`params`, e.g. [`SIRParams`](@ref) or
[`SEIRParams`](@ref), whose `as_turing_model` samples `(u0, p)`) with a `solver`,
extra `solver_options`, and a `sol2infs` link mapping the ODE solution to a
latent-infection series. The compartmental dynamics are fully determined by the
sampled ODE parameters, so the model carries no separate latent ``R_t`` process:
its `as_turing_model` samples the parameters, solves the ODE, and returns
`(; I_t, Z_t)` with `Z_t = nothing` (no exposable latent path).

# Arguments

  - `infection`: the [`ODEProcess`](@ref).
  - `n`: the requested series length; passed through to the parameter model
    (the ODE dimension is fixed, so `n` is otherwise unused — `nothing` is also
    accepted).

# Examples
```jldoctest ODEProcess; output = false
using ComposableTuringIDModels, OrdinaryDiffEq, Distributions, LogExpFunctions
sirparams = SIRParams(
    tspan = (0.0, 100.0),
    infectiousness = LogNormal(log(0.3), 0.05),
    recovery_rate = LogNormal(log(0.1), 0.05),
    initial_prop_infected = Beta(1, 99))
N = 1000.0
sir_process = ODEProcess(
    params = sirparams,
    sol2infs = sol -> softplus.(N .* sol[2, :]),
    solver_options = (; saveat = 1.0))
as_turing_model(sir_process, nothing)()
nothing
# output
```

## Fields

  - `params`: the ODE parameter model (an [`AbstractPriorModel`](@ref), e.g.
    [`SIRParams`](@ref) / [`SEIRParams`](@ref), whose `as_turing_model` samples
    `(u0, p)`).
  - `solver`: the ODE solver (default `AutoVern7(Rodas5P())`).
  - `sol2infs`: link mapping the ODE solution to an infection series.
  - `solver_options`: extra options passed to `solve`, as a `NamedTuple` (a
    `Dict` is converted to one when the process is built).

A solve that the solver gives up on rejects the draw, so `sol2infs` only sees
finished ones.

# Gradients

Enzyme and Mooncake differentiate the solve with ForwardDiff.
They need a `saveat` in `solver_options`, as the default has.

They refuse an equation or a callback that holds numbers, as they cannot tell a
fitted number from data.
Pass a fitted number in the parameters of the ODE.
Keep data, such as a contact matrix, with SciMLSensitivity loaded and a
`sensealg`:

```julia
solver_options = (; saveat = 1.0, sensealg = GaussAdjoint())
```

A fitted number that the equation holds then gets no gradient, with no error.
So does a fitted `saveat`, with or without a `sensealg`.

A `sensealg` is also faster in reverse mode with more than about 100 initial
states and parameters.
Do not set one with a compiled ReverseDiff tape, which then gives wrong
gradients.

Differentiating a solve can take more steps than the solve alone.
A solver that then reaches its limit gives `NaN` gradients, which a sampler
shows as many rejected or divergent steps, and raising `maxiters` in
`solver_options` stops them.
"""
struct ODEProcess{
        P <: AbstractPriorModel, S, F <: Function, D <: NamedTuple,
    } <: AbstractInfectionModel
    "The ODE parameter model."
    params::P
    "The ODE solver."
    solver::S
    "Link mapping the ODE solution to an infection series."
    sol2infs::F
    "Extra options passed to `solve`."
    solver_options::D
end

function ODEProcess(;
        params, solver = AutoVern7(Rodas5P()), sol2infs,
        solver_options = (; saveat = 1.0)
    )
    return ODEProcess(params, solver, sol2infs, _solver_options(solver_options))
end

# A positional build with a `Dict`, as a field rebuild makes, converts it too.
function ODEProcess(params, solver, sol2infs, solver_options::AbstractDict)
    return ODEProcess(params, solver, sol2infs, _solver_options(solver_options))
end

# The options are splatted into `solve` as keywords.
# A `NamedTuple` makes that splat static, where a `Dict` builds the keywords at
# run time and runs an `IdDict` lookup that forward-mode Enzyme cannot
# differentiate.
_solver_options(options::NamedTuple) = options
_solver_options(options::AbstractDict) = NamedTuple(options)

# Solve the ODE at `(u0, p)` and read the infections off the solution.
function _ode_incidence(infection::ODEProcess, u0, p, n = nothing)
    prob = remake_ode_problem(infection.params, infection.params.prob, u0, p)
    sol = solve(prob, infection.solver; infection.solver_options...)
    return _infections(infection, sol, n)
end

# A solver can give up at an extreme draw. Infinite infections have no density
# with any error model, so a sampler steps back from that draw.
function _infections(infection::ODEProcess, sol, n)
    n === nothing || !_gave_up(sol, n) || return fill(_state_type(sol)(Inf), n)
    return infection.sol2infs(_readable(infection.params, sol))
end
# What `sol2infs` is given.
_readable(params, sol) = sol
_gave_up(sol::AbstractSciMLSolution, n) = !successful_retcode(sol)
_state_type(sol::AbstractSciMLSolution) = eltype(eltype(sol.u))
# ReverseDiff gives the states with no return code, and too few of them when the
# solver stops early.
_gave_up(states::AbstractArray, n) = last(size(states)) < n
_state_type(states::AbstractArray) = eltype(states)

# The extensions that load with ForwardDiff give `_ode_states` its derivative,
# so it takes every number that can be fitted as one vector.
# `sol2infs` reads a solution made again from the states, so that a backend
# follows it as any other code.
function _ode_incidence(
        infection::ODEProcess, u0::Vector{Float64}, p::Array{Float64},
        n = nothing
    )
    options = infection.solver_options
    # A `sensealg` asks for SciMLSensitivity, and a solve with no `saveat` can
    # be read between its steps, which the states cannot.
    (haskey(options, :sensealg) || !haskey(options, :saveat)) && return invoke(
        _ode_incidence, Tuple{ODEProcess, Any, Any, Any}, infection, u0, p, n
    )
    prob = remake_ode_problem(infection.params, infection.params.prob, u0, p)
    inputs = vcat(u0, vec(p), collect(Float64, prob.tspan))
    # A reference, as Enzyme cannot pass on by value what holds a fitted number.
    states, retcode = _ode_states(
        Ref(infection), inputs, length(u0), size(p)
    )
    u = [states[1:(end - 1), i] for i in axes(states, 2)]
    sol = build_solution(
        prob, infection.solver, states[end, :], u; retcode
    )
    return _infections(infection, sol, n)
end

# The states at the times saved, a column each, with the time in the last row.
@noinline function _ode_states(
        process::Ref, inputs::Vector{T}, k::Int, dims::Dims
    ) where {T}
    infection = process[]
    u0, p = inputs[1:k], reshape(inputs[(k + 1):(end - 2)], dims)
    prob = remake(
        remake_ode_problem(infection.params, infection.params.prob, u0, p);
        tspan = (inputs[end - 1], inputs[end])
    )
    sol = solve(prob, infection.solver; infection.solver_options...)
    states = stack([sol.u[i]; sol.t[i]] for i in eachindex(sol.t))
    return (states, sol.retcode)::Tuple{Matrix{T}, ReturnCode.T}
end

# The states as a function of the inputs, for ForwardDiff. It takes its own
# steps, so a solver close to its limit can give up here after it finished as
# `solved` without derivatives, which leaves no slope.
# `NaN` times the inputs has `NaN` as its slope too, where a bare one has zero.
function _differentiable_states(process::Ref, k, dims, solved)
    _refuse_held_numbers(process[])
    shape, ended = size(first(solved)), last(solved)
    return function (inputs)
        states, retcode = _ode_states(process, inputs, k, dims)
        return size(states) == shape && retcode == ended ? states :
            fill(NaN * sum(inputs), shape)
    end
end

function _refuse_held_numbers(infection::ODEProcess)
    prob = infection.params.prob
    callbacks = (
        get(prob.kwargs, :callback, nothing),
        get(infection.solver_options, :callback, nothing),
    )
    held = _equation_holds_numbers(infection.params) ||
        any(c -> _can_hold_float(typeof(c)), callbacks)
    held && throw(
        ArgumentError(
            "the equation or a callback of this ODEProcess holds numbers, " *
                "and Enzyme and Mooncake cannot tell whether they are " *
                "fitted. If they are, pass them in the parameters of the " *
                "ODE. If they are data, such as a contact matrix, load " *
                "SciMLSensitivity and set " *
                "`solver_options = (; saveat = 1.0, sensealg = " *
                "GaussAdjoint())`. `AutoForwardDiff()` works for both"
        )
    )
    return nothing
end

_equation_holds_numbers(params) = _can_hold_float(typeof(params.prob.f))

# Whether a value of type `T` can hold a floating point number.
Base.@assume_effects :foldable function _can_hold_float(::Type{T}) where {T}
    T <: Union{Integer, Symbol, AbstractString, Nothing, Module} && return false
    T <: Type && return false
    isconcretetype(T) || return true
    T <: AbstractFloat && return true
    T <: AbstractArray && return _can_hold_float(eltype(T))
    return any(_can_hold_float, fieldtypes(T))
end

@model function as_turing_model(infection::ODEProcess, n)
    n_steps = isnothing(n) ? 0 : n
    params ~ as_turing_submodel(infection.params, n_steps)
    u0, p = params
    I_t = _ode_incidence(infection, u0, p, n)
    return (; I_t, Z_t = nothing)
end
