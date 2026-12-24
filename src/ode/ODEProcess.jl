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

# Gradients

Enzyme and Mooncake differentiate the solve with ForwardDiff, in the initial
state and the parameters that `params` draws.
Everything else in an `ODEProcess` is data to them, so a fitted number that
`sol2infs` captures would get no gradient.

With more than about 200 initial states and parameters, SciMLSensitivity is
faster in reverse mode.
Load it and set a `sensealg`, such as
`solver_options = (; saveat = 1.0, sensealg = GaussAdjoint())`.
That also differentiates what `sol2infs` captures.
Do not set one with a compiled ReverseDiff tape, which then gives wrong
gradients.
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
# The extensions that load with ForwardDiff take the derivatives from it: in
# forward mode for `_solve_incidence`, and in reverse for `_ode_incidence`.
@noinline _ode_incidence(infection::ODEProcess, u0, p) =
    _solve_incidence(infection, u0, p)

@noinline function _solve_incidence(infection::ODEProcess, u0, p)
    params = infection.params
    prob = remake_ode_problem(params, params.prob, u0, p)
    sol = solve(prob, infection.solver; infection.solver_options...)
    return infection.sol2infs(sol)
end

@model function as_turing_model(infection::ODEProcess, n)
    n_steps = isnothing(n) ? 0 : n
    params ~ as_turing_submodel(infection.params, n_steps)
    u0, p = params
    # A `sensealg` asks for the reverse derivatives of SciMLSensitivity.
    I_t = haskey(infection.solver_options, :sensealg) ?
        _solve_incidence(infection, u0, p) : _ode_incidence(infection, u0, p)
    return (; I_t, Z_t = nothing)
end
