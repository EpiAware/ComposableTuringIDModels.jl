# Catalyst.jl-backed ODE infection models (opt-in package extension).
#
# Loads only when `Catalyst` and `ModelingToolkit` are present alongside
# `ComposableTuringIDModels`. The public, model-agnostic parameter component
# itself — `CatalystODEParams` — is defined in `src/` (so it is exported and
# `@ref`-able);
# this extension supplies only the parts that genuinely need the symbolic stack:
# the `ReactionSystem` constructor, the `as_turing_model` sampling method, and
# the `remake_ode_problem` hook.
#
# Nothing here is specialised to a particular compartmental model. You hand
# `CatalystODEParams` ANY Catalyst `@reaction_network` plus priors for its
# initial conditions and rate parameters; Catalyst + ModelingToolkit generate
# the ODE system and a symbolic Jacobian, kept consistent by construction. SIR,
# SEIR, a vaccinated class, a second strain, etc. are all just different
# reaction networks passed to the same type.
#
# The hand-coded `SIRParams` / `SEIRParams` path stays the zero-latency DEFAULT;
# this extension is purely additive and only pulls in the heavy symbolic stack
# when a user explicitly `using Catalyst`.
#
# Catalyst sorts species and parameters itself, so the place of each one is
# found by name when the network is read, and the sampled values go to the
# problem as vectors in that order. The solution is read by name, with the
# network's own handles, e.g. `sol2infs = sol -> sol[rn.I, :]`.

module ComposableTuringIDModelsCatalystExt

# `CatalystODEParams` (the public struct), `as_turing_model` and
# `remake_ode_problem` are extended below as `ComposableTuringIDModels.<name>`
# (qualified), so they are not imported as bare names.
using ComposableTuringIDModels: ComposableTuringIDModels, CatalystODEParams
using Catalyst: Catalyst, ReactionSystem
# `unknowns` / `parameters` (the system's symbolic species / rate handles) are
# owned by ModelingToolkit; we call them qualified as `ModelingToolkit.<name>`
# rather than importing the bare names (keeps the extension's explicit imports
# public and owner-correct for ExplicitImports).
using ModelingToolkit: ModelingToolkit
using SciMLBase: FullSpecialize, ODEFunction, ODEProblem, remake
using SciMLStructures: Tunable, canonicalize, replace as replace_portion
using SymbolicIndexingInterface: SymbolCache, parameter_index, variable_index,
    variable_symbols
using DynamicPPL: DynamicPPL, @model
using Distributions: Distribution

# One species or parameter: the flat `name` of its Turing variable, its `place`
# in the problem's vector and the `spec` that gives its value.
# A `Distribution` is sampled and a plain `Real` is fixed, so a fixed value adds
# no discrete `Dirac` variable, which NUTS cannot differentiate.
# The name and the place are in the type, so that the values drawn have known
# types and Enzyme does not meet whole numbers among them.
struct SymbolSpec{name, place, D <: Union{Distribution, Real}}
    spec::D
end
SymbolSpec(name, place, spec) = SymbolSpec{name, place, typeof(spec)}(spec)

# The flat variable name of a symbol, `S` for `S(t)`.
_name(symbol) = Symbol(replace(string(Symbol(symbol)), "(t)" => ""))

# A starting value for the problem, which a sampled one replaces.
_start(spec::Distribution) = 0.0
_start(spec::Real) = spec

# Where the problem keeps a parameter among the numbers that can be fitted.
function _parameter_place(prob, symbol, spec)
    place = parameter_index(prob, symbol)
    place.portion isa Tunable && return place.idx
    spec isa Real && return nothing
    throw(
        ArgumentError(
            "the parameter $(_name(symbol)) is not a real number in the " *
                "network, so it can only be fixed"
        )
    )
end

function ComposableTuringIDModels.CatalystODEParams(
        rn::ReactionSystem; tspan, u0_priors, p_priors
    )
    species = ModelingToolkit.unknowns(rn)
    rates = ModelingToolkit.parameters(rn)
    length(u0_priors) == length(species) || throw(
        ArgumentError(
            "u0_priors must give a prior for every species " *
                "($(length(species)) of them)"
        )
    )
    length(p_priors) == length(rates) || throw(
        ArgumentError(
            "p_priors must give a prior for every parameter " *
                "($(length(rates)) of them)"
        )
    )

    # `jac = true` makes ModelingToolkit write the symbolic Jacobian the
    # stiff/auto solver wants.
    u0 = [Catalyst.value(symbol) => spec for (symbol, spec) in u0_priors]
    p = [Catalyst.value(symbol) => spec for (symbol, spec) in p_priors]
    network = ODEProblem(
        rn, [symbol => _start(spec) for (symbol, spec) in u0], tspan,
        [symbol => _start(spec) for (symbol, spec) in p]; jac = true
    )

    u0_specs = Tuple(
        SymbolSpec(_name(symbol), variable_index(network, symbol), spec)
            for (symbol, spec) in u0
    )
    places = [_parameter_place(network, symbol, spec) for (symbol, spec) in p]
    p_specs = Tuple(
        SymbolSpec(_name(symbol), place, spec)
            for ((symbol, spec), place) in zip(p, places) if place !== nothing
    )
    return CatalystODEParams(
        _problem(network), u0_specs, p_specs,
        SymbolCache(variable_symbols(network))
    )
end

# A function that ModelingToolkit wrote, taking the numbers that can be fitted
# as a plain vector. `others` holds the rest of what it needs.
struct PlainEquation{F, P} <: Function
    written::F
    others::P
end
(f::PlainEquation)(out, u, p, t) =
    f.written(out, u, replace_portion(Tunable(), f.others, p), t)

# The equations of a network with no symbols left in the problem, which the
# gradient backends cannot follow.
# The events of a network act on ModelingToolkit's own problem, so a network
# with any keeps it, and is differentiated with ForwardDiff alone.
function _problem(network)
    haskey(network.kwargs, :callback) && return network
    (; f, p) = network
    # The default wraps the equations in a form that ReverseDiff cannot call.
    equations = ODEFunction{true, FullSpecialize}(
        PlainEquation(f.f, p); jac = PlainEquation(f.jac, p), f.mass_matrix
    )
    fitted = collect(first(canonicalize(Tunable(), p)))
    return ODEProblem(equations, network.u0, network.tspan, fitted)
end

ComposableTuringIDModels.remake_ode_problem(
    ::CatalystODEParams, prob, u0, p
) = remake(prob; u0, _parameters(prob.p, p)...)
_parameters(::AbstractVector, p) = (; p)
# All the starting values are given, so none has to be solved for.
_parameters(held, p) = (;
    p = replace_portion(Tunable(), held, p), build_initializeprob = false,
)

# The place of a species, given by the handle of the network or its name.
function ComposableTuringIDModels._species_place(species::SymbolCache, key)
    place = variable_index(species, key)
    place === nothing || return place
    names = map(_name, variable_symbols(species))
    place = findfirst(==(_name(key)), names)
    place === nothing || return place
    throw(
        ArgumentError(
            "`sol2infs` reads the solution by the name of a species, and " *
                "$key is not one of $(join(names, ", ")). Combine species " *
                "after reading them, as in `sol[S, :] .+ sol[I, :]`"
        )
    )
end

# DynamicPPL names a sampled variable after the literal left-hand side of `~`,
# so a name held at run time takes the calls `~` itself makes: a fixed value is
# returned unrecorded, as `~` returns it, a conditioned one is scored, and
# anything else is drawn.
# These are DynamicPPL internals, matching its 0.42 compiler; `y ~ dist`, the
# documented replacement for `NamedDist`, needs the name when it is written.
function _named_tilde!!(model, varinfo, dist, vn)
    context = model.context
    full_vn = DynamicPPL.prefix(context, vn)
    template = DynamicPPL.VarNamedTuples.NoTemplate()
    rhs = DynamicPPL.check_tilde_rhs(dist)
    if DynamicPPL.contextual_isfixed(context, full_vn)
        return DynamicPPL.getfixed_nested(context, full_vn), varinfo
    elseif DynamicPPL.contextual_isassumption(context, full_vn)
        return DynamicPPL.tilde_assume!!(context, rhs, vn, template, varinfo)
    end
    value = DynamicPPL.getconditioned_nested(context, full_vn)
    return DynamicPPL.tilde_observe!!(
        context, rhs, value, vn, template, varinfo
    )
end

# The value of each spec, in the order given, and what the model has recorded.
_draw(model, varinfo, ::Tuple{}) = (), varinfo
function _draw(model, varinfo, specs::Tuple)
    value, varinfo = _draw(model, varinfo, first(specs))
    others, varinfo = _draw(model, varinfo, Base.tail(specs))
    return (value, others...), varinfo
end
_draw(model, varinfo, s::SymbolSpec{<:Any, <:Any, <:Real}) = s.spec, varinfo
_draw(model, varinfo, s::SymbolSpec{name}) where {name} =
    _named_tilde!!(model, varinfo, s.spec, DynamicPPL.VarName{name}())

# Sample every distribution-valued spec into a flat, symbol-named Turing
# variable (`β`, `S`, ...) and return the initial state and the parameters as
# vectors in the problem's own order.
# The place of each value was found by name when the network was read, because
# the gradient backends cannot follow a `remake` by name.
@model function ComposableTuringIDModels.as_turing_model(
        params::CatalystODEParams, n::Union{Int, Nothing}
    )
    u0, __varinfo__ = _draw(__model__, __varinfo__, params.u0_specs)
    p, __varinfo__ = _draw(__model__, __varinfo__, params.p_specs)
    return (_in_order(params.u0_specs, u0), _in_order(params.p_specs, p))
end

_place(::SymbolSpec{<:Any, place}) where {place} = place
function _in_order(specs, values)
    T = float(promote_type(map(typeof, values)...))
    ordered = Vector{T}(undef, length(values))
    foreach((s, x) -> ordered[_place(s)] = x, specs, values)
    return ordered
end

end # module ComposableTuringIDModelsCatalystExt
