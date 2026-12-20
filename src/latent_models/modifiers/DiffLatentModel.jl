# Differenced latent process modifier.

@doc raw"""
Model a latent process as a `d`-fold differenced version of an inner process.

If ``\tilde Z_t`` is the inner (undifferenced) latent path supplied via `model`,
then

```math
\Delta^{(d)} Z_t = \tilde Z_t,
```

and ``Z_t`` is recovered by applying `cumsum` `d` times. The `d` initial terms
are inferred from the prior in `init`; `d` equals the length of that prior.

The `init` slot takes a raw prior: pass a vector of `Distribution`s (its length
sets `d`), or a richer prior model. It is sampled through
[`as_turing_submodel`](@ref).

The `model` slot is a length-`n` PATH slot: a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref), giving a constant inner path; use
[`IID`](@ref) for `n` independent draws.

The inner process would otherwise draw its own `init` alongside this model's,
so it is namespaced under `diff`. The bare `init` is this model's integration
constants and `diff.damp`, `diff.init` and so on are parameters of the
*differenced* series. Pin one through the nested form,
`fix(mdl, (diff = (damp = 0.1,),))`. Spelling the dotted path as a single
symbol matches nothing, and `fix` ignores a name the model does not have, so
such a call silently pins nothing.

Composing `DiffLatentModel` over an `AR` gives an ARIMA-style latent process.

# Examples
```jldoctest DiffLatentModel; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
diff = DiffLatentModel(; model = RandomWalk(), init = [Normal(), Normal()])
mdl = as_turing_model(diff, 10)
rand(mdl)
nothing
# output
```

The names the composition produces:

```jldoctest DiffLatentModel; output = false
using DynamicPPL: VarInfo
keys(VarInfo(mdl))
nothing
# output
```
"""
struct DiffLatentModel{M <: PriorLike, P <: PriorLike} <: AbstractPriorModel
    "Underlying (undifferenced) latent model."
    model::M
    "Prior for the initial latent variables."
    init::P
    "Number of times differenced."
    d::Int

    function DiffLatentModel(model, init, _d)
        # The differencing order is read off `init` rather than taken, which
        # keeps every construction path agreeing on it. See `rewrap`'s
        # docstring.
        d = _slot_order(init)
        d > 0 || throw(ArgumentError("d must be greater than 0"))
        # `model` is a length-`n` PATH slot: a bare `Distribution` is wrapped in
        # an `Intercept` (a constant inner path), never left as a scalar.
        wrapped = path_prior(model)
        return new{typeof(wrapped), typeof(init)}(wrapped, init, d)
    end
end

function DiffLatentModel(model, init::Distribution; d::Int)
    return DiffLatentModel(; model = model, init = fill(init, d))
end

function DiffLatentModel(; model, init = [Normal()])
    return DiffLatentModel(model, init, nothing)
end

@model function as_turing_model(model::DiffLatentModel, n::Int)
    d = model.d
    n > d || throw(ArgumentError("n must be longer than d"))
    init ~ as_turing_submodel(model.init, d; prefix = true)
    # The inner process draws its own `init`, so it is namespaced.
    # The bare `init` above is this model's integration constants and `diff.*`
    # are parameters of the differenced series.
    diff ~ as_turing_submodel(model.model, n - d; prefix = true)
    return _combine_diff(init, diff, d)
end

# `cumsum` applied `d` times to `[init; diff]`.
# The first is a running total from the summed `init`, which returns the two
# parts joined without `vcat`.
function _combine_diff(init, diff, d)
    combined = Recurrence()(;
        history = cumsum(init), add = diff, include_history = true
    )
    for _ in 2:d
        combined = cumsum(combined)
    end
    return combined
end
