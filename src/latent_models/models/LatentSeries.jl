# A ComposableTimeSeries block as a latent process.

@doc raw"""
A latent process that follows a
[ComposableTimeSeries](https://github.com/EpiAware/ComposableTimeSeries.jl)
model, such as an autoregression, a moving average or a random walk.

The model `series` gives the equation and the priors here give the rest.
Every step takes one value of the innovation model `ϵ_t` as its input, so the
noise scale of `series` is not used.

An autoregression, a moving average and a random walk have default priors.
Any of them can be replaced by a keyword named after the parameter:

```julia
LatentSeries(AR(2))
LatentSeries(AR(2); φ = [Normal(0.8, 0.05), Normal(0.1, 0.05)])
```

A prior can be a process, which makes a coefficient of an order 1 model change
over time.
It is used as drawn, so map one that must stay between -1 and 1:

```julia
LatentSeries(AR(1); φ = TransformLatentModel(RandomWalk(), x -> tanh.(x)))
```

The path starts with the values drawn from `init`, one for each past value the
model needs.
A moving average draws none and takes the innovations before its start as zero.

## Constructor

  - `LatentSeries(series; init, ϵ_t = HierarchicalNormal(), priors...)`

# Arguments

  - `series`: the ComposableTimeSeries model.

# Keyword Arguments

  - `init`: the prior for the starting values, standard normal by default.
  - `ϵ_t`: the innovation model. A bare `Distribution` is one draw shared by
    every step, so use [`IID`](@ref) for independent draws.
  - `priors...`: a prior for each parameter of `series`, by name.

# Examples
```jldoctest LatentSeries; output = false
using ComposableTuringIDModels, Distributions
using ComposableTimeSeries: AR
latent = LatentSeries(AR(2); φ = [Normal(0.8, 0.05), Normal(0.1, 0.05)])
rand(as_turing_model(latent, 10))
nothing
# output
```

## Fields

  - `series`: the ComposableTimeSeries model.
  - `priors`: the priors for its parameters, by name.
  - `init`: the prior for the starting values.
  - `ϵ_t`: the innovation model.
"""
struct LatentSeries{
        B <: TS.AbstractBlock, P <: NamedTuple, I, E <: PriorLike,
    } <: AbstractPriorModel
    series::B
    priors::P
    init::I
    ϵ_t::E

    function LatentSeries(
            series::TS.AbstractBlock, priors::NamedTuple, init, ϵ_t
        )
        TS.nnoise(series) <= 1 || throw(
            ArgumentError(
                "LatentSeries drives a model by one innovation a step, but " *
                    "this one has $(TS.nnoise(series)) noise terms"
            )
        )
        _check_series_priors(series, priors)
        _check_series_init(init, series)
        wrapped = path_prior(ϵ_t)
        return new{
            typeof(series), typeof(priors), typeof(init), typeof(wrapped),
        }(series, priors, init, wrapped)
    end
end

function LatentSeries(
        series::TS.AbstractBlock; init = fill(Normal(), _n_init(series)),
        ϵ_t = HierarchicalNormal(), priors...
    )
    return LatentSeries(
        series, merge(_series_priors(series), NamedTuple(priors)), init, ϵ_t
    )
end

# The default priors for a model's parameters.
_series_priors(series) = (;)
function _series_priors(series::TS.AR)
    φ = fill(truncated(Normal(0.0, 0.05), 0, 1), TS.nhistory(series))
    return (; φ)
end
function _series_priors(series::TS.MA)
    θ = fill(truncated(Normal(0.0, 0.05), -1, 1), TS.nhistory(series))
    return (; θ)
end

# The starting values drawn from `init`.
_n_init(series) = TS.nhistory(series)
_n_init(::TS.MA) = 0

function _check_series_priors(series, priors)
    needed = filter(!=(:σ), keys(TS.parameter_space(series)))
    issetequal(needed, keys(priors)) || throw(
        ArgumentError(
            "the priors of a LatentSeries are for the parameters " *
                "($(join(needed, ", "))) of its model, but were given for " *
                "($(join(keys(priors), ", ")))"
        )
    )
    return nothing
end

_check_series_init(init, series) = nothing
function _check_series_init(init::AbstractVector, series)
    n = _n_init(series)
    length(init) == n || throw(
        ArgumentError(
            "$(nameof(typeof(series))) starts from $n values, so `init` " *
                "needs one prior for each, but it has $(length(init))"
        )
    )
    return nothing
end

# Draw a parameter under its own name, so it is `φ` in a chain.
# A `~` needs the name in the code, so there is one model for each name the
# models use, and any other name is a prefix.
for name in (:φ, :θ, :Φ, :Θ)
    @eval @model function _draw_named(::Val{$(QuoteNode(name))}, prior, n)
        $name ~ as_turing_submodel(prior, n; prefix = true)
        return $name
    end
end
function _draw_named(::Val{name}, prior, n) where {name}
    return prefix(as_turing_model(prior, n), Val(name))
end

_define_draws(:_draw_series_parameters)

@generated function _named_draws(priors::NamedTuple{names}, steps) where {names}
    draws = [
        :(
            _draw_named(
                $(Val(name)), priors.$name, _prior_size(priors.$name, steps)
            )
        ) for name in names
    ]
    return :(($(draws...),))
end

# A process is drawn along the steps and anything else once.
_prior_size(prior, steps) = length(prior)
_prior_size(prior::AbstractPriorModel, steps) = steps

# The coefficients as ComposableTimeSeries reads them: one for each lag, or a
# row for each lag and a column for each step.
_coefficients(prior, drawn::Real) = [drawn]
_coefficients(prior, drawn::AbstractVector) = drawn
_coefficients(prior::AbstractPriorModel, drawn::AbstractVector) =
    reshape(drawn, 1, :)

_starting_values(drawn::Real) = [drawn]
_starting_values(drawn::AbstractVector) = drawn

# The history a model starts from, given the drawn starting values.
_series_history(series, init) = init
_series_history(::TS.MA, init) = nothing
# Differences are drawn, and the history is levels.
function _series_history(series::TS.Differencing, init)
    series.period == 1 || return init
    levels = init
    for _ in 1:(series.d)
        levels = cumsum(levels)
    end
    return levels
end

@model function as_turing_model(model::LatentSeries, n::Int)
    n_init = _n_init(model.series)
    n > n_init || throw(
        ArgumentError(
            "n must be longer than the $n_init starting values of the series"
        )
    )
    steps = n - n_init
    drawn ~ to_submodel(
        _draw_series_parameters(_named_draws(model.priors, steps)), false
    )
    parameters = NamedTuple{keys(model.priors)}(
        map(_coefficients, values(model.priors), drawn)
    )
    ϵ_t ~ as_turing_submodel(model.ϵ_t, steps)
    n_init == 0 && return TS.simulate(
        model.series, parameters, nothing; input = ϵ_t
    )
    init ~ as_turing_submodel(model.init, n_init; prefix = true)
    history = _series_history(model.series, _starting_values(init))
    # No draws are passed, so the series adds no noise of its own.
    path = TS.simulate(
        model.series, parameters, nothing; input = ϵ_t, history
    )
    return _join(history, path)
end

# `vcat` of a drawn array and a computed one stops Enzyme, which cannot work
# out the type of its result.
function _join(first_part::AbstractVector, second_part::AbstractVector)
    k = length(first_part)
    joined = similar(second_part, k + length(second_part))
    for i in eachindex(first_part)
        joined[i] = first_part[i]
    end
    for i in eachindex(second_part)
        joined[k + i] = second_part[i]
    end
    return joined
end
