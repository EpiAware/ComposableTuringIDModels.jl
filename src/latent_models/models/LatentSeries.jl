# A ComposableTimeSeries block as a latent process.

@doc raw"""
A latent process that follows a
[ComposableTimeSeries](https://github.com/EpiAware/ComposableTimeSeries.jl)
model, such as an autoregression, a random walk or an ARIMA.

The model `series` gives the equation and the priors here give the rest.
Every step takes one value of the innovation model `ϵ_t` as its input, so the
noise scale of `series` is not used.

Autoregressions, moving averages, random walks and differencing have default
priors, alone or in a chain.
Any of them can be replaced by a keyword named after the parameter:

```julia
LatentSeries(AR(2))
LatentSeries(AR(2); φ = [Normal(0.8, 0.05), Normal(0.1, 0.05)])
```

Use a vector only for priors that differ.
One prior given alone is used for every value, and can be much faster to
differentiate than a vector that repeats it:

```julia
LatentSeries(AR(2); φ = truncated(Normal(0.4, 0.1), 0, 1))
```

A prior can be a process, which makes a coefficient of an order 1 model change
over time.
It is used as drawn, so map one that must stay between -1 and 1:

```julia
LatentSeries(AR(1); φ = TransformLatentModel(RandomWalk(), x -> tanh.(x)))
```

The path starts with the values drawn from `init`, one for each past value the
model needs.
A model made of several blocks takes a tuple, with an entry for each block that
needs starting values, in the order they run.
An ARIMA starts its autoregression from differences, then the series from its
first values:

```julia
LatentSeries(ARIMA(2, 1, 1); init = (Normal(), Normal(5, 1)))
```

A moving average draws none and takes the innovations before its start as zero.

A sampler moves the average of a random walk, and not its first value, as data
on every step say more about it.
This holds for any series that ends in a `RandomWalk` or a first difference,
such as an `ARIMA(p, 1, q)`, when the prior of its first value has no bounds.
The model does not change: `init` is still the first value, with its own prior
and its own name in a chain, but it is drawn after the innovations.
Turn it off with `around_average = false`, which Turing's `ESS` sampler needs.

## Constructor

  - `LatentSeries(series; init, ϵ_t = HierarchicalNormal(),
    around_average = true, priors...)`

# Arguments

  - `series`: the ComposableTimeSeries model.

# Keyword Arguments

  - `init`: the priors for the starting values, standard normal by default. One
    prior for several values is used for each of them.
  - `ϵ_t`: the innovation model. A bare `Distribution` is one draw shared by
    every step, so use [`IID`](@ref) for independent draws.
  - `around_average`: whether a sampler moves the average of the series in place
    of its first value.
  - `priors...`: a prior for each parameter of `series`, by name. One prior for
    a parameter with several values, such as the lags of an `AR(2)`, is used
    for each of them.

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
  - `init`: the priors for the starting values, one entry for each block and
    `nothing` for a block that draws none.
  - `ϵ_t`: the innovation model.
  - `around_average`: whether a sampler moves the average of the series.
"""
struct LatentSeries{
        B <: TS.AbstractBlock, P <: NamedTuple, I, E <: PriorLike, Moves,
    } <: AbstractPriorModel
    series::B
    priors::P
    init::I
    ϵ_t::E
    around_average::Bool

    function LatentSeries(
            series::TS.AbstractBlock, priors::NamedTuple, init, ϵ_t,
            around_average::Bool = true
        )
        _check_series(series)
        fitted = _fit_priors(series, priors)
        inits = _series_init(series, init)
        wrapped = path_prior(ϵ_t)
        # Which model to build is known from the type, so it stays inferred.
        moves = around_average && _adds_level(series, inits)
        return new{
            typeof(series), typeof(fitted), typeof(inits), typeof(wrapped),
            moves,
        }(series, fitted, inits, wrapped, around_average)
    end
end

function LatentSeries(
        series::TS.AbstractBlock; init = _default_init(series),
        ϵ_t = HierarchicalNormal(), around_average::Bool = true, priors...
    )
    return LatentSeries(
        series, merge(_series_priors(series), NamedTuple(priors)), init, ϵ_t,
        around_average
    )
end

# A series is one path, driven by one innovation a step, so only the blocks that
# filter or difference a single input can be used.
function _check_series(series)
    blocks = TS.blocks(series)
    foreach(_check_block, blocks)
    # A series that wraps the blocks, such as several replicates of them, is
    # not the chain of them.
    chained = length(blocks) == 1 ? only(blocks) : TS.chain(blocks...)
    chained === series || _refuse_series(series)
    return nothing
end
const _FilterBlock = Union{
    TS.AR, TS.MA, TS.SeasonalAR, TS.SeasonalMA, TS.Differencing,
    TS.RandomWalk, TS.WhiteNoise, TS.DummySeasonal,
}
_check_block(::_FilterBlock) = nothing
_check_block(block) = _refuse_series(block)
function _refuse_series(series)
    throw(
        ArgumentError(
            "LatentSeries cannot run a $(nameof(typeof(series))). It takes " *
                "AR, MA, SeasonalAR, SeasonalMA, Differencing, RandomWalk, " *
                "DummySeasonal and WhiteNoise, and chains of them such as " *
                "ARIMA and SARIMA"
        )
    )
end
# These options map unconstrained values to coefficients, where the priors here
# are for the coefficients themselves.
function _check_block(
        block::Union{
            TS.AR{<:Any, true}, TS.MA{<:Any, true},
            TS.SeasonalAR{<:Any, true}, TS.SeasonalMA{<:Any, true},
        }
    )
    option = block isa Union{TS.AR, TS.SeasonalAR} ? "stationary" : "invertible"
    throw(
        ArgumentError(
            "`$option = true` has no effect in a LatentSeries, whose priors " *
                "are for the coefficients. Leave it out and give the " *
                "coefficients priors that keep to the range you want, such " *
                "as `truncated(Normal(0, 0.5), -1, 1)` for an order of 1"
        )
    )
end

# The tree names the blocks the series runs, such as `LatentSeries(RandomWalk)`.
function _node_label(model::LatentSeries)
    used = filter(
        b -> TS.nhistory(b) > 0, collect(Any, TS.blocks(model.series))
    )
    return "LatentSeries($(join((nameof(typeof(b)) for b in used), ", ")))"
end

# The default priors for a model's parameters, from each of its blocks.
function _series_priors(series)
    return merge((;), map(_block_priors, TS.blocks(series))...)
end
_block_priors(block) = (;)
_block_priors(::TS.AR) = (; φ = truncated(Normal(0.0, 0.05), 0, 1))
_block_priors(::TS.MA) = (; θ = truncated(Normal(0.0, 0.05), -1, 1))

# The starting values each block draws.
# A moving average starts from innovations of zero, so it draws none.
_n_init(block) = TS.nhistory(block)
_n_init(::Union{TS.MA, TS.SeasonalMA}) = 0

# The priors for the starting values, one entry for each block and `nothing` for
# a block that draws none.
# Settling this when the model is built puts it in the type, where a run-time
# order would make the log density infer `Any`.
function _series_init(series, init)
    blocks = TS.blocks(series)
    drawing = filter(b -> _n_init(b) > 0, collect(Any, blocks))
    given = init isa Tuple ? filter(!isnothing, collect(Any, init)) : Any[init]
    isempty(drawing) && init === nothing && return map(_ -> nothing, blocks)
    length(given) == length(drawing) && all(_init_fits.(given, drawing)) ||
        throw(ArgumentError(_init_message(drawing)))
    next = Iterators.Stateful(given)
    return map(blocks) do block
        n = _n_init(block)
        return n > 0 ? _per_value(popfirst!(next), n) : nothing
    end
end
_init_fits(init, block) = init isa PriorLike
_init_fits(init::AbstractVector, block) = length(init) == _n_init(block)

# One prior for each of `n` values.
# A single value is drawn as a scalar, which strict Enzyme can differentiate
# where an array of priors stops it.
# `filldist` has one transform for every value, and a vector of priors has a
# transform for each, which can be many times slower to differentiate.
_per_value(prior, n) = prior
_per_value(prior::UnivariateDistribution, n) =
    n == 1 ? prior : filldist(prior, n)
_per_value(prior::AbstractVector, n) =
    n == 1 ? only(prior) : _concrete_prior(prior)
function _init_message(drawing)
    isempty(drawing) && return "this series draws no starting values, so it " *
        "takes no `init`"
    needs = join(
        ("$(_n_init(b)) for $(nameof(typeof(b)))" for b in drawing), ", then "
    )
    return "`init` needs a prior for each starting value, in order: $needs"
end

# Standard normal starting values.
function _default_init(series)
    _check_series(series)
    return map(b -> _n_init(b) > 0 ? Normal() : nothing, TS.blocks(series))
end

# The parameters a series needs, without the noise scale it does not use.
function _series_space(series)
    return Base.structdiff(TS.parameter_space(series), (; σ = nothing))
end

# Match the priors to the parameters of the series.
# An order of zero, such as the moving average of an ARIMA(1, 1, 0), leaves a
# parameter with no values, which is not drawn.
function _fit_priors(series, priors)
    space = _series_space(series)
    counts = map(dimension, space)
    used = filter(name -> counts[name] > 0, keys(counts))
    keys(priors) ⊆ keys(counts) && used ⊆ keys(priors) || throw(
        ArgumentError(
            "the priors of a LatentSeries are for the parameters " *
                "($(join(used, ", "))) of its model, but were given for " *
                "($(join(keys(priors), ", ")))"
        )
    )
    return NamedTuple{used}(
        map(name -> _fit_prior(name, priors[name], counts[name]), used)
    )
end

_fit_prior(name, prior, n) = _per_value(prior, n)
function _fit_prior(name, prior::AbstractVector, n)
    length(prior) == n || throw(
        ArgumentError(
            "`$name` needs $n priors, one for each value, but has " *
                "$(length(prior))"
        )
    )
    return _per_value(prior, n)
end
function _fit_prior(name, prior::AbstractPriorModel, n)
    n == 1 || throw(
        ArgumentError(
            "`$name` has $n values, and only a single one can change over time"
        )
    )
    name in (:Φ, :Θ) && throw(
        ArgumentError(
            "the seasonal coefficient `$name` cannot change over time, so " *
                "give it a distribution"
        )
    )
    return prior
end

# A series can hold another, as a coefficient that changes over time or as its
# innovations.
# One set of methods for both would call itself, and Julia then cannot infer the
# log density, so each depth of nesting up to this one has its own.
const _MAX_SERIES_DEPTH = 3

# How many series deep a model is, read from its type.
_series_depth(T) = 0
function _series_depth(T::DataType)
    inner = maximum(_series_depth, T.parameters; init = 0)
    return T <: LatentSeries ? inner + 1 : inner
end
@generated function _series_level(model::LatentSeries)
    return Val(min(_series_depth(model), _MAX_SERIES_DEPTH))
end

# Draw a parameter under its own name, so it is `φ` in a chain.
# A `~` needs the name in the code, so there is one model for each name the
# models use, and any other name is a prefix.
for level in 1:_MAX_SERIES_DEPTH,
        name in (:φ, :θ, :Φ, :Θ, :init, :init1, :init2, :init3, :init4)

    @eval @model function _draw_named(
            ::Val{$level}, ::Val{$(QuoteNode(name))}, prior, n
        )
        $name ~ as_turing_submodel(prior, n; prefix = true)
        return $name
    end
end
function _draw_named(level, ::Val{name}, prior, n) where {name}
    return prefix(as_turing_model(prior, n), Val(name))
end

@generated function _named_draws(
        level, priors::NamedTuple{names}, steps
    ) where {names}
    draws = [
        :(
            _draw_named(
                level, $(Val(name)), priors.$name,
                _prior_size(priors.$name, steps)
            )
        ) for name in names
    ]
    return :(($(draws...),))
end

# A process is drawn along the steps and anything else once.
_prior_size(prior, steps) = length(prior)
_prior_size(prior::UnivariateDistribution, steps) = 1
_prior_size(prior::AbstractPriorModel, steps) = steps

# The coefficients as ComposableTimeSeries reads them: one for each lag, or a
# row for each lag and a column for each step.
_coefficients(prior, drawn::Real) = [drawn]
_coefficients(prior, drawn::AbstractVector) = drawn
_coefficients(prior::AbstractPriorModel, drawn::AbstractVector) =
    reshape(drawn, 1, :)

_starting_values(drawn::Real) = [drawn]
_starting_values(drawn::AbstractVector) = drawn

# Run the blocks over the starting values.
#
# Each block turns `path`, the start of its input, into the start of its output,
# which begins with its own starting values `init`.
# This gives the start of the series and the history each block continues from.
_start(::Tuple{}, ::Tuple{}, parameters, path) = path, ()
function _start(blocks::Tuple, inits::Tuple, parameters, path)
    block = first(blocks)
    own = parameters[keys(_series_space(block))]
    out, history = _start_block(block, first(inits), own, path)
    start, histories = _start(
        Base.tail(blocks), Base.tail(inits), parameters, out
    )
    return start, (history, histories...)
end

# With no starting values so far there is nothing to run over.
_start_block(block, ::Nothing, parameters, ::Nothing) = nothing, nothing
# A block that draws none continues from the last of its inputs, which matters
# to a moving average that follows an autoregression.
function _start_block(block, ::Nothing, parameters, path)
    k = TS.nhistory(block)
    inputs = _join(zeros(eltype(path), k), path)
    out = TS.simulate(block, parameters, nothing; input = path)
    return out, inputs[(end - k + 1):end]
end
function _start_block(block, init, parameters, ::Nothing)
    levels = _starting_values(init)
    return levels, levels
end
function _start_block(block, init, parameters, path)
    levels = _starting_values(init)
    out = _join(
        levels,
        TS.simulate(block, parameters, nothing; input = path, history = levels)
    )
    return out, out[(end - TS.nhistory(block) + 1):end]
end

# The models that draw the parameters and starting values, and then the series.
for level in 1:_MAX_SERIES_DEPTH
    draw = Symbol(:_draw_series_, level)
    _define_draws(draw)
    @eval @model function _series_path(
            level::Val{$level}, model::LatentSeries, n::Int
        )
        steps = n - sum(_n_init, TS.blocks(model.series))
        init_draws ~ to_submodel(
            $draw(_init_draws(level, model.init, TS.blocks(model.series))),
            false
        )
        drawn ~ to_submodel(
            $draw(_named_draws(level, model.priors, steps)), false
        )
        ϵ_t ~ as_turing_submodel(model.ϵ_t, steps)
        return _run_series(model, init_draws, drawn, ϵ_t)
    end
    # The level is drawn last, as its coordinate depends on the rest.
    @eval @model function _level_path(
            level::Val{$level}, model::LatentSeries, n::Int
        )
        blocks = TS.blocks(model.series)
        steps = n - sum(_n_init, blocks)
        others ~ to_submodel(
            $draw(
                Base.front(_init_draws(level, model.init, blocks))
            ), false
        )
        drawn ~ to_submodel(
            $draw(_named_draws(level, model.priors, steps)), false
        )
        ϵ_t ~ as_turing_submodel(model.ϵ_t, steps)
        path = _run_series(
            model, (others..., zero(eltype(ϵ_t))), drawn, ϵ_t
        )
        prior = _SampledAround(last(model.init), mean(path))
        init ~ to_submodel(
            last(
                _init_draws(level, (Base.front(model.init)..., prior), blocks)
            ), false
        )
        return path .+ init
    end
end

# Whether the last block adds one starting value to the whole path, with a prior
# that can be sampled as the average of the path.
# A block with several values has several priors, and a prior with a bound is
# linked to another scale, where the average means nothing.
_adds_level(series, inits) =
    _adds_level(last(TS.blocks(series)), last(inits))
_adds_level(::TS.AbstractBlock, _) = false
_adds_level(
    ::Union{TS.RandomWalk, TS.Differencing},
    init::ContinuousUnivariateDistribution
) = !_has_bound(init)

_moves_average(::LatentSeries{B, P, I, E, M}) where {B, P, I, E, M} = M

function as_turing_model(model::LatentSeries, n::Int)
    n_init = sum(_n_init, TS.blocks(model.series))
    n >= max(n_init, 1) || throw(
        ArgumentError(
            "n must cover the $n_init starting values of the series, but is $n"
        )
    )
    depth = _series_level(model)
    _moves_average(model) && return _level_path(depth, model, n)
    return _series_path(depth, model, n)
end

# The path of the series from its drawn parts.
function _run_series(model, init_draws, drawn, ϵ_t)
    series = model.series
    # A parameter with no values is not drawn but the series still reads it.
    parameters = merge(
        map(_ -> Float64[], _series_space(series)),
        NamedTuple{keys(model.priors)}(
            map(_coefficients, values(model.priors), drawn)
        )
    )
    start, histories = _start(
        TS.blocks(series), _align(model.init, init_draws), parameters, nothing
    )
    # No draws are passed, so the series adds no noise of its own.
    path = TS.simulate(
        series, parameters, nothing; input = ϵ_t,
        history = _series_history(histories)
    )
    return _join(start, path)
end

# A single block takes its own history and a chain a tuple of them.
_series_history(histories::Tuple) = histories
_series_history(histories::Tuple{Any}) = only(histories)

# The models that draw the starting values, for the blocks that have any: `init`
# for one block, and `init1`, `init2`, ... for several.
@generated function _init_draws(level, inits::Tuple, blocks::Tuple)
    drawing = findall(!=(Nothing), fieldtypes(inits))
    names = length(drawing) == 1 ? [:init] :
        [Symbol(:init, k) for k in eachindex(drawing)]
    draws = [
        :(
            _draw_named(
                level, $(Val(name)), inits[$i], _n_init(blocks[$i])
            )
        ) for (name, i) in zip(names, drawing)
    ]
    return :(($(draws...),))
end

# Put the draws back beside their blocks, with `nothing` for the others.
@generated function _align(inits::Tuple, draws::Tuple)
    k = 0
    aligned = map(fieldtypes(inits)) do T
        T === Nothing ? nothing : :(draws[$(k += 1)])
    end
    return :(($(aligned...),))
end

# `vcat` of a drawn array and a computed one stops Enzyme, which cannot work
# out the type of its result.
_join(::Nothing, path) = path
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
