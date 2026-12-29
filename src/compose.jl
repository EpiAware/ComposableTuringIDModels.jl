# The latent parameter process is owned by the infection model rather than by a
# separate top-level slot.

@doc raw"""
A composed epidemiological model linking an infection process and an observation
model.

The infection process owns its own latent (parameter) process internally, so
a composed model is just two parts: infections, then observations.

Sampling [`as_turing_model(model, y_t, n)`](@ref as_turing_model) runs the two
stages as submodels, with `n` the number of OBSERVATIONS:

```math
I_t \;\xrightarrow{\text{infections}}\;
y_t \;\xrightarrow{\text{observations}}\; \text{data}
```

The returned generated quantities are `(; generated_y_t, expected_y_t, I_t, Z_t)`,
with the reproduction number `Rt` and the seeding window `I_seed` as well for a
[`Renewal`](@ref) or a [`StochasticRenewal`](@ref).
`generated_y_t` is the observation model's sampled `y_t` (the observed-or-simulated
series, or a `NamedTuple` of streams for a [`SplitObservations`](@ref)); `expected_y_t` is its
pre-error `expected` series (the uniform observation return contract). `Z_t` is the
infection model's internal latent draw (e.g. the (log) ``R_t`` path), kept
accessible as a generated quantity, or `nothing` for infection models with no
exposable latent (e.g. [`ODEProcess`](@ref)). Pass `y_t = missing` to simulate
from the prior, or a data vector to condition.

An observation chain with delays in it consumes the head of the series it is
given, so the infection process is run over `n + observation_lead_in(model)`
time points and the observation model scores all `n` observations. That is
derived from the chain, not asked of the caller: `n` is always the number of
observations, and supplying a different number of them is an error rather than
a silent reinterpretation. [`data_requirements`](@ref) reports what a model
needs before it is built.

## Fields

  - `infection_model`: the infection process model generating ``I_t`` (and its
    internal latent ``Z_t``).
  - `observation_model`: the observation model mapping ``I_t`` to ``y_t``.

# Examples
```jldoctest IDModel; output = false
using ComposableTuringIDModels, Distributions
using ComposableTimeSeries: RandomWalk
model = IDModel(
    DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal()),
    PoissonError())
mdl = as_turing_model(model, missing, 20)
rand(mdl)
nothing
# output
```
"""
struct IDModel{I <: AbstractInfectionModel, O <: AbstractObservationModel} <:
    AbstractComposableModel
    "Infection process generating ``I_t`` (and its internal latent ``Z_t``)."
    infection_model::I
    "Observation model mapping ``I_t`` to ``y_t``."
    observation_model::O
end

# A composed model's lead-in is its observation model's, and so is the chain a
# requirements report is read off.
observation_lead_in(model::IDModel) =
    observation_lead_in(model.observation_model)
_observation_chain(model::IDModel) = model.observation_model
observation_streams(model::IDModel, y_t) = observation_streams(
    model.observation_model, y_t
)

@doc raw"""
Narrow a data argument to a concrete element type before conditioning a model
on it, when nothing in it is actually `missing`.

Data simulated from a model's prior keeps a `Union{Missing, T}` element type
even once every entry is concrete. Conditioning on that makes DynamicPPL
`deepcopy` the argument on every evaluation, which Enzyme cannot differentiate
in reverse mode. Narrowing avoids both the copy and the failure.

A vector with any `missing` in it is split into a [`MissingObservations`](@ref)
carrier instead: a concrete value vector plus a presence mask, neither of which
admits `Missing` in its type. An all-missing vector (such as
`Vector{Union{Missing, Int}}(missing, n)`) is the exception: it returns a fresh
`Vector{Missing}` sized off the input, taking the predictive route instead of a
carrier. This is also what detaches the data from the
caller: the carrier is scored by reading it, so a blank's draw can never be
written back into the array that was handed over. Data reached through a
`NamedTuple` field or a struct field is not a model argument, so this is the
only thing standing between it and the `y_t[i] ~ …` sugar's `setindex!!`.

A partially- or fully-missing matrix (the strata data a data-driven
[`SplitObservations`](@ref) reads shape from) and a scalar `missing` are returned
unchanged, and so is an array whose element type is already concrete. A
`Vector{Missing}` is returned unchanged too: it carries no value type to build
a carrier from, and nothing can be written into it either (the sugar widens it
into a fresh array). A `NamedTuple` of streams is narrowed field-wise, so each
per-stream submodel receives a concrete vector (or a `MissingObservations`
carrier).

[`as_turing_model(::IDModel, y_t, n)`](@ref as_turing_model) applies this to
its `y_t` automatically, and so does every observation model that reads its
series out of a `NamedTuple` or a struct. It is exposed for data built
elsewhere by simulating from a prior.

A gap in a fitted series is marginalised out, as described under
[`MissingObservations`](@ref).

# Arguments

  - `y`: the data argument to narrow — an `AbstractArray`, a `NamedTuple` of
    them, or a scalar (e.g. `missing`, returned unchanged).
"""
function concrete_observations(y::AbstractArray)
    eltype(y) >: Missing || return y
    return any(ismissing, y) ? y : identity.(y)
end
function concrete_observations(y::AbstractVector)
    eltype(y) >: Missing || return y
    any(ismissing, y) || return identity.(y)
    T = nonmissingtype(eltype(y))
    # A `Vector{Missing}` has no value type to put in the carrier, and nothing
    # can be written into it either, so leave it.
    # A series with nothing observed in it is the same request as `missing`, a
    # predictive draw at that length, so it takes that form whatever its
    # element type.
    # Any other element type without a `zero` is copied instead, so the caller's
    # array is still out of reach.
    T === Union{} && return y
    all(ismissing, y) && return Vector{Missing}(missing, length(y))
    (isconcretetype(T) && T <: Number) || return copy(y)
    present = .!ismissing.(y)
    value = identity.(coalesce.(y, zero(T)))
    return MissingObservations(value, present)
end
concrete_observations(y::NamedTuple) = map(concrete_observations, y)
concrete_observations(y) = y

# Narrowing must happen before `y_t` is stored on the `Model`, because
# DynamicPPL's `hasmissing`/`deepcopy` check runs on the stored argument.
# Hence the private `@model` plus the wrapper.
@model function _as_turing_model_idmodel(model::IDModel, y_t, n)
    infections ~ as_turing_submodel(model.infection_model, n)
    _check_series_length(infections.I_t, n)
    obs ~ as_turing_submodel(model.observation_model, y_t, infections.I_t)
    # Uniform observation contract: sampled series and pre-error expected.
    return _returned_quantities(infections, obs)
end

# Observations are matched to the end of the infections, so a series of another
# length would be scored against the wrong days.
function _check_series_length(I_t, n)
    given = size(I_t, ndims(I_t))
    given == _n_time(n) || _throw_series_length(given, _n_time(n))
    return nothing
end
@noinline function _throw_series_length(given, needed)
    throw(
        DimensionMismatch(
            "the infection process gave $given time points where the " *
                "observations need $needed, which is one for each " *
                "observation and the days before them that a delay uses. " *
                "For an ODEProcess, change the time span of the ODE or its " *
                "`saveat`"
        )
    )
end

# The quantities an `IDModel` returns, read out of the infection and observation
# models, with the `Rt` and `I_seed` of an infection model that returns them.
# The names are a type parameter, so the branches are resolved at compile time.
# Nothing in the log density depends on them, so the Enzyme extension marks this
# call inactive: reverse mode otherwise reads the returned `NamedTuple`s through
# type-unstable `getproperty` calls whose shadows it can lose.
function _returned_quantities(infections::NamedTuple{names}, obs) where {names}
    returned = (;
        generated_y_t = obs.y_t, expected_y_t = obs.expected,
        I_t = infections.I_t, Z_t = infections.Z_t,
    )
    with_Rt = :Rt in names ? (; returned..., infections.Rt) : returned
    return :I_seed in names ? (; with_Rt..., infections.I_seed) : with_Rt
end

function as_turing_model(model::IDModel, y_t, n)
    _check_observation_count(model, y_t, n)
    y_t = _prepare_data(model.observation_model, y_t)
    _check_counts(model.observation_model, y_t, :y_t)
    return _as_turing_model_idmodel(
        _from_first_observation(model, last(n)), concrete_observations(y_t),
        _series_shape(model, n)
    )
end

# The shape the infection process is built at.
# `n` is the number of observations, so the series carries the chain's lead-in
# on top of it.
# The delays consume the head of the convolution, leaving exactly the `n`
# expected values the error model scores.
_series_shape(model, n::Int) = n + _series_lead_in(model)
function _series_shape(model, n::Dims{2})
    return (n[1], n[2] + _series_lead_in(model))
end

@doc raw"""
Convenience 2-argument form: read the infection process's shape from the data.

`as_turing_model(model, y_t)` is `as_turing_model(model, y_t, shape)` with
`shape` read from `y_t` the same way [`IDProblem`](@ref) resolves it. The
observation model states what it can of its own stratum count (see
[`infection_strata`](@ref)), and the data is read only where the model leaves
that count open. Named streams share one series of infections when the infection
model has no strata of its own (see [`draws_strata`](@ref)). A plain vector, a `strata x time` matrix, or a `NamedTuple` of
per-stream series gives the time length, and for stratified data the number of
infection strata the observation model consumes. Three age strata observed as
one hospitalisation stream is `SplitObservations(NegativeBinomialError(), [1.0 1.0 1.0])`,
and a `1 x T` data matrix then builds a 3-stratum infection process.

A scalar `missing` has no length to read, so simulating from the prior at a
chosen length is `as_turing_model(model, missing, n)`, or the two-argument form
over a blank series such as `Vector{Missing}(missing, n)`.

# Examples
```jldoctest IDModel_shape; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Stratify, Hierarchy, IID
using ComposableTimeSeries: RandomWalk
model = IDModel(
    DirectInfections(;
        Z = Stratify(LatentSeries(RandomWalk()), Hierarchy(; across = IID(Normal(0, 0.5)))),
        initialisation = Normal(log(50), 0.2)),
    SplitObservations(PoissonError(), [1.0 1.0 1.0]))
# One observation stream, 12 time steps: the three infection strata come
# from the weight matrix, not from the data.
Ymiss = Matrix{Union{Missing, Float64}}(missing, 1, 12)
sim = as_turing_model(model, Ymiss)()
size(sim.I_t)
nothing
# output
```
"""
function as_turing_model(model::IDModel, y_t)
    return as_turing_model(model, y_t, _data_shape(model, y_t))
end

_data_shape(model::IDModel, y_t) = _data_shape(
    model, y_t, _series_time_length(model.observation_model, y_t)
)

function _data_shape(model::IDModel, y_t, time_steps)
    obs = model.observation_model
    shape = _obs_data_shape(obs, y_t, time_steps)
    shared = shape isa Tuple && _takes_one_series(obs, shape[1]) &&
        !draws_strata(model.infection_model)
    return shared ? time_steps : shape
end

# Whether every stream can read the same infections.
# Named streams can, and so can weights on one stratum. The rows of a matrix and
# the streams of a template are strata.
_takes_one_series(::Nothing, strata) = false
_takes_one_series(obs::AbstractObservationModel, strata) =
    _takes_one_series(_wrapped_model(obs), strata)
_takes_one_series(obs::SplitObservations, strata) =
    obs.map === nothing ? obs.streams isa NamedTuple : strata == 1

@doc raw"""
Whether a component draws a series for each stratum, and not one series.

The named streams of a [`SplitObservations`](@ref) are strata when the infection
model has strata, and several views of the same infections when it does not.
A component has strata when it holds one that does, such as a
[`Stratify`](@ref), a [`Replicate`](@ref) or a [`CombineInfections`](@ref).

A component of your own needs a method only when it draws the
`(n_strata, n_time)` shape by itself.

# Arguments

  - `model`: a component of a model.

# Examples
```jldoctest draws_strata
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Replicate, draws_strata
using ComposableTimeSeries: RandomWalk
walk = LatentSeries(RandomWalk())
infections(Z) = DirectInfections(; Z, initialisation = Normal())
draws_strata(infections(walk)), draws_strata(infections(Replicate(walk; n_strata = 2)))
# output
(false, true)
```
"""
draws_strata(model) = false
draws_strata(x::Union{Tuple, NamedTuple, AbstractVector}) =
    any(draws_strata, x)
draws_strata(x::Union{AbstractComposableModel, AbstractRenewalModifier}) =
    any(i -> draws_strata(getfield(x, i)), 1:fieldcount(typeof(x)))
draws_strata(
    ::Union{AbstractMixingModel, CombineInfections, Replicate, Stratify}
) = true

# A reporting triangle's rows are reference days and its columns reporting
# delays, so its time axis is the first dimension rather than the second.
function _series_time_length(obs::AbstractObservationModel, y_t)
    return _series_time_length(y_t)
end
function _series_time_length(obs::AbstractObservationModel, y_t::AbstractMatrix)
    return _reads_triangle(obs) ? size(y_t, 1) : size(y_t, 2)
end
# Streams share one time length, so the first one with a model gives it.
# Its own model says how its data is laid out.
function _series_time_length(obs::AbstractObservationModel, y_t::NamedTuple)
    i = findfirst(k -> _stream_model(obs, k) !== nothing, keys(y_t))
    i === nothing && return _series_time_length(y_t)
    return _series_time_length(_stream_model(obs, keys(y_t)[i]), y_t[i])
end

# The two-argument `as_turing_model` is public, so a value with no time axis is
# refused by name rather than by a `MethodError` from a private helper.
# A `NamedTuple` of streams shares one time length, read off its first stream.
function _series_time_length(y_t)
    throw(
        ArgumentError(
            "cannot read a number of observations from data of type " *
                "$(typeof(y_t)); pass it explicitly, as " *
                "`as_turing_model(model, y_t, n)`"
        )
    )
end

function _series_time_length(::Missing)
    throw(
        ArgumentError(
            "a scalar `missing` carries no length to read a model shape " *
                "from; pass the number of observations, as " *
                "`as_turing_model(model, missing, n)`, or simulate over a " *
                "blank series such as `Vector{Missing}(missing, n)`"
        )
    )
end
_series_time_length(y_t::AbstractVector) = length(y_t)
_series_time_length(y_t::AbstractMatrix) = size(y_t, 2)
_series_time_length(y_t::ReportingTriangle) = size(y_t.counts, 1)
# Streams share one time length, and a stream that reads more than counts keeps
# them under `y`, so that field is read when it is there rather than whichever
# comes first.
function _series_time_length(y_t::NamedTuple)
    return _series_time_length(hasproperty(y_t, :y) ? y_t.y : first(y_t))
end

@doc raw"""
The number of infection strata an observation model consumes.

The seam an observation model uses to say how many infection strata it
consumes, given the number of observation streams in the data. The default
passes the observation stream count straight through (a one-to-one mapping).
[`SplitObservations`](@ref) with a weight `map` overrides it with the map's column count,
so a many-to-one or many-to-many mapping can build the right-shaped infection
process from the data alone.

# Arguments

  - `obs`: the observation model.
  - `n_obs_strata`: the number of observation streams in the data.

# Examples
```jldoctest infection_strata; output = false
using ComposableTuringIDModels
ComposableTuringIDModels.infection_strata(
    SplitObservations(PoissonError(), [1.0 1.0 1.0]), 1)
nothing
# output
```
"""
infection_strata(obs, n_obs_strata::Int) = n_obs_strata
function infection_strata(s::SplitObservations, n_obs_strata::Int)
    return s.map === nothing ? n_obs_strata : size(s.map, 2)
end
