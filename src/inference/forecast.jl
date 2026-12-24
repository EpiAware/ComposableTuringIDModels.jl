# Out-of-sample forecasting: fit at length `T`, predict the observations over a
# future horizon `t = T+1 … T+h`, propagating parameter and latent uncertainty.

@doc raw"""
    forecast([rng], model, y, chain, horizon; future = (;))
    forecast([rng], problem, chain, horizon; future = (;))

Forecast observations over a future horizon from a fitted model.

Given a `model` fit to an observed series `y` of length ``T`` (yielding `chain`),
`forecast` predicts the observations for the next `horizon` time points
``t = T+1, \dots, T+h`` out of sample. Each posterior draw is carried forward:
the fitted parameters and the in-sample latent path are held fixed while the
latent process is extended over the horizon by drawing its future innovations
from the prior, so the returned forecast propagates both parameter and latent
uncertainty.

`y` extends along the TIME axis: a plain vector of length ``T`` (the
single-series case), a `strata x T` matrix (extended by `horizon` further
columns), or a `NamedTuple` of per-stream series (each stream extended in
turn). The strata count, when there is one, is read from the observation model
and `y` exactly as [`as_turing_model`](@ref) reads it at build time.

This works because the package's latent processes are non-centred: a
[`LatentSeries`](@ref) is driven by an i.i.d. sequence of
standard innovations, so the future innovations are independent prior draws
that continue — rather than overwrite — the fitted trajectory. `forecast` extends
each draw's innovation stream to the horizon length with fresh prior draws and
then calls [`predict`](https://turinglang.org/) on the model rebuilt at length
``T + h``.

A [`StochasticRenewal`](@ref) samples its infections themselves, so its new days
are drawn one after another around what the fitted days make likely.

The observations are drawn rather than inferred. Nothing about `y_t` is a
parameter of the fitted model, so the horizon cannot be read out of the
posterior; it is *generated* from it, by replaying each draw through the model
at length ``T + h`` and sampling the observation error at the expected values
that replay produces. This is the same step a Stan `generated quantities` block
performs, and the same one [`predict`](https://turinglang.org/) on a
fully-missing series performs in-sample.

The result is a chain of the same shape as the input holding the predicted
observations, indexable per time point as `y_t[T+1] … y_t[T+h]`. The in-sample
points are generated too, so the same chain carries the in-sample posterior
predictive; the fitted latent path is unchanged either way, because `y_t` never
feeds back into it. Pass the chain to `DynamicPPL.returned` to recover the
extended latent trajectories per draw.

A forecast gives final counts.
With a [`RightTruncate`](@ref) the days of the data keep the share reported by
the last of them, and the days of the horizon are reported in full.
With a [`ReportTriangle`](@ref) every delay of every reference day is given.

The extension is exact for the package's non-centred processes because their
future innovations are independent of the fitted history. A latent whose
*stored* stream is itself correlated across time would need its tail drawn
conditional on the history, so `forecast` detects that and throws an error.

`forecast` throws an `ArgumentError` for a latent process whose fitted path
changes when the series is longer, as there is then no path to continue.
A [`HilbertSpaceGP`](@ref) needs `steps` to cover the horizon when it is fitted,
and [`ConcatLatentModels`](@ref) splits a longer series at a different step, so
it cannot be forecast.

A draw whose infections grow to infinity over the horizon has no observations to
simulate, so `forecast` throws an `ArgumentError`.

# Arguments

  - `rng`: random number generator for the future innovations and the predictive
    draws, the default one if it is left out.
  - `model`: the fitted [`IDModel`](@ref).
  - `y`: the observed series the model was fit to (length ``T``).
  - `problem`: a fitted [`IDProblem`](@ref), which holds its model and series.
  - `chain`: the posterior samples from fitting `model` to `y`.
  - `horizon`: the number of future time points ``h`` to forecast.

# Keyword arguments

  - `future`: the values over the horizon of any data field that is not a count.
    A [`BinomialError`](@ref) reads `(y = successes, N = trials)`, and future
    trial counts are data the model cannot invent, so
    `future = (N = trials_over_the_horizon,)` supplies them.
    A [`SplitObservations`](@ref) of such streams is keyed by stream and then by field.

# Examples
```jldoctest forecast; output = false
using ComposableTuringIDModels, Distributions, Turing, Random
using ComposableTimeSeries: RandomWalk
using ComposableTuringIDModels: forecast
model = IDModel(
    DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal(1.0, 0.5)),
    PoissonError())
y = fill(5, 15)
chain = sample(Xoshiro(1), as_turing_model(model, y, length(y)), Prior(), 40;
    progress = false)
fc = forecast(Xoshiro(1), model, y, chain, 7)
size(fc)
nothing
# output
```
"""
function forecast(
        model::IDModel, y, chain, horizon::Integer; future::NamedTuple = (;)
    )
    return forecast(default_rng(), model, y, chain, horizon; future)
end
function forecast(
        rng::AbstractRNG, model::IDModel, y, chain, horizon::Integer;
        future::NamedTuple = (;)
    )
    horizon ≥ 1 ||
        throw(ArgumentError("horizon must be ≥ 1, got $horizon"))
    n_time = _series_time_length(model.observation_model, y)
    # The forecast model sees no observations.
    # Conditioning on the in-sample data cannot change the horizon, because
    # `y_t` never feeds back into the latent path.
    y_blank = _forecast_series(model, y, n_time, horizon, future)
    shape = _obs_data_shape(model.observation_model, y, n_time + horizon)
    _check_observation_count(model, y_blank, shape)
    y_t = concrete_observations(y_blank)
    model = _with_final_counts(model, n_time, horizon)
    n = _series_shape(model, shape)
    fitted = _from_first_observation(model, n_time)
    model = _from_first_observation(model, n_time + horizon)
    n_fit = _series_shape(
        model, _obs_data_shape(model.observation_model, y, n_time)
    )
    continued = IDModel(
        _continue_draws(model.infection_model, last(n_fit)),
        model.observation_model
    )
    fc_model = _forecast_model(continued, y_t, n)
    # The prior tail is drawn from a copy of the model whose expected series is
    # finite, because sampling the observations at an infinite expected count
    # fails and nothing but the latent draws is read from it.
    latent_model = _latent_prior_model(continued, y_t, n)
    extended = _extend_latent_draws(rng, latent_model, chain)
    predicted = predict(rng, fc_model, extended)
    _assert_fit_kept(
        fitted.infection_model, chain, n_fit, model.infection_model, predicted,
        n
    )
    return predicted
end

# A forecast continues the fitted path, so the path has to be the same over the
# longer series.
# How a process depends on the length of the series does not change between
# draws, so the first draw is enough to show it.
function _assert_fit_kept(
        infection_model, chain, n_fit, longer_model, extended, n
    )
    fitted = _first_infections(infection_model, chain, n_fit)
    replayed = _first_infections(longer_model, extended, n)
    time = ndims(fitted)
    kept = selectdim(replayed, time, axes(fitted, time))
    all(isapprox.(fitted, kept; rtol = 1.0e-6, nans = true)) && return nothing
    parts = [
        "`$slot` ($(_node_label(part)))"
            for (slot, part) in _component_children(infection_model)
    ]
    throw(
        ArgumentError(
            "forecast: the fitted infections change when the series is made " *
                "longer, so they cannot be continued. The latent process of " *
                "this $(_node_label(infection_model)) depends on the length " *
                "of the series: $(join(parts, ", ")). A HilbertSpaceGP can " *
                "be continued if it is fitted with `steps` of at least " *
                "$(last(n))."
        )
    )
end

function _first_infections(infection_model, chain, n)
    first_draw = chain[iter = 1:1, chain = 1:1]
    return only(returned(as_turing_model(infection_model, n), first_draw)).I_t
end

# `model` with a check that each draw's infections can be observed.
# The variable names are the full model's, so `predict` matches the chain.
@model function _forecast_model(model::IDModel, y_t, n)
    infections ~ as_turing_submodel(model.infection_model, n)
    _assert_finite_infections(infections.I_t)
    obs ~ as_turing_submodel(model.observation_model, y_t, infections.I_t)
    return _returned_quantities(infections, obs)
end

function _assert_finite_infections(I_t)
    all(isfinite, I_t) && return nothing
    throw(
        ArgumentError(
            "forecast: a draw gives infinite infections over the series " *
                "and the horizon, so its observations cannot be simulated. " *
                "Its reproduction number or growth rate stays too high for " *
                "too long. Use tighter priors on that process or a shorter " *
                "horizon."
        )
    )
end

# `model` with its expected series capped at a finite value.
# A prior draw can overflow to infinite infections, which no observation family
# can be sampled at, and the draw is read for its latent variables alone.
# The variable names are the full model's, so the draws splice into the chain.
@model function _latent_prior_model(model::IDModel, y_t, n)
    infections ~ as_turing_submodel(model.infection_model, n)
    obs ~ as_turing_submodel(
        model.observation_model, y_t, _finite_expected.(infections.I_t)
    )
    return infections
end

# The cap leaves any expected count a model could sensibly observe untouched.
const _EXPECTED_CAP = 1.0e9
_finite_expected(x::Real) =
    isnan(x) ? zero(x) : clamp(x, zero(x), oftype(x, _EXPECTED_CAP))

# The reporting completeness of a series and its horizon, where the data end at
# the last day before the horizon.
struct _FinalCounts{C <: AbstractPriorModel} <: AbstractPriorModel
    cdf_model::C
    horizon::Int
end

# The curve is by age, so the days of the horizon, which are the most recent,
# come first.
@model function as_turing_model(m::_FinalCounts, n::Int)
    completeness ~ as_turing_submodel(m.cdf_model, n - m.horizon)
    return vcat(ones(eltype(completeness), m.horizon), completeness)
end

# The curve covers the data alone.
_by_day(m::_FinalCounts) = _by_day(m.cdf_model)
function _from_first_observation(m::_FinalCounts, observations)
    return _FinalCounts(
        _from_first_observation(m.cdf_model, observations - m.horizon),
        m.horizon
    )
end

function _with_final_counts(model::IDModel, n_time, horizon)
    return IDModel(
        model.infection_model,
        _with_final_counts(model.observation_model, n_time, horizon)
    )
end
function _with_final_counts(obs::AbstractObservationModel, n_time, horizon)
    inner = map(
        x -> _with_final_counts(x, n_time, horizon), wrapped_models(obs)
    )
    return rewrap(obs, inner)
end
function _with_final_counts(obs::RightTruncate, n_time, horizon)
    return RightTruncate(
        _with_final_counts(obs.model, n_time, horizon),
        _FinalCounts(obs.cdf_model, horizon)
    )
end
# Inside an aggregation both lengths are counted in windows.
function _with_final_counts(obs::Aggregate, n_time, horizon)
    windows(n) = count(_present_mask(obs, n))
    inner = _with_final_counts(
        obs.model, windows(n_time), windows(n_time + horizon) - windows(n_time)
    )
    return Aggregate(inner, obs.aggregation)
end

# A wholly unobserved series shaped like `y`.
# The stream names of a `NamedTuple` are what tells a data-driven
# `SplitObservations` which
# streams to build, so they are preserved.
_blank_series(::AbstractVector, n_time) = Vector{Missing}(missing, n_time)
function _blank_series(y::AbstractMatrix, n_time)
    return Matrix{Missing}(missing, size(y, 1), n_time)
end
_blank_series(y::NamedTuple, n_time) = map(v -> _blank_series(v, n_time), y)

# The series the forecast model is built over: the observations blanked out to
# the forecast length, with the fields that are not counts carried through.
# A stream that reads more than counts, such as the trials of a
# `BinomialError`, takes them as a `NamedTuple` with the counts under `y`.
# The counts are blanked like any series, but the other fields are data the
# model cannot invent, so the user supplies their values over the horizon
# through `future`, keyed by field for a single stream or by stream and then
# field for a `SplitObservations`.
function _forecast_series(model::IDModel, y, n_time, horizon, future)
    # A triangle is sized by the expected series, so `missing` blanks it.
    obs = model.observation_model
    y isa NamedTuple || return _reads_triangle(obs) ? missing :
        _blank_series(y, n_time + horizon)
    triangles = map(k -> _reads_triangle(_stream_model(obs, k)), keys(y))
    all(triangles) && return map(_ -> missing, y)
    requirements = data_requirements(model.observation_model, y, n_time)
    if length(requirements) == 1 && requirements[1].name === :y_t
        return _forecast_stream(
            y, requirements[1].fields, n_time, horizon, future, :y_t
        )
    end
    streams = map(keys(y), triangles) do k, is_triangle
        is_triangle ? missing : _forecast_stream(
                y[k], requirements[k].fields, n_time, horizon,
                get(future, k, (;)), k
            )
    end
    return NamedTuple{keys(y)}(streams)
end

# A stream that reads only counts is blanked whole, even when the data is a
# `NamedTuple` with the counts under `y`.
function _forecast_stream(y, ::Tuple{}, n_time, horizon, future, name)
    return _blank_series(y, n_time + horizon)
end
function _forecast_stream(
        y::NamedTuple, ::Tuple{}, n_time, horizon, future, name
    )
    return _blank_series(y, n_time + horizon)
end
function _forecast_stream(
        y::NamedTuple, fields::Tuple, n_time, horizon, future, name
    )
    absent = [f for f in fields if f !== :y && !haskey(future, f)]
    isempty(absent) || throw(
        ArgumentError(
            "forecast: stream `$name` reads the fields $(fields), and the " *
                "values of $(Tuple(absent)) over the horizon are data the " *
                "model cannot invent. Pass them as " *
                "`future = (; $(first(absent)) = ...)`, each of length " *
                "$horizon."
        )
    )
    entries = map(keys(y)) do f
        f === :y ? _blank_series(y[f], n_time + horizon) :
            _extend_field(y[f], future[f], horizon, name, f)
    end
    return NamedTuple{keys(y)}(entries)
end

function _extend_field(
        field::AbstractVector, future::AbstractVector, horizon, name, f
    )
    length(future) == horizon || throw(
        DimensionMismatch(
            "forecast: `future.$f` for stream `$name` has length " *
                "$(length(future)) but the horizon is $horizon"
        )
    )
    return vcat(field, future)
end
function _extend_field(field::Number, future::Number, horizon, name, f)
    field == future || throw(
        ArgumentError(
            "forecast: `$f` of stream `$name` is the scalar $field, so " *
                "`future.$f` must be the same scalar, got $future"
        )
    )
    return field
end

function forecast(
        rng::AbstractRNG, problem::IDProblem{<:IDModel}, chain,
        horizon::Integer;
        future::NamedTuple = (;)
    )
    return forecast(rng, problem.model, problem.data, chain, horizon; future)
end
function forecast(
        ::AbstractRNG, ::IDProblem{<:AbstractObservationModel}, chain,
        ::Integer; future::NamedTuple = (;)
    )
    return throw(
        ArgumentError(
            "forecast: this `IDProblem` holds an observation model with no " *
                "infection process, so there is nothing to continue"
        )
    )
end
function forecast(
        problem::IDProblem, chain, horizon::Integer; future::NamedTuple = (;)
    )
    return forecast(default_rng(), problem, chain, horizon; future)
end

# Extend the latent innovation streams in `chain` to the length `latent_model`
# expects, drawing the extra tail entries from the prior of the latent model
# it is given.
# A stored stream's length is tied to the fitting length, so `predict` alone
# errors on the dimension mismatch at `T + h`.
#
# A stream is spliced only when the model draws more of it than the chain holds,
# which leaves parameters on an axis the horizon does not grow alone.
# The time-axis length is not used as a heuristic, because an innovation stream
# is typically shorter than the series it drives.

# One prior draw of the forecast model, keyed by `VarName` so a chain entry can
# be looked up directly.
function _prior_draw(rng::AbstractRNG, fc_model)
    return Dict(vn => val for (vn, val) in pairs(rand(rng, fc_model)))
end

function _extend_latent_draws(rng::AbstractRNG, fc_model, chain)
    # A `:=` generated quantity is stored as a parameter but is recomputed by
    # `predict`, so it is not a model input and a prior draw never yields one.
    # The same draw is the first of the batch `_assert_factorised` needs, so
    # the guard costs no extra model evaluation.
    probe = _prior_draw(rng, fc_model)
    fit_lengths = Dict{Any, Int}()
    for name in FlexiChains.parameters(chain)
        haskey(probe, name) || continue
        value = first(chain[FlexiChains.Parameter(name)])
        value isa AbstractVector && (fit_lengths[name] = length(value))
    end
    isempty(fit_lengths) && return chain

    _assert_factorised(rng, fc_model, fit_lengths, probe)

    grown = [
        name for (name, fit_len) in fit_lengths
            if length(probe[name]) > fit_len
    ]
    isempty(grown) && return chain
    # One prior draw for each draw in the chain, so the streams of one draw
    # take their tails from the same prior draw.
    priors = [_prior_draw(rng, fc_model) for _ in 1:prod(size(chain))]
    return FlexiChains.transform_values(
        chain, map(name -> _splice_tail(name, priors), grown)...
    )
end

# Append to each draw of `name` the tail of the matching prior draw.
# `transform_values` visits the draws in the same order for every parameter.
function _splice_tail(name, priors)
    draw = Ref(0)
    extend = function (head)
        full = priors[draw[] += 1][name]
        return vcat(head, full[(length(head) + 1):end])
    end
    return FlexiChains.Parameter(name) => extend
end

# Splicing an independent prior tail onto the fitted head is exact only when the
# stream factorises across the forecast boundary.
# Every latent here is non-centred, so it holds.
# A stored stream with joint correlation, such as an exact-GP `MvNormal`, would
# need its tail drawn conditional on the head, so that case is detected on a
# batch of prior draws and refused rather than silently mis-forecast.
const _FORECAST_INDEP_TOL = 0.5

function _assert_factorised(rng::AbstractRNG, fc_model, fit_lengths, first_draw)
    n_probe = 256
    draws = [first_draw; [_prior_draw(rng, fc_model) for _ in 2:n_probe]]
    for (name, fit_len) in fit_lengths
        full_len = length(draws[1][name])
        full_len > fit_len || continue
        mat = reduce(vcat, (permutedims(d[name]) for d in draws))
        head = vec(Statistics.mean(view(mat, :, 1:fit_len); dims = 2))
        tail = vec(
            Statistics.mean(
                view(mat, :, (fit_len + 1):full_len); dims = 2
            )
        )
        adjacent = Statistics.cor(
            view(mat, :, fit_len), view(mat, :, fit_len + 1)
        )
        block = Statistics.cor(head, tail)
        corr = maximum(
            c -> isfinite(c) ? abs(c) : 0.0, (adjacent, block)
        )
        corr < _FORECAST_INDEP_TOL || throw(
            ArgumentError(
                "forecast: latent stream `$(name)` is correlated across " *
                    "the forecast boundary (|corr| ≈ " *
                    "$(round(corr; digits = 2))), so extending it with " *
                    "independent prior draws would be incorrect. " *
                    "Forecasting a jointly-correlated latent (e.g. an " *
                    "exact-GP) needs " *
                    "conditional extension, which is not yet supported."
            )
        )
    end
    return nothing
end
