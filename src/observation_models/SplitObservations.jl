# Each stream sees the expected series arriving at the point where
# `SplitObservations` sits
# in the pipeline, so placement alone gives parallel streams or a cascade.

@doc raw"""
A strata mapping supplied as the expected series to a [`SplitObservations`](@ref): project a
**multi-stratum** expected series onto observation streams through a (possibly
weighted) linear map.

`strata` is an `inf_strata × time` matrix of per-infection-stratum expected
series; `map` is an `obs_strata × inf_strata` weight matrix. Stream `k` receives
``\sum_j \mathrm{map}[k, j]\,\mathrm{strata}[j, :]``, so `map` is the one
mechanism for every infection→observation cardinality:

  - **one-to-one** — `map = I(n)`, or no map at all.
  - **many-to-one** — one aggregation row, e.g. `[1.0 1.0 1.0]` summing three
    infection strata into a single observation stream.
  - **many-to-many** — a general weight matrix.
  - **finer or coarser than the infection process** — a non-square `map`, e.g.
    splitting one infection stratum across two reporting streams with weights
    that sum to 1.

The stream count is `size(map, 1)`, read from the data at model-build time.

## Fields

  - `strata`: the `inf_strata × time` expected series (per infection stratum).
  - `map`: the `obs_strata × inf_strata` weight matrix.

# Examples
```jldoctest StrataMap; output = false
using ComposableTuringIDModels
M = [10.0 10.0 10.0 10.0 10.0; 4.0 4.0 4.0 4.0 4.0]
W = [1.0 0.0; 0.0 1.0; 1.0 1.0]      # stratum 1, stratum 2, and their sum
sm = StrataMap(M, W)
size(sm.map, 1)                      # 3 observation streams
nothing
# output
```
"""
struct StrataMap{M <: AbstractMatrix, W <: AbstractMatrix}
    "The `inf_strata × time` expected series (per infection stratum)."
    strata::M
    "The `obs_strata × inf_strata` weight matrix."
    map::W

    function StrataMap(
            strata::M, map::W
        ) where {M <: AbstractMatrix, W <: AbstractMatrix}
        size(map, 2) == size(strata, 1) || throw(
            DimensionMismatch(
                "The strata map has $(size(map, 2)) columns but the " *
                    "expected series has $(size(strata, 1)) infection " *
                    "strata (rows)"
            )
        )
        return new{M, W}(strata, map)
    end
end

# --- per-stream expected input from the incoming expected series --------------

# A single shared series is broadcast to every stream (the parallel case).
_split_expected(Y_t::AbstractVector, names) = [Y_t for _ in names]

# A per-stream NamedTuple supplies each stream's series by name.
function _split_expected(Y_t::NamedTuple, names)
    Set(Symbol.(names)) == Set(keys(Y_t)) || throw(
        ArgumentError(
            "The expected series keys $(keys(Y_t)) must match " *
                "the stream names $(Tuple(Symbol.(names)))"
        )
    )
    return [Y_t[Symbol(nm)] for nm in names]
end

# A multi-stratum matrix: stream `k` is row `k` (one-to-one).
function _split_expected(Y_t::AbstractMatrix, names)
    size(Y_t, 1) == length(names) || throw(
        DimensionMismatch(
            "The expected series has $(size(Y_t, 1)) strata " *
                "(rows) but there are $(length(names)) streams; " *
                "supply a `StrataMap` for a non-identity mapping"
        )
    )
    return [Y_t[k, :] for k in 1:length(names)]
end

# A StrataMap: project infection strata onto streams via the weight matrix.
function _split_expected(Y_t::StrataMap, names)
    W, M = Y_t.map, Y_t.strata
    size(W, 1) == length(names) || throw(
        DimensionMismatch(
            "The strata map has $(size(W, 1)) observation strata " *
                "(rows) but there are $(length(names)) streams"
        )
    )
    # One matrix-vector product per stream: its weights over the strata at
    # each time.
    return [transpose(M) * W[k, :] for k in 1:length(names)]
end

@doc raw"""
Split one expected series into several named observation streams.

The streams can run in **parallel**, as a **cascade**, or as **data-driven
strata**.

Each stream is a full [`AbstractObservationModel`](@ref) (a bare error family or
a delay / ascertainment / truncation pipeline). `SplitObservations` feeds every stream the
expected series arriving at the point where it sits in the pipeline and
automatically prefixes each stream's sampled variables with its name (via
`DynamicPPL.prefix`), so no manual prefix layer is needed. The uniform
`(; y_t, expected)` return contract exposes each stream's pre-error expected
series so streams can thread on one another.

## Composition by placement

`SplitObservations` is itself an observation model consuming an expected series, so *where*
it sits chooses the composition:

  - **Parallel** — placed high, on infections: every stream observes the same
    ``I_t`` (cases and deaths each a delayed, ascertained fraction of the *same*
    infections). `IDModel(inf, SplitObservations((cases = …, deaths = …)))`.
  - **Cascade** — placed low, inside a stream's pipeline: the shared upstream
    layers run first and `SplitObservations` branches on their expected output, so a later
    stream is observed *downstream* of an earlier one. For deaths as a delayed
    fraction of the *expected reported cases*, share the case delay then split:
    `LatentDelay(SplitObservations((cases = leaf, deaths = pipeline)), case_delay)`.
  - **Data-driven strata** — built from a single **template** model (or a set
    of named streams) plus a weight `map`: the infection→observation
    cardinality is entirely down to `map`, covering the same range of
    cardinalities as above. See [`StrataMap`](@ref) for the underlying
    projection.

The threaded quantity is always a stream's **expected** (pre-error) series, never
its realised noisy draw; observing a downstream stream off another's *sampled*
counts is out of scope.

## Data contract

`y_t` is a NamedTuple of observed series keyed by stream name (or `missing` to
simulate). The return value is `(; y_t, expected)`, each a NamedTuple of
per-stream series. When `SplitObservations` is nested inside another modifier the incoming
`missing` reaches it as a shared placeholder; the explicit stream names let it
still fan out.

In the data-driven strata mode (`m.names === nothing`), `y_t` may instead be
an `AbstractMatrix` (one stream per row, `"group1"`, `"group2"`, … as the
generated names) — the data contract a multi-stratum [`IDModel`](@ref) using
[`CombineInfections`](@ref) on the infection side uses.

The incoming expected series may be a single vector (broadcast to every stream),
a per-stream NamedTuple, an `inf_strata × time` matrix (one stream per row), or a
[`StrataMap`](@ref).

## Streams with different lead-ins

Streams run in parallel off one expected series, so a stream whose chain
consumes a longer lead-in (a longer delay, say) is left with fewer expected
values than its neighbours, and no single series length gives every stream as
many expected values as it has observations. Each stream right-aligns its data
against its own expected series, exactly as a single stream does, so pass each
stream the observations it has. The extra leading expected values of a
shorter-lead-in stream are unobserved run-in, not a length to pad away.

## Constructors

  - `SplitObservations(streams::NamedTuple)` — explicit named streams, one-to-one with the
    incoming expected series.
  - `SplitObservations(streams::NamedTuple, map::AbstractMatrix)` — explicit named streams
    fed by an `obs_strata × inf_strata` weight `map`, so named streams can
    still express a many-to-one, many-to-many, or finer/coarser mapping.
  - `SplitObservations(template::AbstractObservationModel)` — a data-driven strata split
    replicating the template once per `y_t` entry.
  - `SplitObservations(template::AbstractObservationModel, map::AbstractMatrix)` — a strata
    split that projects the incoming expected series (an `inf_strata × time`
    matrix, or a single vector treated as one infection stratum) onto the
    observation streams through the `obs_strata × inf_strata` weight `map`. This
    is the composed-model form of a [`StrataMap`](@ref): the strata come from the
    infection process at run time, so `IDModel(infection, SplitObservations(template, map))`
    maps infections onto streams end-to-end.

# Examples
```jldoctest SplitObservations; output = false
using ComposableTuringIDModels, Distributions
# Parallel: cases and deaths, each a delayed fraction of the SAME infections.
parallel = SplitObservations((
    cases = LatentDelay(NegativeBinomialError(), [0.4, 0.3, 0.2, 0.1]),
    deaths = LatentDelay(NegativeBinomialError(), [0.1, 0.2, 0.3, 0.4])))
rand(as_turing_model(parallel, (cases = missing, deaths = missing), fill(100.0, 12)))

# Cascade: share the case delay, then split so deaths sit downstream of cases.
cascade = LatentDelay(
    SplitObservations((
        cases = PoissonError(),
        deaths = LatentDelay(
            Ascertainment(PoissonError(), FixedIntercept(log(0.1))),
            [0.2, 0.3, 0.5]))),
    [0.5, 0.3, 0.2])
rand(as_turing_model(cascade, (cases = missing, deaths = missing), fill(100.0, 12)))

# Many-to-one: three age strata of infections observed as one hospitalisation
# stream, via a single aggregation row.
hospitalisations = SplitObservations((hosp = NegativeBinomialError(),), [1.0 1.0 1.0])
I_t = [10.0 10.0 10.0; 20.0 20.0 20.0; 5.0 5.0 5.0]   # 3 strata, 3 time steps
rand(as_turing_model(hospitalisations, (hosp = missing,), I_t))
nothing
# output
```

## Fields

  - `streams`: a NamedTuple of per-stream models, or a single strata template.
  - `names`: the stream names, or `nothing` in strata mode (names come from data).
  - `map`: an `obs_strata × inf_strata` weight matrix projecting infection strata
    onto streams, or `nothing` when the incoming expected series is used directly.
"""
struct SplitObservations{S, N, W} <: AbstractObservationModel
    "Per-stream observation models (NamedTuple) or a single strata template."
    streams::S
    "The stream names, or `nothing` in the data-driven strata mode."
    names::N
    "Weight matrix projecting infection strata onto streams, or `nothing`."
    map::W
end

function SplitObservations(streams::NamedTuple)
    !isempty(streams) || throw(
        ArgumentError("A SplitObservations needs at least one stream")
    )
    return SplitObservations(streams, collect(string.(keys(streams))), nothing)
end

# Named streams fed by a weight map: the map's row count must match the
# number of named streams, one row per stream.
function SplitObservations(streams::NamedTuple, map::AbstractMatrix)
    !isempty(streams) || throw(
        ArgumentError("A SplitObservations needs at least one stream")
    )
    size(map, 1) == length(streams) || throw(
        DimensionMismatch(
            "The strata map has $(size(map, 1)) rows but there " *
                "are $(length(streams)) streams"
        )
    )
    return SplitObservations(streams, collect(string.(keys(streams))), map)
end

# Data-driven strata: a single template replicated per data stream.
SplitObservations(
    template::AbstractObservationModel
) = SplitObservations(template, nothing, nothing)

# Strata with a weight map: project the incoming infection strata (matrix or a
# single-stratum vector) onto the streams through `map` inside a composed model.
function SplitObservations(
        template::AbstractObservationModel, map::AbstractMatrix
    )
    return SplitObservations(template, nothing, map)
end

# The generic field walk skips the `streams` NamedTuple, which is neither an
# `AbstractComposableModel` nor a `Tuple`, so each stream is named explicitly
# here.
# In the data-driven strata mode `streams` is a single template, shown as one
# child.
function _component_children(m::SplitObservations)
    m.streams isa NamedTuple ||
        return Tuple{String, AbstractComposableModel}[("template", m.streams)]
    return Tuple{String, AbstractComposableModel}[
        (string(nm), m.streams[nm])
            for nm in keys(m.streams)
    ]
end

# Ordered stream names, fixed for explicit streams.
# Otherwise the `y_t` keys for a `NamedTuple`, or `"group1", "group2", …` for a
# plain data matrix whose rows are streams.
function _split_names(m::SplitObservations, y_t)
    m.names === nothing || return m.names
    y_t isa NamedTuple && return collect(string.(keys(y_t)))
    y_t isa AbstractMatrix && return "group" .* string.(1:size(y_t, 1))
    # A weight map fixes the stream count as its row count, so a simulation
    # with no data names the streams the way a data matrix would.
    m.map === nothing || return "group" .* string.(1:size(m.map, 1))
    throw(
        ArgumentError(
            "A strata SplitObservations needs a NamedTuple or " *
                "AbstractMatrix `y_t`, or a weight `map` on the " *
                "SplitObservations itself, to name its streams."
        )
    )
end

# With a stored weight `map` the incoming series is the infection strata
# projected through it.
# Otherwise the incoming series is used directly.
function _split_expected(m::SplitObservations, Y_t, names)
    m.map === nothing && return _split_expected(Y_t, names)
    strata = Y_t isa AbstractMatrix ? Y_t : permutedims(collect(Y_t))
    return _split_expected(StrataMap(strata, m.map), names)
end

# The named branch is a `Tuple` rather than a `Vector`, because
# differently-typed streams infer a packed `Union` eltype Enzyme's type analysis
# rejects.
function _split_models(m::SplitObservations, names)
    if m.streams isa NamedTuple
        return Tuple(m.streams[Symbol(nm)] for nm in names)
    end
    return [m.streams for _ in names]
end

# A `NamedTuple` splits by name and an `AbstractMatrix` by row, matching
# `_split_names`'s matrix branch.
# Anything else is shared to every stream.
function _split_y_t(names, y_t::NamedTuple)
    Set(Symbol.(names)) == Set(keys(y_t)) || throw(
        ArgumentError(
            "The stream names $(Tuple(names)) must match the " *
                "observed-series keys $(keys(y_t))"
        )
    )
    return [y_t[Symbol(nm)] for nm in names]
end
function _split_y_t(names, y_t::AbstractMatrix)
    size(y_t, 1) == length(names) || throw(
        DimensionMismatch(
            "The data matrix has $(size(y_t, 1)) rows but there " *
                "are $(length(names)) streams"
        )
    )
    return [y_t[i, :] for i in eachindex(names)]
end
_split_y_t(names, y_t) = [y_t for _ in names]

# Named streams are drawn as straight-line code, one prefixed submodel per
# stream, generated for up to `_MAX_NAMED_STREAMS` streams.
# Each stream is prefixed by its name as a type (`Val`), not a run-time
# `Symbol`:
# a `VarName` whose type depends on a run-time value makes the tilde statements
# type-unstable, and Enzyme's reverse-mode type analysis rejects the `Union`.
# A loop or a recursion that returns the draws through nested submodels meets
# the same wall one level later, as a returned value Enzyme cannot give a
# shadow.
const _MAX_NAMED_STREAMS = 8

for N in 1:_MAX_NAMED_STREAMS
    draws = [
        :(
            $(Symbol(:res, i)) ~ to_submodel(
                prefix(
                    as_turing_model(models[$i], yt[$i], expected_in[$i]),
                    Val(ks[$i])
                ), false
            )
        ) for i in 1:N
    ]
    ys = [:($(Symbol(:res, i)).y_t) for i in 1:N]
    exps = [:($(Symbol(:res, i)).expected) for i in 1:N]
    @eval @model function _split_named(
            m::SplitObservations, y_t, Y_t, ::Val{$N}
        )
        names = _split_names(m, y_t)
        ks = keys(m.streams)
        models = values(m.streams)
        expected_in = _named_expected(m, names, ks, Y_t)
        yt = _named_y(names, ks, y_t)
        $(draws...)
        return (;
            y_t = NamedTuple{ks}(($(ys...),)),
            expected = NamedTuple{ks}(($(exps...),)),
        )
    end
end

# Named streams are drawn as the straight-line code above, whether or not they
# share a type, up to `_MAX_NAMED_STREAMS` of them.
# The data-driven template, and more named streams than that, are drawn in a
# loop, which works but is not type stable.
# The stream count is part of the `NamedTuple` type, so the choice is made at
# compile time.
as_turing_model(m::SplitObservations, y_t, Y_t) = _split_loop(m, y_t, Y_t)
function as_turing_model(m::SplitObservations{<:NamedTuple}, y_t, Y_t)
    length(m.streams) <= _MAX_NAMED_STREAMS ||
        return _split_loop(m, y_t, Y_t)
    return _split_named(m, y_t, Y_t, Val(length(m.streams)))
end

# The per-stream data and expected series as tuples with one entry per stream.
# A `NamedTuple` is read by key, so streams of different types keep their types.
# Anything else is split into a vector by `_split_y_t` / `_split_expected` and
# indexed.
_per_stream(x::NamedTuple, ks) = map(k -> x[k], ks)
_per_stream(x::AbstractVector, ks) = ntuple(i -> x[i], Val(length(ks)))

function _named_y(names, ks, y_t)
    split = _split_y_t(names, y_t)
    return _per_stream(y_t isa NamedTuple ? y_t : split, ks)
end

function _named_expected(m::SplitObservations, names, ks, Y_t)
    split = _split_expected(m, Y_t, names)
    by_key = Y_t isa NamedTuple && m.map === nothing
    return _per_stream(by_key ? Y_t : split, ks)
end

@model function _split_loop(m::SplitObservations, y_t, Y_t)
    names = _split_names(m, y_t)
    models = _split_models(m, names)
    expected_in = _split_expected(m, Y_t, names)
    yt = _split_y_t(names, y_t)

    ys = Vector{Any}(undef, length(names))
    exps = Vector{Any}(undef, length(names))
    for i in eachindex(names)
        nm = names[i]
        res ~ to_submodel(
            prefix(
                as_turing_model(models[i], yt[i], expected_in[i]),
                Symbol(nm)
            ), false
        )
        ys[i] = res.y_t
        exps[i] = res.expected
    end

    keysyms = Tuple(Symbol.(names))
    return (;
        y_t = NamedTuple{keysyms}(Tuple(ys)),
        expected = NamedTuple{keysyms}(Tuple(exps)),
    )
end

# Each stream is named, so a delay in one is not confused with one outside.
_estimates_delay(::SplitObservations) = false
