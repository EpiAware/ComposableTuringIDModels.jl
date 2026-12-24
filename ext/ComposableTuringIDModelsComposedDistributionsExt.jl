module ComposableTuringIDModelsComposedDistributionsExt

# Score counts and individual records against one event tree.
# DistributionsInference draws the parameters of the tree, ComposedDistributions
# scores each record, and LoweredDistributions gives the delay to each count.

using ComposableTuringIDModels: ComposableTuringIDModels, ObservedEvents,
    as_turing_model, concrete_observations, _delayed, _prepare_data
using ComposedDistributions: AbstractComposedDistribution, TruncatedTree,
    event_names, group_records
using DistributionsInference: estimated_rows, reconstruct_rows, to_turing
using Distributions: logpdf
using DynamicPPL: @addlogprob!, @model, getloglikelihood, hasacc,
    to_submodel
using LoweredDistributions: Expectation, lower
using Tables: columntable

const _TreeEvents = ObservedEvents{
    <:Union{AbstractComposedDistribution, TruncatedTree},
}

# The model that draws the tree and scores the records, and the counts.
struct _EventData{D, C}
    drawn::D
    counts::C
end

function ComposableTuringIDModels._prepare_data(m::_TreeEvents, y_t)
    names = event_names(m.tree)
    _check_counts(names, m.counts)
    _check_cutoff(m)
    records = _has_records(y_t) ? _records(m.tree, y_t.records) : nothing
    counts = concrete_observations(_counts(m.counts, y_t))
    return _EventData(_draw_tree(m.tree, records), counts)
end

_has_records(y_t) = false
_has_records(y_t::NamedTuple) = haskey(y_t, :records)

_counts(model, y_t) = y_t
_counts(model, y_t::NamedTuple) = Base.structdiff(y_t, (; records = nothing))
# Records alone leave the counts to be simulated.
_counts(model, ::NamedTuple{(:records,)}) = missing

_check_counts(names, ::Nothing) = nothing
function _check_counts(names, counts)
    unknown = setdiff(keys(counts.streams), names)
    isempty(unknown) || throw(
        ArgumentError(
            "there are counts of $(join(unknown, ", ")), but the events of " *
                "the tree are $(join(names, ", "))"
        )
    )
    return nothing
end

# Checked once, with the delays as they are written in the tree.
# A sampler tries some very long delays, so an error for each draw would stop
# most fits.
_check_cutoff(::ObservedEvents{<:Any, Nothing}) = nothing
function _check_cutoff(m)
    m.cutoff === nothing && return nothing
    rows = estimated_rows(m.tree)
    tree = isempty(rows) ? m.tree :
        reconstruct_rows(m.tree, reduce(vcat, [row.value for row in rows]))
    lower(_whole_tree(tree), Expectation; m.max_delay, m.cutoff)
    return nothing
end

function _draw_tree(tree, records)
    isempty(estimated_rows(tree)) && return _known_tree(tree, records)
    return to_turing(tree, records; prefix = :events, loglik = _score_records)
end
@model function _known_tree(tree, records)
    @addlogprob! _score_records(tree, records)
    return tree
end

function ComposableTuringIDModels.as_turing_model(m::_TreeEvents, y_t, Y_t)
    return as_turing_model(m, _prepare_data(m, y_t), Y_t)
end
function ComposableTuringIDModels.as_turing_model(
        m::_TreeEvents, y_t::_EventData, Y_t
    )
    return _observed_events(m, m.counts, y_t, Y_t)
end

@model function _observed_events(m, ::Nothing, y_t, Y_t)
    tree ~ to_submodel(y_t.drawn, false)
    return (; y_t = (;), expected = (;))
end

@model function _observed_events(m, counts, y_t, Y_t)
    tree ~ to_submodel(y_t.drawn, false)
    if tree === nothing
        T = _no_density(__varinfo__)
        return (;
            y_t = y_t.counts,
            expected = _empty(counts.streams, promote_type(eltype(Y_t), T)),
        )
    end
    inner ~ to_submodel(
        _delayed_counts(tree, counts, m.max_delay, y_t.counts, Y_t), false
    )
    return (; inner.y_t, inner.expected)
end

# Parameters without a density give no tree, and the counts have nothing to add.
# A tree missing anywhere else would leave the counts out of the density.
# Gives the number type of the density.
function _no_density(varinfo)
    hasacc(varinfo, Val(:LogLikelihood)) || return Union{}
    lp = getloglikelihood(varinfo)
    lp == -Inf || throw(
        ArgumentError(
            "the parameters of the event tree have a density but no tree was " *
                "returned, so the counts cannot be scored"
        )
    )
    return typeof(lp)
end

# No expected counts, in the type that they have otherwise.
# A model that returns one of two types cannot be compiled by Enzyme in Wren.
_empty(::NamedTuple{ks}, ::Type{T}) where {ks, T} =
    NamedTuple{ks}(map(_ -> T[], ks))

function _delayed_counts(tree, counts, max_delay, y_t, Y_t)
    expected = _expected_counts(tree, counts.streams, max_delay, Y_t)
    return as_turing_model(counts, y_t, expected)
end

# The expected series of each counted event.
# Everyone who has an event is counted, whatever the records are truncated on.
function _expected_counts(
        tree, ::NamedTuple{ks}, max_delay, Y_t
    ) where {ks}
    whole = _whole_tree(tree)
    first_event = first(event_names(whole))
    delays = lower(whole, Expectation; max_delay, cutoff = nothing)
    return NamedTuple{ks}(
        map(ks) do event
            event === first_event && return Y_t[(max_delay + 1):end]
            _delayed(delays[event], Y_t, length(Y_t))
        end
    )
end
_whole_tree(tree) = tree
_whole_tree(tree::TruncatedTree) = tree.tree

_score_records(tree, ::Nothing) = 0.0
_score_records(tree, records) = logpdf(tree, records)

# The rows of a table as records of the tree, sorted by which dates are missing
# and with repeats counted.
function _records(tree, table)
    names = event_names(tree)
    columns = columntable(table)
    _check_columns(names, columns)
    events = map(name -> columns[name], names)
    rows = eachindex(first(events))
    n = get(columns, :n, fill(1, length(rows)))
    records = NamedTuple[]
    for i in rows
        # The cut-off day is covered to its end.
        record = (;
            NamedTuple{names}(map(days -> _day(days[i]), events))...,
            interval = 1.0, obs_time = float(columns.cut_off[i] + 1),
        )
        append!(records, fill(record, n[i]))
    end
    return group_records(tree, records)
end
_day(day) = float(day)
_day(::Missing) = missing

function _check_columns(names, columns)
    wanted = (names..., :cut_off)
    absent = filter(name -> !haskey(columns, name), wanted)
    isempty(absent) || throw(
        ArgumentError(
            "the records need a column for each event and `cut_off`; " *
                "missing $(join(absent, ", "))"
        )
    )
    any(ismissing, columns[first(names)]) && throw(
        ArgumentError(
            "each record needs a day for its first event, " *
                "`$(first(names))`"
        )
    )
    for name in names
        late = findfirst(
            i -> columns[name][i] !== missing &&
                columns[name][i] > columns.cut_off[i], eachindex(columns[name])
        )
        late === nothing || throw(
            ArgumentError(
                "row $late has `$name` after its `cut_off`"
            )
        )
    end
    return nothing
end

end
