module ComposableTuringIDModelsComposedDistributionsExt

# Score counts and individual records against one event tree.
# DistributionsInference draws the parameters of the tree, ComposedDistributions
# scores each record, and LoweredDistributions gives the delay to each count.

using ComposableTuringIDModels: ComposableTuringIDModels, ObservedEvents,
    as_turing_model, concrete_observations, _delayed, _prepare_data
using ComposedDistributions: AbstractComposedDistribution, TruncatedTree,
    event_names
using DistributionsInference: estimated_rows, to_turing
using Distributions: logpdf
using DynamicPPL: @addlogprob!, @model, getloglikelihood, hasacc, to_submodel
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
    groups = _has_records(y_t) ? _grouped_records(names, y_t.records) : ()
    counts = concrete_observations(_counts(m.counts, y_t))
    return _EventData(_draw_tree(m.tree, groups), counts)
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

function _draw_tree(tree, groups)
    isempty(estimated_rows(tree)) && return _known_tree(tree, groups)
    return to_turing(tree, groups; prefix = :events, loglik = _score_records)
end
@model function _known_tree(tree, groups)
    @addlogprob! _score_records(tree, groups)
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
    return (; y_t = (;), expected = (;), tree)
end

@model function _observed_events(m, counts, y_t, Y_t)
    tree ~ to_submodel(y_t.drawn, false)
    if tree === nothing
        _check_no_density(__varinfo__)
        return (; y_t = y_t.counts, expected = nothing, tree)
    end
    inner ~ to_submodel(
        _delayed_counts(tree, counts, m.max_delay, y_t.counts, Y_t), false
    )
    return (; inner.y_t, inner.expected, tree)
end

# Parameters without a density give no tree, and the counts have nothing to add.
# A tree missing anywhere else would leave the counts out of the density.
function _check_no_density(varinfo)
    hasacc(varinfo, Val(:LogLikelihood)) || return nothing
    getloglikelihood(varinfo) == -Inf || throw(
        ArgumentError(
            "the parameters of the event tree have a density but no tree was " *
                "returned, so the counts cannot be scored"
        )
    )
    return nothing
end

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

function _score_records(tree, groups)
    return sum(group -> _score_group(tree, group), groups; init = 0.0)
end

function _score_group(tree, (; records, n))
    return sum(i -> n[i] * logpdf(tree, records[i]), eachindex(records))
end

# The rows of a table as records of the tree, in one group for each set of
# missing events, so that the records of a group have one type.
# Days are counted from the first event of the record, as only the time between
# events matters, and records that are then the same are scored once.
function _grouped_records(names, table)
    columns = columntable(table)
    _check_columns(names, columns)
    events = map(name -> columns[name], names)
    rows = eachindex(first(events))
    n = get(columns, :n, fill(1, length(rows)))
    records = [_record(names, events, columns.cut_off, i) for i in rows]
    return Tuple(
        map(unique(typeof.(records))) do R
            of_type = findall(r -> r isa R, records)
            distinct = unique(records[of_type])
            (;
                records = R[r for r in distinct],
                n = [
                    float(sum(n[i] for i in of_type if records[i] === r))
                        for r in distinct
                ],
            )
        end
    )
end

function _record(names, events, cut_off, i)
    origin = first(events)[i]
    days = map(c -> _since(origin, c[i]), events)
    # The cut-off day is covered to its end.
    return (;
        NamedTuple{names}(days)..., interval = 1.0,
        obs_time = float(cut_off[i] - origin + 1),
    )
end
_since(origin, day) = float(day - origin)
_since(origin, ::Missing) = missing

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
