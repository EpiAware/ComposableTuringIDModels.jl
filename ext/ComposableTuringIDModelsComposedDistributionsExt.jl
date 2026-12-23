module ComposableTuringIDModelsComposedDistributionsExt

# Score individual records against an event tree.
# DistributionsInference draws the parameters of the tree, and
# ComposedDistributions scores each record.

using ComposableTuringIDModels: ComposableTuringIDModels, ObservedEvents
using ComposedDistributions: AbstractComposedDistribution, event_names
using DistributionsInference: to_turing
using Distributions: logpdf, truncated
using DynamicPPL: @model, to_submodel
using Tables: columntable

const _TreeEvents = ObservedEvents{<:AbstractComposedDistribution}

function ComposableTuringIDModels.as_turing_model(m::_TreeEvents, y_t, Y_t)
    records = _grouped_records(event_names(m.tree), y_t.records)
    drawn = to_turing(
        m.tree, records; prefix = :events, loglik = _RecordScore(m.records)
    )
    return _observed_events(drawn, y_t)
end

@model function _observed_events(drawn, y_t)
    tree ~ to_submodel(drawn, false)
    return (; y_t, expected = (;), tree)
end

struct _RecordScore{R}
    selection::R
end
function (score::_RecordScore)(tree, groups)
    selected = _selected(tree, score.selection)
    return sum(group -> _score_group(selected, group), groups)
end
_selected(tree, ::Nothing) = tree
_selected(tree, ::Val{event}) where {event} = truncated(tree; on = event)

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
