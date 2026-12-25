# Stack several infection processes into one `infection-strata × time` `I_t`
# matrix.
# `SplitObservations` and `StrataMap` carry the observation-side mapping from
# that matrix
# onto observation streams.

@doc raw"""
Combine several infection processes into one `n_strata x n_time` `I_t` matrix.

Each model in `models` is drawn **independently** over the same series length
`n` — a genuinely different infection process per stratum (a different region,
a different pathogen variant), each with its own internal latent. Stratum `k`
is row `k` of the returned `I_t`, the same `inf_strata x time` orientation
[`StrataMap`](@ref) uses, so `CombineInfections` composes directly with
[`SplitObservations`](@ref) on the observation side: `IDModel(CombineInfections(models),
SplitObservations(template, W))` maps several distinct infection processes onto
observation streams through a weight matrix `W`, covering many-to-one (a
single aggregation row) and many-to-many (a general `W`).

Each sub-model is **deliberately prefixed** by its `names` entry before being
sampled as a submodel (like [`SplitObservations`](@ref)): two independent infection
processes would otherwise collide on variable names (e.g. two `RandomWalk`s
both naming their innovation `ϵ_t`), so this is one of the components that
prefixes on purpose rather than following the package's flat, prefix-off
default.

`n` stays a plain `Int` here. The stratum count is fixed by how many models
`models` holds, not by a shape argument, and each model runs its own
independent scan, so there is no shared incidence window for a `mixing`
operator to couple. See [`Renewal`](@ref)'s `mixing` slot and [Coupled patch
models](@ref tutorial-patches) for the couplable case.

## Fields

  - `models`: the vector of infection models, one per stratum.
  - `names`: the stratum names, used both as the submodel prefix and as the
    `Z_t` NamedTuple keys.

# Examples
```jldoctest CombineInfections; output = false
using ComposableTuringIDModels, Distributions
using ComposableTimeSeries: RandomWalk
north = DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal(log(50.0), 0.2))
south = DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal(log(20.0), 0.2))
model = CombineInfections([north, south], ["north", "south"])
sim = as_turing_model(model, 12)()
size(sim.I_t)   # 2 strata x 12 time points
nothing
# output
```
"""
struct CombineInfections{M <: Tuple, P <: AbstractVector{<:String}, K} <:
    AbstractInfectionModel
    "The tuple of infection models, one per stratum."
    models::M
    "The stratum names (submodel prefix and `Z_t` keys)."
    names::P

    # The names are also kept in the type, as the tuple of symbols `K`, because
    # `DynamicPPL.prefix` only infers a concrete model type from a `Val` or a
    # `VarName` and not from a run-time `String`.
    function CombineInfections(
            models::Union{AbstractVector, Tuple}, names::P
        ) where {P <: AbstractVector{<:String}}
        !isempty(models) || throw(
            ArgumentError("CombineInfections needs at least one model")
        )
        length(models) == length(names) || throw(
            DimensionMismatch(
                "The number of models ($(length(models))) and names " *
                    "($(length(names))) must be equal"
            )
        )
        # A tuple, so each stratum keeps its own concrete type.
        ms = Tuple(collect(models))
        return new{typeof(ms), P, Tuple(Symbol.(names))}(ms, names)
    end
end

function CombineInfections(models::Union{AbstractVector, Tuple})
    names = "inf" .* string.(1:length(models))
    return CombineInfections(models, names)
end

# Each model runs one series, so they are the strata of a shape that has them.
_member_length(models, n::Int) = n
function _member_length(models, n::Dims{2})
    length(models) == n[1] || throw(
        DimensionMismatch(
            "`CombineInfections` has $(length(models)) models but the data " *
                "has $(n[1]) strata"
        )
    )
    return n[2]
end

_define_draws(:_draw_infections)

@model function as_turing_model(
        model::CombineInfections{M, P, K}, n
    ) where {M, P, K}
    days = _member_length(model.models, n)
    members = map(m -> as_turing_model(m, days), model.models)
    models = _prefix_by_name(members, Val(K))
    drawn ~ to_submodel(_draw_infections(models), false)
    I_t = permutedims(reduce(hcat, map(d -> d.I_t, drawn)))
    Z_t = NamedTuple{K}(map(d -> d.Z_t, drawn))
    return (; I_t, Z_t)
end

_continue_draws(model::CombineInfections, fitted) = CombineInfections(
    map(m -> _continue_draws(m, fitted), model.models), model.names
)
