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
processes would otherwise collide on variable names (e.g. two [`RandomWalk`](@ref)s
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
using ComposableTuringIDModels: RandomWalk
north = DirectInfections(; Z = RandomWalk(), initialisation = Normal(log(50.0), 0.2))
south = DirectInfections(; Z = RandomWalk(), initialisation = Normal(log(20.0), 0.2))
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

# One prefixed submodel per stratum, written out for each stratum count.
# A loop over a run-time count, or a recursion through nested submodels, makes
# the objective infer `Any`, as does a prefix that is a run-time `Symbol`.
const _MAX_UNROLLED_STRATA = 6

for N in 1:_MAX_UNROLLED_STRATA
    names = [Symbol(:res, i) for i in 1:N]
    steps = map(1:N) do i
        quote
            $(names[i]) ~ to_submodel(
                prefix(as_turing_model(models[$i], n), Val(ks[$i])), false
            )
        end
    end
    Is = [:($(names[i]).I_t) for i in 1:N]
    Zs = [:($(names[i]).Z_t) for i in 1:N]
    @eval @model function _combine_infections(
            model::CombineInfections{<:NTuple{$N, Any}, P, K}, n
        ) where {P, K}
        models = model.models
        ks = K
        $(steps...)
        I_t = permutedims(reduce(hcat, ($(Is...),)))
        Z_t = NamedTuple{ks}(($(Zs...),))
        return (; I_t, Z_t)
    end
end

# More strata than that fall back to a loop, which works but is not type
# stable.
@model function _combine_loop(model::CombineInfections, n)
    n_strata = length(model.models)
    Is = Vector{Any}(undef, n_strata)
    Zs = Vector{Any}(undef, n_strata)
    for i in 1:n_strata
        res ~ to_submodel(
            prefix(as_turing_model(model.models[i], n), Symbol(model.names[i])),
            false
        )
        Is[i] = res.I_t
        Zs[i] = res.Z_t
    end
    I_t = permutedims(reduce(hcat, Is))
    keysyms = Tuple(Symbol.(model.names))
    Z_t = NamedTuple{keysyms}(Tuple(Zs))
    return (; I_t, Z_t)
end

function as_turing_model(model::CombineInfections, n)
    length(model.models) <= _MAX_UNROLLED_STRATA ||
        return _combine_loop(model, n)
    return _combine_infections(model, n)
end
