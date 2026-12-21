# Independent per-stratum paths: the same path model drawn once per stratum,
# with no cross-stratum relationship at all.

@doc raw"""
Draw `n_strata` independent copies of a path model, one per stratum.

Built with `as_turing_model(m, (n_strata, n_time))`, `Replicate` draws `model`
`n_strata` times over the time axis, each draw prefixed by its stratum index
so the variables of stratum `g` never collide with stratum `h`, and stacks the
results into a `n_strata × n_time` matrix. There is no cross-stratum
relationship: every stratum's path is independent of every other's.

The stratum count `n_strata` is part of the model, as a field and in its type,
and the shape given to `as_turing_model` must agree with it.
Holding it in the type lets the draws be written out one per stratum, which
keeps the variable names `stratum1`, `stratum2`, … and lets the compiler infer
a concrete type for the model.
Up to `_MAX_UNROLLED_STRATA` strata are written out that way, and more fall back
to a loop that works but is not type stable.

Two uses:

  - on its own, in a strata slot, e.g.
    `rt = Replicate(RandomWalk(); n_strata = 3)` gives three fully independent
    `R_t` paths with no shared structure at all;
  - in [`Stratify`](@ref)'s `across` slot, e.g.
    `Stratify(RandomWalk(), Replicate(RandomWalk(); n_strata = 3))` gives per-stratum
    deviations that vary in time rather than a single constant per-stratum
    offset — see [`across_shape`](@ref), which `Replicate` overrides to draw
    the full `(n_strata, n_time)` shape.

The `model` slot takes a raw prior (a bare `Distribution`, or a latent/prior
model), sampled through [`as_turing_submodel`](@ref); a bare `Distribution` is
auto-wrapped in an [`Intercept`](@ref) (a constant path), the same PATH
convention used elsewhere (e.g. [`RandomWalk`](@ref)'s `ϵ_t`).

## Fields

  - `model`: the path model drawn independently for each stratum.
  - `n_strata`: the number of strata.

# Examples
```jldoctest Replicate; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Replicate, RandomWalk
# 3 fully independent random-walk paths over a 20-step time axis.
rep = Replicate(RandomWalk(); n_strata = 3)
size(as_turing_model(rep, (3, 20))())
nothing
# output
```
"""
struct Replicate{M <: PriorLike, N} <: AbstractPriorModel
    "The path model drawn independently for each stratum."
    model::M
    "The number of strata."
    n_strata::Int

    # The fields in declaration order, which is the form a field-wise rebuild
    # supplies.
    # The count is also kept in the type, as `N`.
    function Replicate(model, n_strata::Integer)
        n_strata > 0 || throw(
            ArgumentError("n_strata must be greater than 0")
        )
        # A length-`n_time` path slot, so a bare `Distribution` is wrapped in an
        # `Intercept`.
        # The wrapping lives in an inner constructor because the default outer
        # one would be more specific than a plain `Replicate(model, n) = ...`
        # method, and so would win and leave the slot unwrapped.
        wrapped = path_prior(model)
        return new{typeof(wrapped), Int(n_strata)}(wrapped, Int(n_strata))
    end
end

function Replicate(model; n_strata::Integer)
    return Replicate(model, n_strata)
end

_stratum_count(::Replicate{M, N}) where {M, N} = N

# The draws are written out, one per stratum, for each count up to
# `_MAX_UNROLLED_STRATA`.
# A loop over a run-time count makes the objective infer `Any`, because the
# prefix of each stratum is then a run-time `Symbol`.
const _MAX_UNROLLED_STRATA = 16

for N in 1:_MAX_UNROLLED_STRATA
    names = [Symbol(:drawn_, g) for g in 1:N]
    steps = map(1:N) do g
        quote
            $(names[g]) ~ to_submodel(
                prefix(
                    as_turing_model(m.model, n_time),
                    Val($(QuoteNode(Symbol(:stratum, g))))
                ),
                false
            )
        end
    end
    @eval @model function _replicate(
            m::Replicate{M, $N}, n_time
        ) where {M}
        $(steps...)
        return permutedims(reduce(hcat, ($(names...),)))
    end
end

# More strata than that are drawn in a loop.
@model function _replicate_loop(m::Replicate, n_time)
    # Draw stratum 1 up front to fix the element type: a boxed `Vector{Any}`
    # defeats Enzyme's type analysis.
    drawn_1 ~ to_submodel(
        prefix(as_turing_model(m.model, n_time), Symbol(:stratum, 1)),
        false
    )
    paths = Vector{typeof(drawn_1)}(undef, m.n_strata)
    paths[1] = drawn_1
    for g in 2:m.n_strata
        drawn_g ~ to_submodel(
            prefix(as_turing_model(m.model, n_time), Symbol(:stratum, g)),
            false
        )
        paths[g] = drawn_g
    end
    return permutedims(reduce(hcat, paths))
end

function as_turing_model(m::Replicate, n::Dims{2})
    n[1] == m.n_strata || throw(
        DimensionMismatch(
            "a Replicate of $(m.n_strata) strata was asked for $(n[1])"
        )
    )
    _stratum_count(m) <= _MAX_UNROLLED_STRATA || return _replicate_loop(m, n[2])
    return _replicate(m, n[2])
end

# `Replicate` spans both axes itself, so `Stratify`'s `across` slot must draw
# the full shape rather than the bare stratum count the default gives.
across_shape(::Replicate, n::Dims{2}) = n
