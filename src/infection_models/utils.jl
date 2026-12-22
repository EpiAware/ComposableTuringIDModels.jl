# Helpers and summaries shared by the infection models.

# The two models carrying a generation interval. They take the same arguments,
# so `expected_Rt` serves both.
const _RenewalModel = Union{Renewal, StochasticRenewal}

# The fixed generation interval of a renewal model, or a clear error when it is
# inferred.
# An uncertain interval varies per draw, so there is no single one to use.
function _fixed_gen_int(infection::_RenewalModel)
    infection.gen_int isa AbstractVector && return infection.gen_int
    throw(
        ArgumentError(
            "`expected_Rt` needs a fixed generation interval, " *
                "but this model has an inferred (uncertain) generation " *
                "interval that varies per draw. Summarise the sampled " *
                "interval per posterior draw instead."
        )
    )
end

@doc raw"""
Expected reproduction number ``R_t`` from a discrete generation interval and an
infection series.

```math
R_t = \frac{I_t}{\sum_{i=1}^{n} I_{t-i} g_i}
```

# Arguments

  - `gen_int`: the discrete generation interval weights (or a [`Renewal`](@ref)
    model, whose generation interval is used).
  - `infections`: the infection series (longer than the generation interval).

# Examples
```jldoctest expected_Rt; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: expected_Rt
expected_Rt([0.2, 0.3, 0.5], [100.0, 200, 300, 400, 500])
nothing
# output
```
"""
function expected_Rt(gen_int::AbstractVector, infections::Vector{<:Real})
    n = length(gen_int)
    n < length(infections) || throw(
        ArgumentError(
            "Infections vector must be longer than the " *
                "generation interval"
        )
    )
    denom_Rt = Convolution(gen_int; lags = 1:n)(infections; start = n + 1)
    return infections[(n + 1):end] ./ denom_Rt
end

function expected_Rt(infection::_RenewalModel, infections::Vector{<:Real})
    return expected_Rt(_fixed_gen_int(infection), infections)
end

# Shape helpers shared by `Renewal`, `DirectInfections` and `ExpGrowthRate`: how
# the initial-infections seed and the latent path are read at a `ModelShape`.

# The initial-infections seed is one value for a single series and one per
# stratum otherwise.
# Broadcast against `n::Dims{2}` gives the same seed to every stratum.
# The slot is a level, so a draw of any other length is an error rather than a
# silently collapsed path, and `SeedingPath` is the way to estimate a seeding
# window.
function _seed(x, ::Int)
    length(x) == 1 || throw(
        ArgumentError(
            "`initialisation` is the level of infections at t₀, so it must " *
                "draw one value for a single series, but it drew " *
                "$(length(x)). A `Renewal` can estimate a whole seeding " *
                "window instead: wrap the process in a `SeedingPath`."
        )
    )
    return only(x)
end
_seed(x::Real, n::Dims{2}) = fill(x, n[1])
function _seed(x::AbstractVector, n::Dims{2})
    length(x) == n[1] || throw(
        DimensionMismatch(
            "`initialisation` drew $(length(x)) values but the " *
                "model has $(n[1]) strata"
        )
    )
    return x
end

# One seed per stratum is a one-lag `strata × 1` history, and a single seed
# is the one value before the first step.
_strata_history(x::Real) = x
_strata_history(x::AbstractVector) = reshape(x, :, 1)

# The implied initial growth rate from a seed `R_t` and generation interval.
# A per-stratum interval is read row by row.
_init_rate(Rt₀, w::AbstractVector) = growth_rate(GrowthRate(w), Rt₀)
function _init_rate(Rt₀::AbstractVector, w::AbstractMatrix)
    return map(eachindex(Rt₀)) do g
        growth_rate(GrowthRate(view(w, g, :)), Rt₀[g])
    end
end

# Everything both renewal models do before their recursions diverge.
#
# Called through `to_submodel(..., false)`, which keeps `Z_t`, `gen`,
# `init_incidence`, `coupling` and `modifiers` at the names they carry when
# drawn inline.
@model function _renewal_setup(infection::_RenewalModel, n::ModelShape)
    Z_t ~ as_turing_submodel(infection.rt, n)
    Rt = infection.transformation.(Z_t)

    # An inferred generation interval is sampled through the single seam, with
    # the lag-0 bin dropped and the remainder renormalised per draw, so the
    # gradient flows through the discretisation.
    if infection.gen_int isa AbstractPriorModel
        gen ~ as_turing_submodel(
            infection.gen_int, _gen_int_shape(n)...; prefix = true
        )
        gen_int = _drop_lag_zero(gen)
    else
        gen_int = infection.gen_int
    end

    # The `initialisation` slot is either a level at ``t_0`` or a whole seeding
    # path drawn at the incidence window's own shape.
    # Both branches are decided by the slot's type, so nothing is chosen at run
    # time.
    if infection.initialisation isa SeedingPath
        init_incidence ~ as_turing_submodel(
            infection.initialisation.model,
            _seeding_shape(n, _n_lags(gen_int)); prefix = true
        )
    else
        init_incidence ~ as_turing_submodel(
            infection.initialisation, _n_strata(n); prefix = true
        )
    end

    # Resolve the coupling and the modifiers before the scan, so a mixing
    # model or a modifier carrying priors draws them here and hands back what
    # the recurrence uses.
    coupling ~ to_submodel(resolve_coupling(infection.mixing, n), false)
    modifiers ~ to_submodel(
        resolve_modifiers(infection.modifiers, n), false
    )

    # A seeding path is the incidence window itself; a level is decayed into one
    # at the growth rate implied by ``\mathcal R_1``.
    if infection.initialisation isa SeedingPath
        I_seed = infection.transformation.(init_incidence)
        n_seed = _n_lags(I_seed)
        @assert n_seed == _n_lags(gen_int) "a `SeedingPath` must draw one " *
            "value per generation-interval lag, but it drew $(n_seed) for " *
            "$(_n_lags(gen_int)) lags"
    else
        I₀ = infection.transformation.(_seed(init_incidence, n))
        I_seed = CR.exponential_history(
            I₀, _init_rate(_first_step(Rt), gen_int), _n_lags(gen_int)
        )
    end
    return (; Z_t, Rt, gen_int, coupling, modifiers, I_seed)
end
