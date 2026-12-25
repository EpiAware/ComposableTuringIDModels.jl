# Helpers shared by the infection models.

# The two models carrying a generation interval.
const _RenewalModel = Union{Renewal, StochasticRenewal}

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

# The prior of the seed, sampled as the average log infections over the series.
#
# Data over the whole series say more about that average than about the day
# before it. It is worked out from the growth that each day's reproduction
# number gives, which is close enough for a coordinate and costs no second
# renewal.
# Noise and a pool that runs out break that link.
_around_infections(infection::StochasticRenewal, Z_t, interval) =
    infection.initialisation
function _around_infections(infection::Renewal, Z_t, interval)
    return _around_infections(
        infection.initialisation, infection.transformation, infection, Z_t,
        interval
    )
end
_around_infections(prior, transformation, infection, Z_t, interval) = prior
function _around_infections(
        prior::UnivariateDistribution, ::typeof(exp), infection, Z_t, interval
    )
    average = _average_level(Z_t) / _mean_lag(interval)
    moves = infection.around_average && !_has_bound(prior) &&
        !any(_breaks_the_link, infection.modifiers)
    return _SampledAround(prior, moves ? average : zero(average))
end
_breaks_the_link(modifier) =
    is_noise(modifier) || modifier isa SusceptibleDepletion

# The mean over days, and strata, of the sum of the days so far.
function _average_level(steps::AbstractVecOrMat)
    n = size(steps, ndims(steps))
    total = zero(eltype(steps))
    for i in CartesianIndices(steps)
        total += (n + 1 - last(Tuple(i))) * steps[i]
    end
    return total / length(steps)
end

_mean_lag(g::AbstractVector) = sum(i -> i * g[i], eachindex(g))
_mean_lag(g::AbstractMatrix) =
    sum(i -> last(Tuple(i)) * g[i], CartesianIndices(g)) / size(g, 1)

# Everything both renewal models do before their recursions diverge.
#
# Called through `to_submodel(..., false)`, which keeps `Z_t`,
# `generation_time`, `init_incidence`, `coupling` and `modifiers` at the names
# they carry when drawn inline.
@model function _renewal_setup(infection::_RenewalModel, n::ModelShape)
    Z_t ~ as_turing_submodel(infection.rt, n)
    Rt = infection.transformation.(Z_t)

    # An inferred generation interval is sampled through the single seam, with
    # the lag-0 bin dropped and the remainder renormalised per draw, so the
    # gradient flows through the discretisation.
    if infection.generation_time isa AbstractPriorModel
        generation_time ~ as_turing_submodel(
            infection.generation_time, _generation_time_shape(n)...;
            prefix = true
        )
        interval = _drop_lag_zero(generation_time)
    else
        interval = infection.generation_time
    end

    # The `initialisation` slot is either a level at ``t_0`` or a whole seeding
    # path drawn at the incidence window's own shape.
    # Both branches are decided by the slot's type, so nothing is chosen at run
    # time.
    if infection.initialisation isa SeedingPath
        init_incidence ~ as_turing_submodel(
            infection.initialisation.model,
            _seeding_shape(n, _n_lags(interval)); prefix = true
        )
    else
        init_incidence ~ as_turing_submodel(
            _around_infections(infection, Z_t, interval), _n_strata(n);
            prefix = true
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
        @assert n_seed == _n_lags(interval) "a `SeedingPath` must draw one " *
            "value per generation-interval lag, but it drew $(n_seed) for " *
            "$(_n_lags(interval)) lags"
    else
        I₀ = infection.transformation.(_seed(init_incidence, n))
        I_seed = CR.exponential_history(
            I₀, _init_rate(_first_step(Rt), interval), _n_lags(interval)
        )
    end
    return (; Z_t, Rt, interval, coupling, modifiers, I_seed)
end
