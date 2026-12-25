# 2D reporting-triangle nowcasting (epinowcast-style): the reference-date ×
# reporting-delay triangle data structure and the per-cell observation model.

@doc raw"""
A **reporting triangle**: the reference-date × reporting-delay count matrix with
the not-yet-reported cells masked off.

`counts[t, d + 1]` is the number of events with reference day `t` first reported
at delay `d = 0, 1, …, Dmax`. A cell is **observed** at the present time `now`
iff `t + d ≤ now`; the remaining lower-right cells have not yet been reported and
are masked out by `observed`. This is the native object of epinowcast-style
nowcasting: it keeps the full joint reference-day × delay structure rather than
collapsing it to a per-reference-day observed-so-far total (the marginal that
[`RightTruncate`](@ref) conditions on — see the consistency note below).

Build one with [`define_y_t`](@ref) from either a dense matrix or a long-form
table of `(reference, delay, count)` rows; pass it as the `y_t` data to a
[`ReportTriangle`](@ref) observation model.

## Consistency with right-truncation (CDF-scaling)

Summing the **observed** cells of reference day `t` (delays `d = 0 … now − t`)
gives `Σ_d counts[t, d+1]`, the observed-so-far total — which in expectation is
`μ_t · F[(now − t) + 1]`, exactly the CDF-scaled expected observed-so-far that
[`RightTruncate`](@ref) conditions on. So the observed row-sums of the triangle
are the marginal of the joint model; the triangle additionally models how that
total is split across delays.

## Fields

  - `counts`: the `N[t, d+1]` count matrix (reference day × delay). Unobserved
    cells are ignored by [`ReportTriangle`](@ref); they may hold `missing`, `0`,
    or any placeholder.
  - `observed`: the boolean mask of reported cells (`t + d ≤ now`).
  - `Dmax`: the maximum reporting delay (the number of delay columns is
    `Dmax + 1`, delays `0 … Dmax`).

# Examples
```jldoctest ReportingTriangle; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: define_y_t
# A 4 × 3 matrix (reference days 1..4, delays 0..2); now = 4.
N = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
rt = define_y_t(ReportTriangle(PoissonError(), [0.5, 0.3, 0.2]), N, fill(20.0, 4))
rt.observed
nothing
# output
```
"""
struct ReportingTriangle{A <: AbstractMatrix, M <: AbstractMatrix{Bool}}
    "The `N[t, d+1]` reference-day × delay count matrix."
    counts::A
    "The boolean mask of reported cells (`t + d ≤ now`)."
    observed::M
    "The maximum reporting delay (delay columns are `0 … Dmax`)."
    Dmax::Int
end

# A `ReportingTriangle` keeps its counts in a struct field, which DynamicPPL
# cannot see into, so that field is narrowed with the rest of the data before
# the triangle is stored on the model.
function concrete_observations(y::ReportingTriangle)
    counts = concrete_observations(y.counts)
    counts === y.counts && return y
    return ReportingTriangle(counts, y.observed, y.Dmax)
end

# Build the `t + d ≤ now` observation mask for an `n × (Dmax + 1)` triangle.
function _triangle_mask(n::Int, Dmax::Int, now::Int)
    return BitMatrix([t + d <= now for t in 1:n, d in 0:Dmax])
end

@doc raw"""
A composable reporting-delay PMF component: a `Distribution` (or a precomputed
vector) turned into the reporting-delay PMF `p` (delays `0 … Dmax`), for use as
the delay submodel of [`ReportTriangle`](@ref).

Sampling `as_turing_model(c::ReportingPMF, n)` returns the length-`(Dmax + 1)` PMF
(the argument `n` is the role-interface series length and is ignored — the PMF is
indexed by delay, not reference day). The PMF is non-negative and sums to one;
`Dmax = length(pmf) - 1`.

The PMF is worked out once and held constant.
For a delay with priors, give [`ReportTriangle`](@ref) an
[`UncertainDelay`](@ref) instead.

## Constructors

  - `ReportingPMF(distribution; max_delay, cutoff, width)` — discretise a
    continuous reporting-delay distribution, with the keywords of
    [`LatentDelay`](@ref).
  - `ReportingPMF(pmf)` — from a precomputed delay PMF (non-negative, sums to 1).

# Examples
```jldoctest ReportingPMF; output = false
using ComposableTuringIDModels, Distributions
c = ReportingPMF(truncated(Normal(2.0, 1.0), 0.0, Inf))
as_turing_model(c, 10)()
nothing
# output
```

## Fields

  - `pmf`: the reporting-delay PMF `p` (delays `0 … Dmax`, non-negative, sums to
    1); `Dmax = length(pmf) - 1`.
"""
struct ReportingPMF{T <: Union{AbstractVector{<:Real}, Convolution}} <:
    AbstractPriorModel
    "The reporting-delay PMF, or the operator built from a distribution."
    pmf::T

    function ReportingPMF(pmf::T) where {T <: AbstractVector{<:Real}}
        all(>=(0), pmf) || throw(
            ArgumentError("Delay PMF must be non-negative")
        )
        isapprox(sum(pmf), 1) || throw(ArgumentError("Delay PMF must sum to 1"))
        return new{T}(pmf)
    end
    # The masses of a distribution sum to less than one by the share past the
    # last lag, so they are held as the operator they build.
    ReportingPMF(delay::T) where {T <: Convolution} = new{T}(delay)
end

function ReportingPMF(distribution::ContinuousDistribution; kwargs...)
    return ReportingPMF(_delay_operator(distribution; kwargs...))
end

# The maximum reporting delay carried by the PMF component (delays `0 … Dmax`).
_pmf_Dmax(c::ReportingPMF) = length(_masses(c.pmf)) - 1
_pmf_Dmax(u::UncertainDelay) = _uncertain_lags(u) - 1
function _pmf_Dmax(delay)
    throw(
        ArgumentError(
            "ReportTriangle needs a delay with a longest delay: a pmf, a " *
                "distribution, a ReportingPMF, an UncertainDelay or " *
                "ReportEffects; got a " *
                "$(nameof(typeof(delay)))"
        )
    )
end
_masses(pmf::AbstractVector) = pmf
_masses(delay::Convolution) = delay.kernel

@model function as_turing_model(c::ReportingPMF, n::Int)
    return _masses(c.pmf)
end

@doc raw"""
A **2D reporting-triangle** observation model (epinowcast-style nowcasting), the
*joint* counterpart to the [`RightTruncate`](@ref) marginal.

`ReportTriangle` consumes the expected eventual totals `Y_t = μ_t` (per reference
day, the same quantity the infection pipeline produces) together with a
reporting-delay PMF `p` drawn from a **submodel**, expands them to per-cell
expected means `μ_{t,d} = μ_t · p[d + 1]`, and scores **only the observed cells**
of a [`ReportingTriangle`](@ref) (`t + d ≤ now`) under a per-cell count error
model. The not-yet-reported cells are never sampled in a fit, and `Y_t` stays the
expected eventual total.

For a nowcast, rebuild the model with a [`ReportingTriangle`](@ref) that has
`missing` in the cells not yet reported and marks every cell as observed.
`predict` then draws those cells and keeps the others, and the sum over delays is
the total for each day.

Each observed cell is an independent draw about its mean from `error_model`.

The delay is fixed when it is a PMF or a distribution, held in a
[`ReportingPMF`](@ref).
With an [`UncertainDelay`](@ref) it is estimated from the triangle, and its
parameters are named `delay.…` in a chain.
If one of those parameters is a process, each reference day has its own delay.
With [`ReportEffects`](@ref) around it, the delay also changes with the day of the
report.

The delay is not rescaled to add up to one by its longest delay.
Any share past it is missing from the triangle but still counted in `Y_t`, so a
long delay that is cut short gives a higher total than a rescaled one would.
Truncate a fixed distribution to rescale it.

A distribution is discretised as [`LatentDelay`](@ref) discretises it, so the
triangle's per-cell means and the right-truncation nowcast share one delay.

## Constructors

  - `ReportTriangle(error_model, delay_model)` — from a
    [`ReportingPMF`](@ref), an [`UncertainDelay`](@ref) or
    [`ReportEffects`](@ref); `Dmax` is read from it.
  - `ReportTriangle(error_model, pmf::AbstractVector)` — wrap a precomputed delay
    PMF (non-negative, sums to 1) in the default [`ReportingPMF`](@ref).
  - `ReportTriangle(error_model, distribution; max_delay, cutoff, width)` —
    wrap a continuous reporting-delay distribution in a
    [`ReportingPMF`](@ref).

## The `y_t` data contract

The observation data is a [`ReportingTriangle`](@ref), built through the shared
[`define_y_t`](@ref) hook from either a matrix or a long-form table:

```julia
y_t = define_y_t(obs, N, Y_t)                       # from a count matrix
y_t = define_y_t(obs, reports, Y_t; now = now)      # from (reference, delay, count) rows
```

A count matrix can also be given as it is.
Its last reference day is lined up with the last expected value, as a series is,
so expected values before its first one are not observed.
For several groups use [`SplitObservations`](@ref), with a matrix or a
`ReportingTriangle` for each one, such as `(young = N1, old = N2)`.

Pass `y_t = missing` to **simulate**: `ReportTriangle` builds a fully observed
triangle (`now = n + Dmax`) of `missing` cells and fills them predictively.

## Fields

  - `error_model`: the per-cell count-error model (e.g. [`PoissonError`](@ref),
    [`NegativeBinomialError`](@ref)).
  - `delay_model`: the reporting delay, over delays `0 … Dmax`; cell `(t, d)`
    has expected mean `Y_t[t] · p[d + 1]`.

# Examples
```jldoctest ReportTriangle; output = false
using ComposableTuringIDModels, Distributions
obs = ReportTriangle(PoissonError(), truncated(Normal(2.0, 1.0), 0.0, Inf))
# Simulate a triangle for 15 reference days of expected total 50.
sim = as_turing_model(obs, missing, fill(50.0, 15))()
sim.y_t.observed
nothing
# output
```

A log-normal delay whose parameters are estimated from the triangle:

```jldoctest ReportTriangle; output = false
delay = UncertainDelay(
    LogNormal, [Normal(1.0, 0.3), truncated(Normal(0.5, 0.2), 0, Inf)];
    max_delay = 10)
obs = ReportTriangle(NegativeBinomialError(), delay)
rand(as_turing_model(obs, missing, fill(50.0, 15)))
nothing
# output
```
"""
struct ReportTriangle{
        E <: AbstractObservationErrorModel,
        D <: AbstractPriorModel,
    } <: AbstractObservationModel
    "The per-cell count-error model."
    error_model::E
    "The reporting delay, over delays `0 … Dmax`."
    delay_model::D

    function ReportTriangle(
            error_model::E, delay_model::D
        ) where {E <: AbstractObservationErrorModel, D <: AbstractPriorModel}
        # Stops here if the delay has no longest delay to size a triangle with.
        _pmf_Dmax(delay_model)
        return new{E, D}(error_model, delay_model)
    end
end

function ReportTriangle(;
        error_model::AbstractObservationErrorModel,
        delay_model::AbstractPriorModel
    )
    return ReportTriangle(error_model, delay_model)
end

function ReportTriangle(
        error_model::E,
        pmf::T
    ) where {
        E <: AbstractObservationErrorModel, T <: AbstractVector{<:Real},
    }
    return ReportTriangle(error_model, ReportingPMF(pmf))
end

function ReportTriangle(
        error_model::AbstractObservationErrorModel,
        distribution::ContinuousDistribution; kwargs...
    )
    return ReportTriangle(error_model, ReportingPMF(distribution; kwargs...))
end

# The maximum reporting delay carried by the model, covering delays `0 … Dmax`.
# Read statically from the delay submodel so `define_y_t` can size the triangle
# before the PMF is sampled.
_triangle_Dmax(o::ReportTriangle) = _pmf_Dmax(o.delay_model)

@doc raw"""
Build the [`ReportingTriangle`](@ref) data a [`ReportTriangle`](@ref) scores.

Dispatched on [`ReportTriangle`](@ref) as the triangle method of the shared
[`define_y_t`](@ref) data-unpacking hook (the vector / `NamedTuple` methods serve
the per-time-point error families). It accepts:

  - a [`ReportingTriangle`](@ref) — returned unchanged (already built);
  - a dense matrix `N[t, d+1]` — the present time defaults to `now = size(N, 1)`
    (the last reference day), masking cell `(t, d)` observed iff `t + d ≤ now`;
  - a long-form table of `(reference, delay, count)` rows (any `Tables.jl` table,
    e.g. a `DataFrame`) — accumulated into the matrix, with `now` supplied as a
    keyword;
  - `missing` — a fully observed triangle of `missing` cells for predictive
    simulation (`now = n + Dmax`, so every delay of every reference day is
    reported).

# Arguments

  - `obs_model`: the [`ReportTriangle`](@ref) model (fixes `Dmax`).
  - `y_t`: the raw data — a [`ReportingTriangle`](@ref), a matrix, a long-form
    table, or `missing`.
  - `Y_t`: the expected eventual-total series (its length `n` sets the number of
    reference days when sizing a `missing` triangle).

# Keyword Arguments

  - `now`: the present time used for the `t + d ≤ now` mask. Defaults to the
    number of reference days for a matrix, and is required for a long-form table.
  - `reference`, `delay`, `count`: the column names in a long-form table
    (defaults `:reference`, `:delay`, `:count`).

# Examples
```jldoctest define_y_t_triangle; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: define_y_t
obs = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])      # Dmax = 2
N = [10 5 2; 12 6 3; 14 7 4]                            # 3 reference days
define_y_t(obs, N, fill(20.0, 3)).observed
nothing
# output
```
"""
function define_y_t(obs_model::ReportTriangle, y_t::ReportingTriangle, Y_t)
    Dmax = _triangle_Dmax(obs_model)
    y_t.Dmax == Dmax || throw(
        ArgumentError(
            "The triangle's Dmax ($(y_t.Dmax)) must match the " *
                "model's delay PMF (Dmax = $Dmax)"
        )
    )
    return y_t
end

function define_y_t(obs_model::ReportTriangle, y_t::Missing, Y_t)
    n = length(Y_t)
    Dmax = _triangle_Dmax(obs_model)
    counts = Matrix{Missing}(missing, n, Dmax + 1)
    # Simulating: every cell is reported, so take `now` past the last delay of
    # the last reference day (`now = n + Dmax`) — the full rectangle is
    # observed.
    observed = _triangle_mask(n, Dmax, n + Dmax)
    return ReportingTriangle(counts, observed, Dmax)
end

function define_y_t(
        obs_model::ReportTriangle, y_t::AbstractMatrix, Y_t; now::Int = size(
            y_t, 1
        )
    )
    n = size(y_t, 1)
    Dmax = _triangle_Dmax(obs_model)
    size(y_t, 2) == Dmax + 1 || throw(
        DimensionMismatch(
            "The count matrix has $(size(y_t, 2)) delay columns; " *
                "the model expects Dmax + 1 = $(Dmax + 1)"
        )
    )
    observed = _triangle_mask(n, Dmax, now)
    return ReportingTriangle(y_t, observed, Dmax)
end

function define_y_t(
        obs_model::ReportTriangle, reports, Y_t; now::Int,
        reference::Symbol = :reference, delay::Symbol = :delay,
        count::Symbol = :count
    )
    # Long-form `(reference, delay, count)` rows → the dense `N[t, d+1]` matrix.
    n = length(Y_t)
    Dmax = _triangle_Dmax(obs_model)
    rows = rowtable(reports)
    N = zeros(Int, n, Dmax + 1)
    for r in rows
        t = getproperty(r, reference)
        d = getproperty(r, delay)
        (1 <= t <= n) || throw(
            ArgumentError("reference day $t out of range 1:$n")
        )
        (0 <= d <= Dmax) || throw(
            ArgumentError("delay $d out of range 0:$Dmax")
        )
        N[t, d + 1] += getproperty(r, count)
    end
    return define_y_t(obs_model, N, Y_t; now = now)
end

# The reporting triangle is assembled, and its count matrix narrowed, before the
# model is built rather than inside the model body.
# Everything the body needs is then one of its own arguments, and DynamicPPL
# deepcopies an argument that still holds a `missing`, so a ready-built
# `ReportingTriangle` handed in by a caller is never written to.
# Doing any of it in the body also puts a run-time type computation on the AD
# path, which crashes Mooncake's compiler with "Unreachable reached" when the
# count matrix's element type is not known at inference time.
function as_turing_model(obs_model::ReportTriangle, y_t, Y_t)
    tri = define_y_t(obs_model, y_t, Y_t)
    days = size(tri.observed, 1)
    days <= length(Y_t) || throw(
        DimensionMismatch(
            "The triangle has $days reference days; Y_t has $(length(Y_t))"
        )
    )
    counts = concrete_observations(tri.counts)
    return _report_triangle_model(
        obs_model, counts, tri.observed, tri.Dmax, Y_t
    )
end

# The share of reference day `t` reported at delay `d`, from one delay for every
# day or from one per day.
_delay_mass(pmf::AbstractVector{<:Real}, t, d) = pmf[d + 1]
_delay_mass(pmfs::AbstractVector{<:AbstractVector}, t, d) = pmfs[t][d + 1]
_delay_mass(pmfs::AbstractMatrix, t, d) = pmfs[d + 1, t]

# `y_t` is the bare count matrix so the tilde below scores `y_t[t, d + 1]`, a
# model argument.
# DynamicPPL then treats concrete cells as conditioned observations rather than
# latent variables to link, and `missing` ones as predictive draws to fill in.
@model function _report_triangle_model(obs_model, y_t, observed, Dmax, Y_t)
    # The last reference day is the last expected value, so expected values
    # before the first reference day are not observed.
    n = size(observed, 1)
    before = length(Y_t) - n

    delay ~ as_turing_submodel(obs_model.delay_model, n; prefix = true)

    # Per-cell error priors (e.g. the NegBin cluster factor) are shared across
    # all observed cells, sampled once from the inner error family.
    priors ~ to_submodel(
        generate_observation_error_priors(obs_model.error_model, missing, Y_t),
        false,
    )

    for t in 1:n, d in 0:Dmax

        observed[t, d + 1] || continue
        # Expected cell mean: eventual total × reporting-delay PMF at this
        # delay.
        μ = float(Y_t[before + t] * _delay_mass(delay, t, d))
        y_t[t, d + 1] ~ observation_error(obs_model.error_model, μ, priors...)
    end
    # `expected` is the eventual-total series `Y_t` (uniform contract).
    return (; y_t = ReportingTriangle(y_t, observed, Dmax), expected = Y_t)
end

_estimates_delay(model::ReportTriangle) = model.delay_model isa _DrawnDelay
