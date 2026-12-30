# Renewal infection process model.

# A generation time given as a distribution, once discretised: the kernel of the
# days after an infection and the share of its own day, as `Recurrence` takes
# them.
const _FromDayZero = NamedTuple{(:kernel, :same_day)}

# What a generation time is given as: a pmf, a distribution to discretise or a
# prior model that draws the pmf.
const GenerationTime = Union{
    AbstractVector, Distribution, AbstractPriorModel, _FromDayZero,
}

@doc raw"""
Model unobserved infections via a time-varying renewal process driven by an
internally generated (log) reproduction number.

```math
Z_t \sim \text{latent}, \qquad
\mathcal R_t = g(Z_t), \qquad
I_t = \mathcal R_t \sum_{i=1}^{n-1} I_{t-i} g_i
```

where the latent model `rt` supplies the (log) reproduction number ``Z_t``, ``g``
is `transformation`, ``g_i`` is the discrete generation interval, and the
pre-window infections grow or decay at the rate the renewal has at
``\mathcal R_1``, mixing between strata included.
The ``R_t`` process is generated *inside* the model, so `as_turing_model` takes a
[`ModelShape`](@ref) `n` and returns the named tuple
`(; I_t, Rt, Z_t, I_seed)`, with `Rt` the reproduction number, `Z_t` the latent
path it is transformed from and `I_seed` the seeding window the scan started
from, which is not part of `I_t`.

The seeding window is deterministic unless `initialisation` is wrapped in a
[`SeedingPath`](@ref), which estimates the whole run-up instead of decaying a
single level.

Renewal is the one infection model that needs a generation interval, so it takes
one directly through the `generation_time` keyword, which dispatches on the value:
a discrete probability vector is used as-is, a `Distribution` is turned into
the share of each day (see the constructor), and a pmf-producing prior model
(e.g. an [`UncertainDelay`](@ref)) lets the generation interval itself be
**inferred** — its distribution's parameters carry priors and the interval is
rediscretised per draw through the [`as_turing_submodel`](@ref) seam.

A generation time given as a distribution, estimated or not, has a share ``g_0``
on day 0, and those infections happen on the day of the infection that led to
them, so the sum starts at ``i = 0``. Leaving them out would make ``R_t`` too
large for the same growth. A pmf starts at day 1, whether it is a vector or a
prior of your own that draws one.

Where ``\mathcal R_t g_0`` reaches 1 the infections of a single day have no limit.
They come out as huge or infinite, so a fit rejects such a value.

The recursion is run by ComposableRecurrences.jl as a `Recurrence` whose kernel
is the generation interval and whose gain is ``\mathcal R_t``.
[`AbstractRenewalModifier`](@ref)s, given positionally or through the
`modifiers` keyword, become its modifiers. Either form takes any generation
time and the
discretisation keywords, so a modifier and a continuous generation time compose:
`Renewal(Gamma(2, 1.5), SusceptibleDepletion(N); max_delay = 15)`. Passing a
[`SusceptibleDepletion`](@ref)`(N)` gives a renewal process with a fixed
population ``N`` and susceptible depletion
```math
I_t = S_{t-1} \left(1 - e^{-x_t / N}\right), \qquad
x_t = \mathcal R_t \sum_i I_{t-i} g_i, \qquad S_t = S_{t-1} - I_t.
```
Modifiers apply in the order given, and a modifier carrying priors (e.g. an
[`ImportedCases`](@ref) importation rate) draws them once before the scan, so
composing one takes no extra wiring:
`Renewal(generation_time, SusceptibleDepletion(N), ImportedCases(Normal(-1, 0.5)))`.

## Strata and coupling

Handing `rt` a [`Stratify`](@ref) (or [`Replicate`](@ref)) and calling
`as_turing_model(renewal, (n_strata, n_time))` runs one renewal recursion per
stratum. `R_t` is a `n_strata × n_time` matrix, each stratum has its own seed
(from a vector-valued `initialisation`, or the same scalar seed broadcast to
every stratum), and each stratum's incidence window advances on its own. To draw
a seed for each stratum from one prior, use `filldist(prior, n_strata)`, which
can be much faster to differentiate than a vector that repeats it. The
`mixing` keyword couples the strata by mixing the generation-interval
convolutions before ``R_t``, so the force of infection on stratum ``g`` is
``R_{g,t} \sum_h K_{gh} \sum_i g_i I_{h,t-i}``. It defaults to `I`
(`LinearAlgebra.I`), leaving strata uncoupled: a `Dims{2}` shape with no mixing
is `n_strata` independent single-series renewal processes sharing one model.
It also takes a `strata × strata × lags` array from [`pairwise_generation_time`](@ref),
whose per-pair intervals replace the shared one in the convolution; the shared
interval then only sets the seeding window, and must have as many lags. It
also takes an
[`AbstractMixingModel`](@ref) such as [`Gravity`](@ref); the patch-models
tutorial writes a custom coupling.

The generation interval, when inferred, is drawn at the shape the renewal needs:
one pmf for `n::Int`, one pmf per stratum for `n::Dims{2}`. Because each
parameter of an [`UncertainDelay`](@ref) is itself a prior slot, giving one a
[`Hierarchy`](@ref) partially pools that parameter across strata.
A partially pooled generation interval therefore needs no new component, e.g.
`UncertainDelay(LogNormal, [Hierarchy(), σ_prior]; max_delay = 14)` drawn at
`n_strata`.

## Fields

  - `generation_time`: the discrete generation interval vector (non-negative, sums to 1),
    or, for an inferred generation interval, the pmf-producing prior model.
  - `transformation`: the transformation between the unconstrained and
    constrained domains (default `exp`).
  - `rt`: the latent process model (an [`AbstractPriorModel`](@ref)) generating
    the (log) reproduction number. A length-`n` PATH slot: a bare `Distribution`
    here is auto-wrapped in an [`Intercept`](@ref), giving a constant path (one
    shared draw broadcast to length `n`); use [`IID`](@ref) for `n` independent
    draws, or [`Stratify`](@ref)/[`Replicate`](@ref) for a strata axis.
  - `initialisation`: prior for the unconstrained infections at ``t_0`` — a
    LEVEL, one value or one per stratum (a `Distribution` or prior model,
    sampled through [`as_turing_submodel`](@ref)). Wrap it in a
    [`SeedingPath`](@ref) to estimate the whole seeding window instead.
  - `mixing`: the coupling between strata, applied to the
    generation-interval convolutions before `R_t` (default `I`, uncoupled).
    A `strata × strata × lags` array replaces the generation interval in the
    convolution, which then only sets the seeding window.
  - `modifiers`: the [`AbstractRenewalModifier`](@ref)s, or
    ComposableRecurrences modifiers, applied to each step's new infections,
    in order.
  - `around_average`: whether a sampler moves the average log infections of the
    series in place of the seed, which can give more effective samples, as data
    on every day say more about it. The model, and the name and value of the
    seed in a chain, are the same either way. It has no effect with
    [`InfectionNoise`](@ref), a [`SusceptibleDepletion`](@ref) or other
    depletion, an `initialisation` that is not a single continuous
    distribution, such as a vector of priors or a [`SeedingPath`](@ref), a
    prior with a bound, or a `transformation` other than `exp`.

## Constructor

  - `Renewal(; generation_time, modifiers = (), rt, initialisation,
    transformation = exp, mixing = I, around_average = false,
    max_delay = nothing, cutoff = 1.0e-3, width = 1)` — one keyword
    constructor that dispatches on `generation_time`:

      + a discrete probability **vector** (non-negative, sums to 1) is used
        directly as the generation interval;
      + a **`Distribution`** gives the share of each lag of `width`. A
        continuous one is discretised via double-interval censoring
        (CensoredDistributions.jl), and one on whole days, such as a
        `Poisson`, gives its probabilities. It runs to
        `max_delay` when it is given, to its upper bound when it has one, and
        otherwise until at most `cutoff` is left out. The share of day 0 is
        kept and nothing is rescaled; and
      + a pmf-producing **prior model** (an [`AbstractPriorModel`](@ref) such as
        an [`UncertainDelay`](@ref)) is held as-is and sampled per draw, giving an
        **inferred** generation interval (an uncertain discretised distribution
        used as the generation interval). Its fixed `max_delay` keeps the interval
        length constant across draws. An `UncertainDelay` keeps its share of
        day 0 as a fixed distribution does, and a prior of your own draws a pmf
        that starts at day 1.

    `max_delay`, `cutoff` and `width` are not fields, so a `generation_time` set with
    `Accessors.@set` is discretised with their defaults. Set it to a pmf vector,
    or rebuild the model, to keep other values.

  - `Renewal(generation_time, modifiers...; rt, initialisation, ...)` — the same
    constructor with the generation time and the modifiers given positionally.

# Examples

A fixed generation interval:

```jldoctest Renewal; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk
renewal = Renewal(; generation_time = [0.2, 0.3, 0.5], rt = LatentSeries(RandomWalk()),
    initialisation = Normal())
rand(as_turing_model(renewal, 20))
nothing
# output
```

An inferred generation interval — an uncertain discretised distribution used as
the generation interval, whose `LogNormal` parameters carry priors:

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk
gen = UncertainDelay(
    LogNormal, [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)];
    max_delay = 40)
renewal = Renewal(; generation_time = gen, rt = LatentSeries(RandomWalk()),
    initialisation = Normal())
rand(as_turing_model(renewal, 20))

# With a fixed population and susceptible depletion.
depleting = Renewal([0.2, 0.3, 0.5], SusceptibleDepletion(1000.0);
    rt = LatentSeries(RandomWalk()), initialisation = Normal())
rand(as_turing_model(depleting, 20))
nothing
# output
```

A continuous generation time discretised by the constructor, carrying a
modifier:

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk
discretised = Renewal(Gamma(2, 1.5), SusceptibleDepletion(1000.0);
    max_delay = 15, rt = LatentSeries(RandomWalk()), initialisation = Normal(log(50), 0.2))
discretised.generation_time.same_day
nothing
# output
```

An estimated seeding window rather than a decaying one, through
[`SeedingPath`](@ref):

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk
seeded = Renewal(; generation_time = [0.2, 0.3, 0.5], rt = LatentSeries(RandomWalk()),
    initialisation = SeedingPath(LatentSeries(RandomWalk(); init = Normal(log(50), 0.5))))
as_turing_model(seeded, 20)().I_seed
nothing
# output
```

A stratified renewal: one recursion per stratum, sharing a random walk in
`R_t`-space with partially pooled per-stratum deviations, left uncoupled
(`mixing` defaults to `I`):

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal, Stratify, Hierarchy
using ComposableTimeSeries: RandomWalk
strat = Renewal(; generation_time = [0.2, 0.3, 0.5],
    rt = Stratify(LatentSeries(RandomWalk()), Hierarchy()), initialisation = Normal())
size(as_turing_model(strat, (3, 20))().I_t)
nothing
# output
```
"""
struct Renewal{
        G, F <: Function, L <: PriorLike, S <: PriorLike, K, M <: Tuple, Moves,
    } <: AbstractInfectionModel
    "Discrete generation interval, or a pmf prior model when inferred."
    generation_time::G
    "Transformation between unconstrained and constrained domains."
    transformation::F
    "Latent process model generating the (log) reproduction number."
    rt::L
    "Prior for the unconstrained infections at ``t_0``, or a `SeedingPath`."
    initialisation::S
    "The coupling between strata, applied before `R_t`."
    mixing::K
    "The renewal modifiers applied to each step's new infections."
    modifiers::M
    "Whether a sampler moves the average infections in place of the seed."
    around_average::Bool

    function Renewal(
            generation_time::GenerationTime, transformation::F, rt,
            initialisation::PriorLike, mixing::K, modifiers::M,
            around_average::Bool = false
        ) where {F <: Function, K, M <: Tuple}
        # `rt` is a length-`n` path slot, so a bare `Distribution` is wrapped in
        # an `Intercept` rather than left as a scalar.
        # This runs here rather than in the keyword constructor so the
        # positional form cannot bypass it. See `rewrap`'s docstring.
        path = path_prior(rt)
        _check_noise_order(modifiers)
        interval = _renewal_generation_time(generation_time)
        seed = _concrete_prior(initialisation)
        # Which prior the seed has is known from the type, so it stays inferred.
        moves = around_average &&
            _follows_seed(seed, transformation, modifiers)
        return new{
            typeof(interval), F, typeof(path), typeof(seed), K, M, moves,
        }(
            interval, transformation, path, seed, mixing, modifiers,
            around_average
        )
    end
end

function Renewal(;
        generation_time, modifiers = (), rt = LatentSeries(TS.RandomWalk()),
        initialisation = Normal(), transformation::Function = exp,
        mixing = I, around_average::Bool = false, max_delay = nothing,
        cutoff = 1.0e-3, width = 1
    )
    # The delay settings are not fields, so the discretisation they
    # govern happens here and the constructor above sees a pmf it leaves alone.
    interval = _renewal_generation_time(
        generation_time; max_delay, cutoff, width
    )
    return Renewal(
        interval, transformation, rt, initialisation,
        mixing, _modifier_tuple(modifiers), around_average
    )
end

# Positional modifier form, taking the generation time first and then the
# modifiers applied to each step.
# It delegates to the keyword form, so there is one construction path.
function Renewal(
        generation_time::GenerationTime, modifiers...;
        rt = LatentSeries(
            TS.RandomWalk()
        ), mixing = I, initialisation = Normal(),
        transformation::Function = exp, around_average::Bool = false,
        max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    return Renewal(;
        generation_time = generation_time, modifiers = modifiers, rt = rt,
        mixing = mixing, initialisation = initialisation,
        transformation = transformation, around_average = around_average,
        max_delay = max_delay, cutoff = cutoff, width = width
    )
end

# The modifier slot takes one modifier or a collection of them, and a tuple
# keeps the modifier types concrete.
# The keyword form has no signature to constrain it, so what it was given is
# checked here rather than failing as a `MethodError` from inside the seam.
function _modifier_tuple(mods)
    _is_renewal_modifier(mods) && return (mods,)
    tup = Tuple(mods)
    all(_is_renewal_modifier, tup) || throw(
        ArgumentError(
            "`modifiers` takes `AbstractRenewalModifier`s or " *
                "ComposableRecurrences modifiers, but was given " *
                "$(join(nameof.(typeof.(tup)), ", "))."
        )
    )
    return tup
end

# The stored generation interval, which discretising a pmf vector leaves alone
# and an inferred interval passes straight through, so it is idempotent.
# `generation_time` as a discrete PMF: use it directly (must be a valid pmf).
function _renewal_generation_time(interval::AbstractVector; kwargs...)
    all(interval .>= 0) || throw(
        ArgumentError("Generation interval must be non-negative")
    )
    sum(interval) ≈ 1 || throw(
        ArgumentError("Generation interval must sum to 1")
    )
    return collect(interval)
end

# The share of each day, from day 0. A continuous `generation_time` is
# discretised by double-interval censoring.
function _renewal_generation_time(
        gen_distribution::UnivariateDistribution; kwargs...
    )
    masses = _delay_operator(gen_distribution; kwargs...).kernel
    interval = _from_day_zero(masses)
    # A share of zero on day 0 would still cost the solve for the same day.
    return iszero(interval.same_day) ? (; interval.kernel, same_day = nothing) :
        interval
end

# A discretised generation time is already in the form it is stored in.
_renewal_generation_time(interval::_FromDayZero; kwargs...) = interval

# An inferred generation interval is the pmf-producing prior model itself.
_renewal_generation_time(interval::AbstractPriorModel; kwargs...) = interval

# The shape a `generation_time` prior slot is drawn at.
# A single series takes no shape argument and a stratified renewal takes
# `n_strata`, giving one pmf per stratum.
# Returned as a tuple so it splats straight into the `as_turing_submodel` call.
_generation_time_shape(n::Int) = ()
_generation_time_shape(n::Dims{2}) = (n[1],)

# The masses of a delay from day 0, one vector or one row per stratum, as the
# kernel of the days after and the share of the same day.
_from_day_zero(p::AbstractVector) = (; kernel = p[2:end], same_day = first(p))
function _from_day_zero(P::AbstractMatrix)
    return (; kernel = PerStratum(P[:, 2:end]), same_day = PerStratum(P[:, 1]))
end

# What a prior in the `generation_time` slot draws, which is a pmf from day 1.
_drawn_interval(::AbstractPriorModel, pmf) = _stack_pmfs(pmf)

# A vector of one pmf per stratum as a `strata × lags` matrix.
_stack_pmfs(p) = p
_stack_pmfs(ps::AbstractVector{<:AbstractVector}) =
    permutedims(reduce(hcat, ps))

# The number of lags a generation interval covers, whatever its shape.
_n_lags(g::AbstractVector) = length(g)
_n_lags(g::AbstractMatrix) = size(g, 2)
_n_lags(g::PerStratum) = _n_lags(g.x)
_n_lags(g::_FromDayZero) = _n_lags(g.kernel)

# ``\mathcal R_t`` at the first step: one value, or one per stratum.
_first_step(Rt::AbstractVector) = first(Rt)
_first_step(Rt::AbstractMatrix) = PerStratum(Rt[:, 1])

@model function as_turing_model(infection::Renewal, n::ModelShape)
    setup ~ to_submodel(_renewal_setup(infection, n), false)
    renewal = renewal_recurrence(
        setup.interval, setup.coupling, setup.modifiers
    )
    I_t = renewal(setup.Rt; history = setup.I_seed)
    return (; I_t, Rt = setup.Rt, Z_t = setup.Z_t, I_seed = setup.I_seed)
end

@model function with_expected_infections(infection::Renewal, n::ModelShape)
    setup ~ to_submodel(_renewal_setup(infection, n), false)
    renewal = renewal_recurrence(
        setup.interval, setup.coupling, setup.modifiers
    )
    idx = findfirst(is_noise, setup.modifiers)
    if idx === nothing
        I_t = renewal(setup.Rt; history = setup.I_seed)
        return (;
            I_t, Rt = setup.Rt, Z_t = setup.Z_t, I_seed = setup.I_seed,
            exp_I_t = I_t,
        )
    end
    trace_idx = count(m -> !CR.isstateless(m), setup.modifiers[1:idx])
    run = renewal(setup.Rt; history = setup.I_seed, record = CR.Trace())
    raw_exp = run.trace[trace_idx]
    exp_I_t = n isa Int ? vec(raw_exp) : raw_exp
    return (;
        I_t = run.y, Rt = setup.Rt, Z_t = setup.Z_t, I_seed = setup.I_seed,
        exp_I_t,
    )
end
