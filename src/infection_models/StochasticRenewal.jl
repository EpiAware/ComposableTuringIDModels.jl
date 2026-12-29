# A centred draw is a variable of the model, which a renewal modifier cannot
# add, so this is an infection model.

@doc raw"""
A renewal process whose infections are drawn around the renewal expectation
rather than fixed at it, **centred**.

```math
Z_t \sim \text{latent}, \qquad
\mathcal R_t = g(Z_t), \qquad
\iota_t = \mathcal R_t \sum_{i=1}^{n-1} I_{t-i} g_i, \qquad
I_t \sim F(\iota_t, c_t \iota_t)
```

``F`` and the coefficient of variation ``c_t`` come from the `noise` specification ([`InfectionNoise`](@ref)), matching a negative binomial's first two moments.
Everything else is [`Renewal`](@ref)'s, and the two take the same arguments.

Infections are the sampled parameter, so the likelihood informs them directly.
The same noise applied through the renewal modifier seam can only be non-centred, which is the worse parameterisation when the data are informative about the latent path.
Reach for this first, and for the modifier only when a non-centred draw is wanted or when the renewal is stratified.

The noise is drawn after the modifiers up to the first depletion, and the number drawn then goes through that and the rest.
`StochasticRenewal(g, SusceptibleDepletion(N))` is so the same model as `Renewal(g, InfectionNoise(), SusceptibleDepletion(N))`.
The numbers drawn are one variable for the whole series, `drawn_I_t`, and the infections are the `I_t` that the model returns.
The two are the same without a depletion.

The default `LogNormal` noise family keeps infections positive, which is where the centred draw's support constraint comes from.
A `Normal` family has no such bound.

The noise family has to be continuous.

Single-series only.
A stratified renewal needs one draw per stratum per step, which this does not provide.

## Fields

  - `generation_time`: the discrete generation interval, or the pmf-producing prior
    model when it is inferred.
  - `transformation`: the transformation between the unconstrained and
    constrained domains (default `exp`).
  - `rt`: the latent process model generating the (log) reproduction number.
  - `initialisation`: prior for the unconstrained infections at ``t_0``, or a
    [`SeedingPath`](@ref).
  - `mixing`: the coupling operator, which is `I` because this is single-series.
  - `modifiers`: the renewal modifiers applied to each step's new infections.
  - `noise`: the [`InfectionNoise`](@ref) specification.

## Constructors

Both mirror [`Renewal`](@ref)'s, with a `noise` keyword added:

  - `StochasticRenewal(; generation_time, rt, initialisation, noise, …)`
  - `StochasticRenewal(generation_time, modifiers...; noise, …)`

# Examples

Infections are stochastic, so two draws differ even with ``R_t`` and the
seeding held fixed:

```jldoctest StochasticRenewal; output = false
using ComposableTuringIDModels, Distributions, Random
sr = StochasticRenewal(
    [0.2, 0.3, 0.5]; rt = FixedIntercept(0.0),
    initialisation = Normal(log(500.0), 0.0)
)
a = as_turing_model(sr, 12)(Xoshiro(1)).I_t
b = as_turing_model(sr, 12)(Xoshiro(2)).I_t
all(>(0), a), isapprox(a, b)
nothing
# output
```

The infections drawn are a variable in the chain:

```jldoctest StochasticRenewal; output = false
keys(rand(Xoshiro(1), as_turing_model(sr, 12)))
nothing
# output
```
"""
struct StochasticRenewal{
        G, F <: Function, L <: PriorLike, S <: PriorLike, K, M <: Tuple, N,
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
    "The infection-noise specification."
    noise::N

    # The derived fields are settled here, as `Renewal` settles its own, so no
    # construction path can bypass them. See `rewrap`'s docstring.
    function StochasticRenewal(
            generation_time::GenerationTime, transformation::F, rt,
            initialisation::S,
            mixing::K, modifiers::M, noise::N
        ) where {F <: Function, S <: PriorLike, K, M <: Tuple, N}
        _check_noise_order(modifiers)
        _check_noisy_pools(noise, modifiers)
        path = path_prior(rt)
        interval = _renewal_generation_time(generation_time)
        return new{typeof(interval), F, typeof(path), S, K, M, N}(
            interval, transformation, path, initialisation, mixing,
            modifiers, noise
        )
    end
end

function StochasticRenewal(;
        generation_time, modifiers = (), rt = LatentSeries(TS.RandomWalk()),
        initialisation = Normal(), transformation::Function = exp,
        mixing = I, max_delay = nothing,
        cutoff = 1.0e-3, width = 1, noise = InfectionNoise()
    )
    interval = _renewal_generation_time(
        generation_time; max_delay, cutoff, width
    )
    return StochasticRenewal(
        interval, transformation, rt, initialisation,
        mixing, _modifier_tuple(modifiers), noise
    )
end

# Positional modifier form, delegating to the keyword one exactly as
# `Renewal`'s does, so there is one construction path.
function StochasticRenewal(
        generation_time::GenerationTime, modifiers...;
        rt = LatentSeries(
            TS.RandomWalk()
        ), mixing = I, initialisation = Normal(),
        transformation::Function = exp, max_delay = nothing,
        cutoff = 1.0e-3, width = 1, noise = InfectionNoise()
    )
    return StochasticRenewal(;
        generation_time = generation_time, modifiers = modifiers, rt = rt,
        mixing = mixing, initialisation = initialisation,
        transformation = transformation, max_delay = max_delay,
        cutoff = cutoff, width = width, noise = noise
    )
end

# The modifiers before the first pool, which the noise is drawn after, and the
# rest, which the number drawn goes through.
_split_at_pool(::Tuple{}) = (), ()
_split_at_pool(mods::Tuple{CR.Depletion, Vararg}) = (), mods
function _split_at_pool(mods::Tuple)
    before, after = _split_at_pool(Base.tail(mods))
    return (first(mods), before...), after
end

# The infections drawn with noise over a whole series, as one distribution.
# Each day's expectation depends on the draws before it, so drawing goes day by
# day, but once the draws are known every expectation is known too.
# The days of `past` are known, and the distribution is of those after them.
struct _DrawnInfections{G, K, R, S, B <: Tuple, A <: Tuple, N, X, P} <:
    ContinuousMultivariateDistribution
    interval::G
    coupling::K
    Rt::R
    seed::S
    before::B
    after::A
    noise::N
    ξ::X
    past::P
end

function _DrawnInfections(setup, noise, ξ)
    before, after = _split_at_pool(setup.modifiers)
    return _DrawnInfections(
        setup.interval, setup.coupling, setup.Rt, setup.I_seed, before, after,
        noise, ξ, ()
    )
end
# The same distribution over the first `days`, and over the days after `past`.
# Together they are the distribution of the whole series.
function _first_days(d::_DrawnInfections, days)
    return _DrawnInfections(
        d.interval, d.coupling, d.Rt[1:days], d.seed, d.before, d.after,
        d.noise, d.ξ, ()
    )
end
function _days_after(d::_DrawnInfections, past)
    return _DrawnInfections(
        d.interval, d.coupling, d.Rt, d.seed, d.before, d.after, d.noise, d.ξ,
        past
    )
end

Base.length(d::_DrawnInfections) = length(d.Rt) - length(d.past)
Base.eltype(::Type{<:_DrawnInfections{G, K, R}}) where {G, K, R} =
    float(eltype(R))

# The support of a day's draw is the same at any expectation, so a sampler
# transforms the draws as it does independent ones.
# `_noise_dist` checks its moments and may return a `_NoDraw`, a `Union` that
# Enzyme rejects, and these moments are always valid.
function _same_support(d::_DrawnInfections)
    day = _native_dist(d.noise.dist, 1.0, _noise_sd(d.noise, 1.0, 0.1))
    return filldist(day, length(d))
end
for f in (
        :to_vec, :from_vec, :to_linked_vec, :from_linked_vec, :vec_length,
        :linked_vec_length, :optic_vec, :linked_optic_vec,
    )
    @eval Bijectors.VectorBijectors.$f(d::_DrawnInfections) =
        Bijectors.VectorBijectors.$f(_same_support(d))
end

function Base.rand(rng::AbstractRNG, d::_DrawnInfections)
    renewal = renewal_recurrence(d.interval, d.coupling, d.before)
    state = renewal(; history = d.seed, stop = 0, record = CR.Resume()).state
    pool = _pool(d.after, d.seed)
    known = length(d.past)
    drawn = zeros(eltype(d), length(d.Rt))
    copyto!(drawn, d.past)
    for t in eachindex(drawn)
        step = CR.advance!(renewal, state, d.Rt; stop = t)
        if t > known
            day = _noise_dist(d.noise, only(step.y), at(d.ξ, t))
            drawn[t] = rand(rng, day)
        end
        infected, pool = _through_pool(pool, drawn[t], t)
        state = _commit_step(step.state, infected, _n_lags(d.interval))
    end
    return drawn[(known + 1):end]
end

function Distributions._logpdf(d::_DrawnInfections, x::AbstractVector{<:Real})
    known = length(d.past)
    ι = _expected_draws(d, known == 0 ? x : vcat(d.past, x))
    days = (known + 1):length(d.Rt)
    ξ = d.ξ isa AbstractVector ? d.ξ[days] : d.ξ
    return sum(_day_scores(d.noise, ι[days], ξ, x))
end

# The log density of each day's draw.
# ReverseDiff records a broadcast as one step of its tape, and not one or more
# for each number, when the function holds no data and is given only numbers.
struct _DayScore{D} <: Function end
function (::_DayScore{D})(ι, ξ, x, cv_cap, cv_sharpness) where {D}
    sd = _noise_sd(ι, ξ, cv_cap, cv_sharpness)
    lp = logpdf(_moment_dist(D, ι, sd), x)
    return convert(float(promote_type(typeof(ι), typeof(ξ), typeof(x))), lp)
end
_day_scores(noise::InfectionNoise{Type{D}}, ι, ξ, x) where {D} =
    _DayScore{D}().(ι, ξ, x, noise.cv_cap, noise.cv_sharpness)

# What each day's draw is expected to be, given the draws of every day.
# The draws make the infections, those lead to the next ones, and what they lead
# to goes through the modifiers before the noise.
function _expected_draws(d::_DrawnInfections, drawn)
    (; kernel, same_day) = _interval_parts(d.interval)
    earlier = Recurrence(kernel; coupling = d.coupling)
    I_t = _through_modifiers(d.after, d.seed, drawn)
    led_to = d.Rt .* CR.pressure(earlier, I_t; history = d.seed)
    same_day === nothing &&
        return _through_modifiers(d.before, d.seed, led_to)
    # What a day is expected to be leads to more on the same day, and the
    # infections of earlier days are in `led_to`.
    day = Recurrence(
        [0.0]; same_day, coupling = d.coupling, modifiers = d.before
    )
    return day(d.Rt; history = [last(d.seed)], add = led_to)
end

# A series of new infections after modifiers, which keep their state between
# days.
# A recurrence with a gain of zero passes what is added on to its modifiers.
_through_modifiers(::Tuple{}, seed, x) = x
function _through_modifiers(modifiers::Tuple, seed, x)
    run = Recurrence(; modifiers)
    return run(zeros(length(x)); history = [last(seed)], add = x)
end

# The same for one day at a time.
_pool(::Tuple{}, seed) = nothing
function _pool(after::Tuple, seed)
    run = Recurrence(; modifiers = after)
    state = run(; history = [last(seed)], stop = 0, record = CR.Resume()).state
    return (; run, state)
end
_through_pool(::Nothing, x, t) = x, nothing
function _through_pool(pool, x, t)
    out = CR.advance!(pool.run, pool.state, zero(x); add = x, stop = t)
    return only(out.y), (; pool.run, out.state)
end

# Commit `infected` as the newest day of the history window, keeping each
# modifier's updated state.
function _commit_step(state, infected, n_lags::Int)
    raw = vec(state)
    next = convert(Vector{promote_type(eltype(raw), typeof(infected))}, raw)
    next[n_lags] = infected
    return CR.State(state, next)
end

@model function _stochastic_renewal(
        infection, n::Int, draws, ::Val{Record}
    ) where {Record}
    setup ~ to_submodel(_renewal_setup(infection, n), false)
    ξ ~ to_submodel(_noise_overdispersion(infection.noise, n), false)
    d = _DrawnInfections(setup, infection.noise, ξ)
    drawn ~ to_submodel(draws(d), false)
    I_t = _through_modifiers(d.after, setup.I_seed, drawn)
    out = (; I_t, Rt = setup.Rt, Z_t = setup.Z_t, I_seed = setup.I_seed)
    Record || return out
    return (; out..., exp_I_t = _expected_draws(d, drawn))
end

@model function _draw_all(d)
    drawn_I_t ~ d
    return drawn_I_t
end

@model function as_turing_model(infection::StochasticRenewal, n::Int)
    return out ~ to_submodel(
        _stochastic_renewal(infection, n, _draw_all, Val(false)), false
    )
end

@model function with_expected_infections(infection::StochasticRenewal, n::Int)
    return out ~ to_submodel(
        _stochastic_renewal(infection, n, _draw_all, Val(true)), false
    )
end

# The loop draws once per step, so a strata axis it cannot fill is refused
# rather than seeded.
function as_turing_model(infection::StochasticRenewal, n::Dims{2})
    return error(
        "`StochasticRenewal` runs one series. A stratified renewal " *
            "needs one draw per stratum at every step, and what that " *
            "draw should be is an open question: " *
            "https://github.com/EpiAware/ComposableTuringIDModels.jl" *
            "/issues/355. " *
            "Use `Renewal` with an `InfectionNoise` modifier for a " *
            "stratified stochastic renewal, at the cost of a non-centred " *
            "parameterisation."
    )
end

# A `StochasticRenewal` whose first `fitted` days are in a chain, for
# `forecast`.
# The days after them are drawn from what the fitted days make likely.
struct _ContinuedRenewal{M <: StochasticRenewal} <: AbstractInfectionModel
    model::M
    fitted::Int
end

@model function _draw_continued(d, fitted)
    drawn_I_t = Vector{eltype(d)}(undef, length(d))
    known, later = 1:fitted, (fitted + 1):length(d)
    drawn_I_t[known] ~ _first_days(d, fitted)
    drawn_I_t[later] ~ _days_after(d, drawn_I_t[known])
    return drawn_I_t
end

@model function as_turing_model(infection::_ContinuedRenewal, n::Int)
    draws = d -> _draw_continued(d, infection.fitted)
    return out ~ to_submodel(
        _stochastic_renewal(infection.model, n, draws, Val(false)), false
    )
end

@model function with_expected_infections(infection::_ContinuedRenewal, n::Int)
    draws = d -> _draw_continued(d, infection.fitted)
    return out ~ to_submodel(
        _stochastic_renewal(infection.model, n, draws, Val(true)), false
    )
end

_continue_draws(model, fitted) = model
_continue_draws(model::StochasticRenewal, fitted) =
    _ContinuedRenewal(model, fitted)
