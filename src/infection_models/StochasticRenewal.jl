# A centred draw needs `I_t ~ dist(ι_t, …)` with `ι_t` known during the
# recursion, and a scan step is a deterministic function, so this is an
# infection model rather than a renewal modifier.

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
With a depletion the number drawn is sampled as `drawn_I_t`, and `I_t` is what the model returns.

The default `LogNormal` noise family keeps infections positive, which is where the centred draw's support constraint comes from.
A `Normal` family has no such bound.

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

Infections carry their own variable in the chain:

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

# Advance one step of the centred renewal loop with `CR.advance!`, then commit
# `drawn` into the history window while keeping each modifier's updated state.
function _commit_step(state, drawn, n_lags::Int)
    raw = vec(state)
    T = promote_type(eltype(raw), typeof(drawn))
    next = T[T(x) for x in raw]
    next[n_lags] = drawn
    return CR.State(state, next)
end

# Widen an expectation buffer on type mismatch so fixed initial steps do not
# fail when later steps promote to AD types; compiles away when `v isa T`.
function _set_expectation(xs::Vector{T}, i::Int, v) where {T}
    out = v isa T ? xs : promote_type(T, typeof(v)).(xs)
    out[i] = v
    return out
end

# The modifiers before the first pool, which the noise is drawn after, and the
# rest, which the number drawn goes through.
_split_at_pool(::Tuple{}) = (), ()
_split_at_pool(mods::Tuple{CR.Depletion, Vararg}) = (), mods
function _split_at_pool(mods::Tuple)
    before, after = _split_at_pool(Base.tail(mods))
    return (first(mods), before...), after
end

# The infections that a number `x` drawn on day `t` makes.
# A recurrence with a gain of zero passes what is added on to its modifiers,
# which keep their state between days.
_pool(::Tuple{}, seed) = nothing
function _pool(after::Tuple, seed)
    run = Recurrence(; modifiers = after)
    state = run(; history = [last(seed)], stop = 0, record = CR.Resume()).state
    return (; run, state)
end
function _through_pool(pool, x, t)
    out = CR.advance!(pool.run, pool.state, zero(x); add = x, stop = t)
    return only(out.y), (; pool.run, out.state)
end

# Shared recurrence loop parameterised on `Val{Record}` so unwrapped models
# compile out `exp_I_t` allocation while preserving identical varnames.
@model function _stochastic_renewal(
        infection::StochasticRenewal, n::Int, ::Val{Record}
    ) where {Record}
    setup ~ to_submodel(_renewal_setup(infection, n), false)
    ξ ~ to_submodel(_noise_overdispersion(infection.noise, n), false)

    before, after = _split_at_pool(setup.modifiers)
    renewal = renewal_recurrence(setup.interval, setup.coupling, before)
    state = renewal(;
        history = setup.I_seed, stop = 0, record = CR.Resume()
    ).state
    n_lags = _n_lags(setup.interval)
    step1 = CR.advance!(renewal, state, setup.Rt; stop = 1)
    ι1 = only(step1.y)
    if after === ()
        I_t = Vector{typeof(ι1)}(undef, n)
        I_t[1] ~ _noise_dist(infection.noise, ι1, at(ξ, 1))
    else
        # What is drawn is not the infections, so it has a name of its own.
        drawn_I_t = Vector{typeof(ι1)}(undef, n)
        drawn_I_t[1] ~ _noise_dist(infection.noise, ι1, at(ξ, 1))
        infected, pool = _through_pool(
            _pool(after, setup.I_seed), drawn_I_t[1], 1
        )
        I_t = Vector{typeof(infected)}(undef, n)
        I_t[1] = infected
    end
    if Record
        exp_I_t = Vector{promote_type(typeof(ι1), eltype(I_t))}(undef, n)
        exp_I_t[1] = ι1
    end
    if n > 1
        state = _commit_step(step1.state, I_t[1], n_lags)
    end
    for t in 2:n
        step_out = CR.advance!(renewal, state, setup.Rt; stop = t)
        ι = only(step_out.y)
        if Record
            exp_I_t = _set_expectation(exp_I_t, t, ι)
        end
        if after === ()
            I_t[t] ~ _noise_dist(infection.noise, ι, at(ξ, t))
        else
            drawn_I_t[t] ~ _noise_dist(infection.noise, ι, at(ξ, t))
            infected, pool = _through_pool(pool, drawn_I_t[t], t)
            I_t = _set_expectation(I_t, t, infected)
        end
        if t < n
            state = _commit_step(step_out.state, I_t[t], n_lags)
        end
    end
    if Record
        return (;
            I_t, Rt = setup.Rt, Z_t = setup.Z_t, I_seed = setup.I_seed, exp_I_t,
        )
    end
    return (; I_t, Rt = setup.Rt, Z_t = setup.Z_t, I_seed = setup.I_seed)
end

@model function as_turing_model(infection::StochasticRenewal, n::Int)
    return out ~ to_submodel(
        _stochastic_renewal(infection, n, Val(false)), false
    )
end

@model function with_expected_infections(infection::StochasticRenewal, n::Int)
    return out ~ to_submodel(
        _stochastic_renewal(infection, n, Val(true)), false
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
