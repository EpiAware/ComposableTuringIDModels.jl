# Renewal modifiers: the model-level description of what a renewal does to
# each step's new infections, resolved before the scan into the
# ComposableRecurrences modifiers the recurrence runs.

@doc raw"""
Abstract supertype for renewal modifiers composed onto a [`Renewal`](@ref).

A renewal modifier transforms each step's new infections after the
generation-interval convolution and ``R_t``, and may carry state of its own
(a susceptible pool, say).
The recursion itself is run by ComposableRecurrences.jl, so a modifier is
described here and **resolved** before the scan into a ComposableRecurrences
modifier, which is what the recurrence applies at each step.

A modifier implements one method,

```julia
as_turing_model(mod::MyModifier, n)  # ⇒ a DynamicPPL.Model returning the
                                     #   ComposableRecurrences modifier
```

where `n` is the renewal's [`ModelShape`](@ref).
A deterministic modifier samples nothing and returns its ComposableRecurrences
form, as [`SusceptibleDepletion`](@ref) returns a `Depletion`.
A modifier carrying priors draws them here, through
[`as_turing_submodel`](@ref), and returns a modifier holding the drawn values,
as [`ImportedCases`](@ref) returns a `Transform(+, ι)` of the drawn
importation rate.
A ComposableRecurrences modifier with fixed values is passed to
[`Renewal`](@ref) as it is, with no wrapper.
That is any object `ComposableRecurrences.ismodifier` accepts: a `Depletion`,
flows included, a `Redistribute`, an `Allocate`, a `Transform`, or a type of
your own with a pure step.
A pure step is a method `ComposableRecurrences.step(m, θ, v, s)`, which takes
the parameters `θ`, one stratum's value `v` and its state `s`, and returns the
new value and state.
A step that keeps state also defines `ComposableRecurrences.init`, which gives
the starting state.
ComposableRecurrences differentiates the step itself, so a modifier needs no
pullback of its own.
To check a type of your own, test it against
`ComposableRecurrences.PieceInterface`.
A new kind of step-level behaviour that draws its parameters is such a type
returned by a renewal modifier.

Modifiers apply in the order given.
Each modifier's sampled variables are prefixed by its **position** in the
modifier tuple, `modifier_<i>`, so two modifiers of the same kind cannot
collide on a variable name — in
`Renewal(generation_time, SusceptibleDepletion(N), ImportedCases(Normal()))` the
importation rate is `modifier_2.import_rates`. Inserting or reordering a
modifier therefore renames the variables of every modifier after it.
"""
abstract type AbstractRenewalModifier end

@doc raw"""
Whether a modifier is the one that gives infections their noise.

A trait, `false` for every modifier by default.
A stochastic-infection modifier sets it `true`, marking the point in the
modifier tuple where the renewal expectation stops being an expectation.
The incidence entering the first such modifier is the last value that still is
one, and the incidence after it is a draw.

# Arguments

  - `mod`: the modifier.

# Examples
```jldoctest is_noise; output = false
using ComposableTuringIDModels, Distributions
import ComposableTuringIDModels: is_noise
is_noise(SusceptibleDepletion(1000.0)), is_noise(InfectionNoise())
nothing
# output
```
"""
is_noise(::Any) = false

@doc raw"""
Susceptible-depletion modifier for a [`Renewal`](@ref).

The infections of a day are drawn from a pool of susceptibles, which they then
leave,

```math
I_t = S_{t-1} \left(1 - e^{-x_t / N}\right), \qquad
x_t = R_t \sum_{i=1}^{n-1} I_{t-i} g_i, \qquad S_t = S_{t-1} - I_t,
```

with population size ``N`` = `pop_size` and ``S_0 = N``.
``x_t`` is the number there would be if everyone were susceptible.
The infections are never more than the susceptibles left.
Adding it to a renewal gives a renewal process with a fixed population and
susceptible depletion, e.g. `Renewal(generation_time, SusceptibleDepletion(N))`.

`pop_size` is a scalar for one series, and a per-stratum vector for a
stratified renewal.
Each stratum then depletes its own pool.
A scalar given to a stratified renewal is shared by every stratum, so each
depletes a separate pool of the same size.

`depletion` is another form of the draw from the pool, as in ReproductionNumber.
`ComposableRecurrences.Floor()` scales by the share left,
``I_t = \max(S_{t-1} / N, 10^{-6})\, x_t``, and can take more than the pool holds.

With [`InfectionNoise`](@ref) the noise comes first: ``x_t`` is drawn, and the
drawn number then goes through the pool, as in the R package
[epidemia](https://arxiv.org/abs/2110.12461).
Write `Renewal(generation_time, InfectionNoise(), SusceptibleDepletion(N))`.
The pool loses the infections that happened, so infections and susceptibles add
up to the population.
Noise given after the depletion is an error, and so is `Floor()` or a family that
can be negative with noise.
Infections then vary a little less than if they were drawn around their number
after the pool.
With the default noise, the spread of the share infected is about 14% smaller in
a population of 2,000 when half are infected, 3% smaller in one of 100,000, and
about 40% smaller when nearly all of the 2,000 are.

It samples nothing, and resolves to ComposableRecurrences'
`Depletion(N, depletion)`.

# Arguments

  - `pop_size`: the population size, one value or one per stratum.

# Keyword Arguments

  - `depletion`: the form of the draw from the pool,
    `ComposableRecurrences.Hazard()` by default.

## Fields

  - `pop_size`: the population size, one value or one per stratum.
  - `depletion`: the form of the draw from the pool.
"""
struct SusceptibleDepletion{T, F} <: AbstractRenewalModifier
    "The population size, one value or one per stratum."
    pop_size::T
    "The form of the draw from the pool."
    depletion::F
end

SusceptibleDepletion(pop_size; depletion = CR.Hazard()) =
    SusceptibleDepletion(pop_size, depletion)

# Whether a modifier draws from a pool, and whether it can take more than is
# there.
_is_pool(::Any) = false
_is_pool(::Union{SusceptibleDepletion, CR.Depletion}) = true
_overdraws(m::SusceptibleDepletion) = m.depletion isa CR.Floor
_overdraws(m::CR.Depletion) =
    any(p -> hasproperty(p, :form) && p.form isa CR.Floor, m.pieces)

# A pool loses the infections that happened only if they are drawn before it.
function _check_noise_order(mods::Tuple)
    pool = findfirst(_is_pool, mods)
    pool === nothing && return nothing
    any(is_noise, mods[pool:end]) && throw(
        ArgumentError(
            "infection noise after a depletion would leave the susceptibles " *
                "and the infections not adding up. Give the noise first, as " *
                "in `Renewal(generation_time, InfectionNoise(), " *
                "SusceptibleDepletion(N))`."
        )
    )
    foreach(noise -> _check_noisy_pools(noise, mods), filter(is_noise, mods))
    return nothing
end

# What noise asks of the pools that its draws go through.
function _check_noisy_pools(noise, mods::Tuple)
    any(_is_pool, mods) || return nothing
    any(m -> _is_pool(m) && _overdraws(m), mods) && throw(
        ArgumentError(
            "`Floor()` can take more than the susceptibles left when the " *
                "infections are drawn with noise. Use `Hazard()`, the default."
        )
    )
    _can_be_negative(noise) && throw(
        ArgumentError(
            "this infection noise can draw a negative number, which would " *
                "add to the susceptibles. Use `InfectionNoise(; dist = " *
                "LogNormal)` with a depletion."
        )
    )
    return nothing
end

# A renewal takes its own modifiers and anything ComposableRecurrences runs
# as a modifier, which holds no priors and is used as it is.
function _is_renewal_modifier(mod)
    return mod isa AbstractRenewalModifier || CR.ismodifier(mod)
end

# A modifier with no resolution would otherwise fail with a bare `MethodError`
# inside the pre-scan seam.
function as_turing_model(mod::AbstractRenewalModifier, n)
    throw(
        ArgumentError(
            "$(typeof(mod)) must implement `as_turing_model(mod, n)` " *
                "returning a ComposableRecurrences modifier"
        )
    )
end

@doc raw"""
Resolve a [`SusceptibleDepletion`](@ref) into the ComposableRecurrences
`Depletion` the recurrence applies.

# Arguments

  - `mod`: the [`SusceptibleDepletion`](@ref) modifier.
  - `n`: the renewal's [`ModelShape`](@ref).
"""
@model function as_turing_model(mod::SusceptibleDepletion, n)
    return CR.Depletion(_strata_param(mod.pop_size, n), mod.depletion)
end

# A population is one value shared by every stratum or one value per stratum.
_strata_param(x::Real, n) = x
function _strata_param(x::AbstractVector, n)
    _check_strata(x, n)
    return PerStratum(x)
end

_check_strata(x, ::Int) = throw(
    ArgumentError(
        "a per-stratum `pop_size` needs a stratified renewal, but the " *
            "renewal has one series"
    )
)
function _check_strata(x, n::Dims{2})
    length(x) == n[1] || throw(
        DimensionMismatch(
            "`pop_size` has $(length(x)) entries but the renewal has " *
                "$(n[1]) strata"
        )
    )
    return nothing
end

# --- the pre-scan seam ------------------------------------------------------
#
# A scan is a deterministic function, so a modifier that needs sampled
# parameters cannot draw them inside it.
# The modifiers are resolved once beforehand, in order.

_define_draws(:_draw_modifiers)

@doc raw"""
Resolve a tuple of renewal modifiers into a tuple of ComposableRecurrences
modifiers before the scan.

Each modifier is resolved in order as a submodel prefixed by its position
(`modifier_1`, `modifier_2`, ...).
A ComposableRecurrences modifier holds no priors and is returned as it is.

# Arguments

  - `mods`: tuple of [`AbstractRenewalModifier`](@ref)s or ComposableRecurrences
    modifiers.
  - `n`: the renewal's [`ModelShape`](@ref).

# Examples
```jldoctest resolve_modifiers; output = false
using ComposableTuringIDModels
ComposableTuringIDModels.resolve_modifiers((SusceptibleDepletion(1_000.0),), 10)()
nothing
# output
```
"""
function resolve_modifiers(mods::Tuple, n)
    models = map(mod -> _modifier_model(mod, n), mods)
    return _draw_modifiers(_prefix_by_position(models, Val(:modifier_)))
end

_modifier_model(mod::AbstractRenewalModifier, n) = as_turing_model(mod, n)
@model _modifier_model(mod, n) = mod
