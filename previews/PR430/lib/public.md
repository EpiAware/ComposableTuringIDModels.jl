# Public API — ComposableTuringIDModels.jl

Composable probabilistic infectious disease modelling in Julia.

`ComposableTuringIDModels` builds epidemiological models from small, reusable
components — infection processes (each owning its own latent parameter process)
and observation models — each turned into a `Turing`/`DynamicPPL` model by the
single generic constructor [`as_turing_model`](@ref). Components compose by
sampling one another as submodels, so a full model is assembled rather than
hand-written.

This package is **ported and adapted** from the open-source, Apache-2.0 licensed
`EpiAware` package; see the `NOTICE` file for attribution.

# Examples
```jldoctest; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
model = IDModel(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal()),
    PoissonError())
rand(as_turing_model(model, missing, 20))
nothing
# output
```

## `AR`

An autoregressive AR(`p`) latent process.

```math
Z_t = \sum_{i=1}^{p} \rho_i Z_{t-i} + \epsilon_t
```

with damping coefficients ``\rho`` from the prior in `damp`, initial conditions
from the prior in `init`, and innovations from the error model `ϵ_t`. The order
`p` is fixed by the `damp` prior (a length-`k` vector ⇒ order `k`, a single
distribution or a process ⇒ order 1); the `init` prior is sized to match.

Each prior slot takes a raw prior: pass a bare `Distribution` (order 1), a vector
of them (order = its length), or a process (a latent model). The `ϵ_t`
innovations are a length-`n` PATH slot, so a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref) — a **constant** innovation path (one
shared draw broadcast to every step); use [`IID`](@ref) for `n` independent
innovations. At order 1 the `damp` slot decides whether the coefficient is
**constant or time-varying**, through the same
[time-varying-parameter mechanism](@ref as_turing_submodel) any component can
use:

  - `AR(damp = Normal(...))` — a `Distribution` gives a **constant** coefficient,
    drawn as a single scalar RV (efficient, no length-`n` allocation);
  - `AR(damp = RandomWalk())` — a process gives a **time-varying** coefficient
    *path* ``\rho_t``, drawn at length `n-1` and threaded per step.

The coefficient is mapped through `transform` (default `tanh` for a process, so an
unbounded path stays in the stationary band; `identity` for a bounded
`Distribution`) and tracked as the generated quantity `ρ`, recoverable from the
chain (`group(chain, :ρ)`). Higher-order (`p > 1`) coefficients are constant;
time-varying higher-order AR is not yet supported.

# Examples
```jldoctest AR; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: AR
ar = AR()
mdl = as_turing_model(ar, 10)
rand(mdl)
nothing
# output
```

## `AbstractBroadcastRule`

Abstract supertype for broadcast rules used by [`BroadcastLatentModel`](@ref).
A rule defines [`broadcast_n`](@ref) (how long an inner series to generate) and
[`broadcast_rule`](@ref) (how to expand it to length `n`).

## `AbstractComposableModel`

The single light supertype for every model component in `ComposableTuringIDModels`.

Unlike the deep abstract hierarchy used by the original `EpiAware` package, this
package keeps a **shallow** tree: one root supertype, and directly beneath it a
small set of *role* supertypes — [`AbstractPriorModel`](@ref),
[`AbstractInfectionModel`](@ref), [`AbstractObservationModel`](@ref) (and
[`AbstractObservationErrorModel`](@ref) under the last) — that encode the role a
component plays. There is no deeper `AbstractTuring*` tree and there are no
per-concept `generate_*` functions; dispatch happens on the concrete struct
inside the single generic [`as_turing_model`](@ref).

Encoding the role in the type lets the composer and manipulators constrain their
component slots, so passing a wrong-role component (e.g. an observation model
where a latent model is expected) fails at **construction** rather than at
sampling. See [`AbstractPriorModel`](@ref) and its siblings for the interface
each role's `as_turing_model` must satisfy.

## `AbstractInfectionModel`

Supertype for **infection process** models.

An infection model maps a series length `n` to a path of unobserved infections
`I_t`. It owns its own latent (parameter) process internally — generating, e.g.,
a (log) reproduction number or growth-rate path — and maps that to infections, so
no external latent path is threaded in. Its role interface is

```julia
as_turing_model(model::AbstractInfectionModel, n)  # ⇒ at least (; I_t, Z_t)
```

where the returned named tuple carries **at least** the infection path `I_t` and
the model's internal latent draw `Z_t` (the (log) ``R_t`` / growth-rate path, or
`nothing` for models with no exposable latent such as [`ODEProcess`](@ref)).
Exposing `Z_t` keeps the latent recoverable as a generated quantity downstream.
A model may return further quantities of its own alongside those two — a
[`Renewal`](@ref) returns the seeding window it started from as `I_seed` — and a
consumer reads the fields it needs by name rather than the whole tuple.

Members include [`DirectInfections`](@ref), [`ExpGrowthRate`](@ref),
[`Renewal`](@ref) and [`ODEProcess`](@ref). Only [`Renewal`](@ref) carries a
generation interval; the others take a `transformation` directly.

`n` is the size of the value the model returns: a [`ModelShape`](@ref). A bare
`n::Int` is a length-`n` path, giving a plain vector `I_t`. An `n::Dims{2}` is
`(n_strata, n_time)`, which is `size(I_t)` — one renewal recursion per stratum,
each with its own seed. [`CombineInfections`](@ref) keeps the plain `Int` (its
stratum count is fixed by how many models it holds) and returns an
`n_strata x n_time` matrix. Any of these compose with [`SplitObservations`](@ref) /
[`StrataMap`](@ref) on the observation side for the full range of
infection↔observation mapping cardinalities.

## `AbstractMixingModel`

Abstract supertype for **drawn** coupling operators.

A fixed coupling operator is a plain matrix and needs no type. A mixing model is
for the case where the operator is *inferred*, so it has to be rebuilt from
sampled parameters on every draw. Its interface is one method,

```julia
as_turing_model(m::MyMixing, n)  # ⇒ a DynamicPPL.Model returning the operator
```

returning a coupling a [`Renewal`](@ref)'s `mixing` keyword accepts, which is
usually a `strata × strata` matrix. [`Gravity`](@ref) is the worked example.

The renewal draws it before the scan, through the same seam that resolves a
prior-carrying [`AbstractRenewalModifier`](@ref).
Its variables are namespaced under `mixing`, so a fixed and an inferred
coupling differ in the chain and nowhere else.

## `AbstractObservationErrorModel`

Internal supertype shared by simple observation-error models (Poisson, negative
binomial).

It exists only so that the generic observation-error `as_turing_model` loop —
which is identical across error families — can be written once and dispatch the
family-specific pieces ([`observation_error`](@ref) and
[`generate_observation_error_priors`](@ref)) on the concrete type. It is the
error sub-role of [`AbstractObservationModel`](@ref); the package keeps no
deeper hierarchy than this.

## `AbstractObservationModel`

Supertype for **observation** models.

An observation model maps a path of expected observations `Y_t` to observed
counts `y_t`. Its role interface is

```julia
as_turing_model(model::AbstractObservationModel, y_t, Y_t)  # ⇒ observed counts y_t
```

`y_t === missing` triggers prior/predictive simulation; a concrete `y_t`
conditions the model on data. Observation *modifiers* (e.g. [`LatentDelay`](@ref),
[`Ascertainment`](@ref), [`Aggregate`](@ref)) are themselves
`AbstractObservationModel`s: wrapping an observation model yields another
observation model. Their inner-model slots are typed `AbstractObservationModel`,
so only observation components can be wrapped.

[`AbstractObservationErrorModel`](@ref) is the sub-role for the simple
error families (Poisson, negative binomial).

## `AbstractPriorModel`

Supertype for **prior** models — a parameter prior expressed as a length-`n`
submodel rather than a bare `Distribution`.

A prior model maps a length `n` to a length-`n` vector of parameter values via the
same `as_turing_model` protocol every other component speaks:

```julia
as_turing_model(prior::AbstractPriorModel, n)  # ⇒ a length-`n` vector
```

A raw `Distribution` (or vector of them) is *not* a prior model but flows through
the same [`as_turing_submodel`](@ref) seam: `as_turing_model` has `Distribution`
and `Vector{<:Distribution}` methods, so a bare distribution composes as a
length-`n` prior submodel exactly like a model does. This is the single role for
every parameter *process*: a latent process (a `RandomWalk` for a time-varying
parameter, an [`AR`](@ref) process, …) satisfies the same
`as_turing_model(m, n) ⇒ length-n` contract, so it drops into any prior slot
directly. A genuinely scalar parameter is drawn with a native tilde
(`σ ~ model.std`), keeping the chain as small as a bare `~ dist`.

## `AbstractRenewalModifier`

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
form, as [`SusceptibleDepletion`](@ref) returns a floored `Depletion`.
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
A new kind of step-level behaviour that draws its parameters is such a type
returned by a renewal modifier.

Modifiers apply in the order given.
Each modifier's sampled variables are prefixed by its **position** in the
modifier tuple, `modifier_<i>`, so two modifiers of the same kind cannot
collide on a variable name — in
`Renewal(gen_int, SusceptibleDepletion(N), ImportedCases(Normal()))` the
importation rate is `modifier_2.import_rates`. Inserting or reordering a
modifier therefore renames the variables of every modifier after it.

## `Aggregate`

Aggregate the expected observations of an underlying model over reporting windows.

Each entry of `aggregation` gives the window length to sum over at the
corresponding (broadcast) time point, and `present` (derived as
`aggregation .!= 0`) marks the time points that are reported. The aggregation and
presence vectors are broadcast to the observation length with
[`RepeatEach`](@ref), the expected observations are summed over each window, the
inner `model` is applied to the present windows, and the predictions are scattered
back into a full-length vector (zeros elsewhere).

Because the outermost modifier is applied first, the nesting of a
[`LatentDelay`](@ref) decides the units the delay is measured in.
`Aggregate(LatentDelay(model, pmf), aggregation)` sums into windows and then
convolves, so the delay is in *windows* and the leading windows it consumes go
unpredicted, while `LatentDelay(Aggregate(model, aggregation), pmf)` delays the
daily series before summing, so the delay is in *time points*.

Either way the delay leaves the head of the series uncovered. A window with no
expected values left to sum is dropped rather than scored against a zero it
never measured, so the counts reported for it stay out of the likelihood. A
window the delay only partially uncovers still has values to sum and is kept.

# Arguments

  - `ag`: the [`Aggregate`](@ref) model.
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest Aggregate; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: Aggregate
obs = Aggregate(PoissonError(), [0, 0, 0, 0, 0, 0, 7])
mdl = as_turing_model(obs, missing, fill(10.0, 14))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the underlying observation model applied to the aggregated windows.
  - `aggregation`: the per-period window lengths (`0` marks an unreported point).
  - `present`: the boolean presence mask (`aggregation .!= 0`).

## `Ascertainment`

Scale the expected observations of an underlying observation model by an
ascertainment prior process.

The `latent_model` slot takes a latent model for a **time-varying** ascertainment
effect, or a bare `Distribution` for a single **constant** ascertainment factor
shared across the series (wrapped in an [`Intercept`](@ref), so one value is drawn
and broadcast). Whatever is passed generates a length-`length(Y_t)`
series which is combined with the expected observations `Y_t` through `transform`
before being passed to the inner observation `model`. The default `transform`
applies a multiplicative effect on the exponential scale
(`(Y_t, x) -> xexpy.(Y_t, x)`), so a value `x` multiplies the expected
observation by `exp(x)`. The prior is prefixed with `latent_prefix` (a latent
model via [`PrefixLatentModel`](@ref), a distribution via its sampled-variable
name) unless the prefix is the empty string.

The slot holds the prefixed prior, and setting it with `Accessors.@set` applies
the same prefixing, so a raw prior set into it gives the model the constructor
would have built. `latent_prefix` is the single place the ascertainment's
variables are named, so a [`PrefixLatentModel`](@ref) put in the slot is
re-prefixed to it rather than nested under it.

# Arguments

  - `obs_model`: the [`Ascertainment`](@ref) model.
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest Ascertainment; output = false
using ComposableTuringIDModels, Distributions
# The default transform reads the effect on the log scale, so `log(0.1)` is a 10%
# ascertainment rate.
obs = Ascertainment(PoissonError(), FixedIntercept(log(0.1)))
rand(as_turing_model(obs, missing, fill(10.0, 5)))
# A bare Distribution / prior gives a single constant ascertainment factor.
obs_const = Ascertainment(PoissonError(), Normal(0.0, 0.1))
rand(as_turing_model(obs_const, missing, fill(10.0, 5)))
nothing
# output
```

## Fields

  - `model`: the underlying observation model the ascertained expected
    observations are passed to.
  - `latent_model`: the prior model generating the ascertainment effect (a latent
    model for a time-varying effect, a distribution/prior for a constant factor),
    prefixed unless `latent_prefix` is empty.
  - `transform`: the function `(Y_t, x)` combining expected observations with the
    ascertainment effect.
  - `latent_prefix`: the prefix applied to the ascertainment prior's variables.

## `BinomialError`

A binomial observation-error model: the observed successes are binomially
distributed about a per-time-point number of trials `N` and a success
probability supplied by the expected series.

```math
y_t \sim \mathrm{Binomial}(N_t, p_t)
```

Unlike the count error families ([`PoissonError`](@ref),
[`NegativeBinomialError`](@ref)) — whose expected series `Y_t` is an expected
**count** — the expected series passed to `BinomialError` is the success
**probability** ``p_t \in [0, 1]`` (e.g. a prevalence, test-positivity, or
ascertainment proportion).

## The number-of-trials `N` comes from the data

A binomial likelihood needs a number of trials **per time point**, `N_t`. `N` is
*known data* (it is not inferred), so — like the observed successes — it is
supplied through the observation data `y_t`, **not** stored on the model. The
`BinomialError` struct carries no data.

The observation data is a `NamedTuple` with a `y` field (the observed successes)
and an `N` field (the number of trials):

```julia
y_t = (y = observed_successes, N = trials)
```

where `N` is a scalar `Integer` (the same trials at every time point) or an
`AbstractVector{<:Integer}` (per-time-point trials). To **simulate**, pass
`y = missing` while still supplying `N`, e.g.
`y_t = (y = missing, N = fill(20, n))`.

A per-time-point `N` is right-aligned against the expected series in the same
way the observed successes are, so it can be given with one entry per
observation or one per expected value. Both put the same trials on the same
time points; only the unused head differs. `N` must be long enough to cover
every scored time point (the overlap of the two series). This matters for a
[`SplitObservations`](@ref) branch whose lead-in is shorter than its neighbours': it gets
more expected values than the caller has observations, and its `N` does not
have to be padded to match.

This follows the same `NamedTuple`-data pattern as a [`SplitObservations`](@ref) stream: the
shared [`define_y_t`](@ref) hook unpacks the `y` field that every error model
scores, and `BinomialError` additionally reads the `N` field it needs.

# Examples
```jldoctest BinomialError; output = false
using ComposableTuringIDModels
be = BinomialError()
# 20 trials per time point; the expected series is a success probability.
mdl = as_turing_model(be, (y = missing, N = fill(20, 10)), fill(0.3, 10))
rand(mdl)
nothing
# output
```

## `BroadcastLatentModel`

Broadcast a shorter latent process to length `n` under a broadcast rule.

The inner model is generated over the length the rule requires
([`broadcast_n`](@ref)), then expanded to length `n` ([`broadcast_rule`](@ref)).

# Arguments

  - `model`: the [`BroadcastLatentModel`](@ref).
  - `n`: the length of the broadcasted series to generate.

# Examples
```jldoctest BroadcastLatentModel; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RandomWalk, RepeatEach
each = BroadcastLatentModel(RandomWalk(), 7, RepeatEach())
rand(as_turing_model(each, 10))
nothing
# output
```

The `model` slot is a length-`n` PATH slot: a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref), giving a constant inner path; a process,
an [`IID`](@ref), or a vector passes through. Use [`IID`](@ref) for `n`
independent draws. It is composed through [`as_turing_submodel`](@ref).

## Fields

  - `model`: the underlying latent model.
  - `period`: the broadcast period.
  - `broadcast_rule`: the [`AbstractBroadcastRule`](@ref) applied.

## `CatalystODEParams`

Declarative, model-agnostic ODE parameter component built from **any** `Catalyst`
`ReactionSystem`, usable as the parameter component of an [`ODEProcess`](@ref) in
place of the hand-coded [`SIRParams`](@ref) / [`SEIRParams`](@ref).

You declare a reaction network and give priors for its initial conditions and
rate parameters; `Catalyst` + `ModelingToolkit` generate the ODE system **and a
symbolic Jacobian** (`jac = true`), so there is no hand-written vector field or
Jacobian to keep in sync, and nothing here is specialised to a particular
compartmental model. Construct it for an SIR network, an SEIR network, or any
other network the same way — only the reactions change.

Sampling and problem rebuilding are **symbolic**: `as_turing_model` samples each
supplied prior into a flat Turing variable named after its species / parameter
symbol (e.g. `β`, `S`) and returns symbolic `symbol => value` maps, which
`remake` places into the problem by name. There is no positional-index
bookkeeping, so species / parameter ordering inside the compiled problem is never
assumed. Index the resulting solution symbolically too, with the network's own
handles: `sol2infs = sol -> sol[rn.I, :]`.

!!! note "Optional extension"
    The constructor and sampling logic load only when `Catalyst` and
    `ModelingToolkit` are present (`using ComposableTuringIDModels, Catalyst,
    ModelingToolkit`). The heavy symbolic stack stays out of the default
    install; the hand-coded models remain the zero-latency default.
    Constructing a `CatalystODEParams` before loading `Catalyst` raises an
    informative error.

# Arguments

  - `rn`: the `Catalyst` `ReactionSystem` (e.g. from `@reaction_network`).

# Keyword Arguments

  - `tspan`: the ODE solution time span.
  - `u0_priors`: the initial conditions, as symbolic-handle ⇒ spec pairs
    (`[rn.S => Beta(...), rn.R => 0.0, ...]`). Each spec is either a
    `Distribution` (sampled, as a flat variable named after the species) or a
    plain `Real` (a fixed initial value, not sampled). Every species of `rn`
    must appear.
  - `p_priors`: the rate parameters, as symbolic-handle ⇒ spec pairs
    (`[rn.β => LogNormal(...), ...]`), each a `Distribution` (sampled) or a
    fixed `Real`. Every parameter of `rn` must appear.

# Fields

  - `prob`: the `ODEProblem` built from `rn` (auto symbolic Jacobian).
  - `u0_specs`: per-species specs (symbolic handle, flat name, prior-or-fixed).
  - `p_specs`: per-parameter specs (symbolic handle, flat name, prior-or-fixed).

# Examples
```julia
using ComposableTuringIDModels, Catalyst, ModelingToolkit
using OrdinaryDiffEq, Distributions
sir = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end
params = CatalystODEParams(sir;
    tspan = (0.0, 30.0),
    u0_priors = [sir.S => Beta(99, 1), sir.I => Beta(1, 99), sir.R => 0.0],
    p_priors = [
        sir.β => LogNormal(log(0.3), 0.1), sir.γ => LogNormal(log(0.1), 0.1),
    ])
process = ODEProcess(params = params, sol2infs = sol -> sol[sir.I, :])
```

## `CombineInfections`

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

## `CombineLatentModels`

Combine several latent models of the same length by summing their outputs.

Each component is generated over the full length `n` and the results are added.
When a non-empty prefix is supplied for a component it is wrapped in a
[`PrefixLatentModel`](@ref) so its variables stay distinct.

# Arguments

  - `latent_models`: the [`CombineLatentModels`](@ref) collection.
  - `n`: the shape to generate — a length or an `(n_strata, n_time)` shape,
    whatever the component models accept.

# Examples
```jldoctest CombineLatentModels; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: AR
using ComposableTuringIDModels: Intercept
combined = CombineLatentModels([Intercept(Normal(2, 0.2)), AR()])
rand(as_turing_model(combined, 10))
nothing
# output
```

## Fields

  - `models`: the tuple of latent models (prefix-wrapped where a prefix is set).
  - `prefixes`: the vector of prefixes, one per model.

## `ConcatLatentModels`

Concatenate several latent models along time into one length-`n` series.

The length `n` is partitioned across the component models by `dimension_adaptor`
(default [`equal_dimensions`](@ref)); each component generates its own segment
and the segments are concatenated.

# Arguments

  - `latent_models`: the [`ConcatLatentModels`](@ref) collection.
  - `n`: the total length of the latent series to generate.

# Examples
```jldoctest ConcatLatentModels; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: AR
using ComposableTuringIDModels: Intercept
combined = ConcatLatentModels([Intercept(Normal(2, 0.2)), AR()])
rand(as_turing_model(combined, 10))
nothing
# output
```

## Fields

  - `models`: the tuple of latent models (prefix-wrapped where a prefix is set).
  - `no_models`: the number of models in the collection.
  - `dimension_adaptor`: maps `(n, no_models)` to a vector of segment lengths.
  - `prefixes`: the vector of prefixes, one per model.

## `DataRequirements`

What data a model needs, stream by stream.

## Fields

  - `n`: the number of observations the model was asked for.
  - `series_length`: the length of the infection series built internally —
    `n` plus the deepest chain's lead-in.
  - `streams`: one [`StreamRequirement`](@ref) per observation stream.

Indexing by stream name returns that stream's requirement, and iterating runs
over the streams in order.

## `DiffLatentModel`

Model a latent process as a `d`-fold differenced version of an inner process.

If ``\tilde Z_t`` is the inner (undifferenced) latent path supplied via `model`,
then

```math
\Delta^{(d)} Z_t = \tilde Z_t,
```

and ``Z_t`` is recovered by applying `cumsum` `d` times. The `d` initial terms
are inferred from the prior in `init`; `d` equals the length of that prior.

The `init` slot takes a raw prior: pass a vector of `Distribution`s (its length
sets `d`), or a richer prior model. It is sampled through
[`as_turing_submodel`](@ref).

The `model` slot is a length-`n` PATH slot: a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref), giving a constant inner path; use
[`IID`](@ref) for `n` independent draws.

The inner process would otherwise draw its own `init` alongside this model's,
so it is namespaced under `diff`. The bare `init` is this model's integration
constants and `diff.damp`, `diff.init` and so on are parameters of the
*differenced* series. Pin one through the nested form,
`fix(mdl, (diff = (damp = 0.1,),))`. Spelling the dotted path as a single
symbol matches nothing, and `fix` ignores a name the model does not have, so
such a call silently pins nothing.

Composing `DiffLatentModel` over an `AR` gives an ARIMA-style latent process.

# Examples
```jldoctest DiffLatentModel; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
diff = DiffLatentModel(; model = RandomWalk(), init = [Normal(), Normal()])
mdl = as_turing_model(diff, 10)
rand(mdl)
nothing
# output
```

The names the composition produces:

```jldoctest DiffLatentModel; output = false
using DynamicPPL: VarInfo
keys(VarInfo(mdl))
nothing
# output
```

## `DirectInfections`

Model unobserved infections as a direct transformation of an internally
generated latent path.

```math
Z_t \sim \text{latent}, \qquad I_t = g\!\left(\hat I_0 + Z_t\right)
```

where the latent model `Z` supplies ``Z_t``, ``g`` is `transformation`, and the
unconstrained initial infections ``\hat I_0`` are drawn from the prior in
`initialisation`. The latent process is generated *inside* the model rather than
threaded in from outside, so `as_turing_model` takes a [`ModelShape`](@ref) `n`
and returns the named tuple `(; I_t, Z_t)`.

This model carries no generation interval — it never uses one — so it takes a
`transformation` directly ([`Renewal`](@ref) is the only infection model that
carries a generation interval).

Handing `Z` a [`Stratify`](@ref) (or [`Replicate`](@ref)) and calling
`as_turing_model(model, (n_strata, n_time))` gives one direct-infections series
per stratum, each with its own seed (from a vector-valued `initialisation`, or
the same scalar seed broadcast to every stratum). This model has no coupling
slot. A plain transformation of the latent path has no incidence window for a
mixing operator to act on. See [`Renewal`](@ref) for coupled strata.

## Fields

  - `Z`: the latent process model (an [`AbstractPriorModel`](@ref)) generating
    ``Z_t``. A length-`n` PATH slot: a bare `Distribution` here is auto-wrapped
    in an [`Intercept`](@ref), giving a constant path (one shared draw broadcast
    to length `n`); use [`IID`](@ref) for `n` independent draws, or
    [`Stratify`](@ref)/[`Replicate`](@ref) for a strata axis.
  - `transformation`: the link mapping the unconstrained sum to non-negative
    infections (default `exp`).
  - `initialisation`: the prior for the unconstrained initial infections (a
    `Distribution` or prior model, sampled through [`as_turing_submodel`](@ref)).

# Examples
```jldoctest DirectInfections; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
inf = DirectInfections(; Z = RandomWalk(), initialisation = Normal())
mdl = as_turing_model(inf, 10)
rand(mdl)
nothing
# output
```

Stratified, sharing a random walk with partially pooled per-stratum deviations:

```jldoctest DirectInfections; output = false
using ComposableTuringIDModels: Stratify, RandomWalk, Hierarchy
strat = DirectInfections(; Z = Stratify(RandomWalk(), Hierarchy()),
    initialisation = Normal())
size(as_turing_model(strat, (3, 10))().I_t)
nothing
# output
```

## `ExactGP`

An **exact Gaussian-process** latent process.

The exact counterpart of [`HilbertSpaceGP`](@ref). Where the Hilbert-space model
approximates the GP by a short weighted sum of fixed basis functions, this model
forms the full ``n \times n`` covariance matrix ``K`` from the covariance
`kernel` and draws the path from it directly, so it is the *exact* GP the
Hilbert-space model approximates:

```math
K_{ij} = \sigma^2\, k(x_i, x_j; \ell), \qquad
f = L z, \quad L L^\top = K + \tau\sigma^2 I,
\quad z_i \sim \mathrm{Normal}(0, 1).
```

The nugget ``\tau`` is *relative*: it scales with ``\sigma^2``, the diagonal of
``K``. A fixed absolute nugget is swamped once the sampler visits a large
``\sigma``, and the Cholesky factorisation then throws on a matrix that is only
numerically indefinite, ending the chain; a nugget with an absolute floor
instead dominates the covariance at small ``\sigma``. Scaling it leaves the
relative variance inflation at ``\tau`` throughout. A floor of
``\tau\,\varepsilon`` is added so the factorisation stays defined at
``\sigma = 0`` exactly, where ``K`` vanishes.

The path is drawn non-centred: standard-normal weights ``z`` are pushed through
the Cholesky factor ``L`` of the covariance. As with [`HilbertSpaceGP`](@ref)
this keeps only ``\ell``, ``\sigma`` and the length-`n` weights ``z`` sampled, a
parameterisation NUTS handles well. Unlike the Hilbert-space model, the
covariance and its Cholesky factorisation depend on the sampled ``\ell`` and
``\sigma``, so they are rebuilt on **every** log-density evaluation at ``O(n^3)``
cost. That is the price of exactness, and the reason the Hilbert-space
approximation exists; this model is the accuracy reference to compare it against,
best suited to short series.

Kernels are the package's own types (`SqExponentialKernel`, `Matern32Kernel`,
`Matern52Kernel`), the same kernels [`HilbertSpaceGP`](@ref) uses. The kernel sees the standardised index
[`standardised_index`](@ref), exactly as in [`HilbertSpaceGP`](@ref), so the
length scale ``\ell`` is scale-free and means the same thing for both models.
That grid depends only on `n`, so — again as in [`HilbertSpaceGP`](@ref) —
[`as_turing_model`](@ref) builds it once and captures it rather than rebuilding
it inside the `@model` body; only the covariance and its factorisation are
per-evaluation work.

## Fields

  - `length_scale`: prior for the length scale ``\ell``; it must put no mass
    below zero, since the covariance is not positive definite at
    ``\ell \le 0``. Checked at construction.
  - `marginal_std`: prior for the marginal standard deviation ``\sigma``; it
    must put no mass below zero. Checked at construction.
  - `kernel`: the covariance kernel, a `Kernel` (default
    `SqExponentialKernel()`).
  - `jitter`: relative diagonal nugget ``\tau`` for a stable Cholesky factor
    (default `1e-6`); the amount added is ``\tau\sigma^2``.

## Sampled variables

``\ell`` and ``\sigma`` are sampled under those names, and the `n` weights as
`z`, so a chain reads as `chain[:σ]` and a value is pinned with
`fix(model, (ℓ = 0.5, σ = 0.5))`.

Those names reach the top level of a composed model unprefixed, where `σ`
collides with the `σ` of an error model such as [`NormalError`](@ref) and
`check_model` fails. Wrap the process in [`PrefixLatentModel`](@ref) and its
hyperparameters become `gp.ℓ` and `gp.σ`. [Composable design](@ref) covers
why names are generic and prefixes local.

# Examples
```jldoctest ExactGP; output = false
using ComposableTuringIDModels, Distributions
gp = ExactGP()
mdl = as_turing_model(gp, 30)
rand(mdl)
nothing
# output
```

A rougher prior with a Matérn-3/2 kernel:
```jldoctest ExactGP; output = false
using ComposableTuringIDModels: Matern32Kernel
gp_matern = ExactGP(kernel = Matern32Kernel())
length(as_turing_model(gp_matern, 30)())
nothing
# output
```

Composed with an error model that owns a `σ` of its own, prefixed so the two
scales stay apart:
```jldoctest ExactGP; output = false
using ComposableTuringIDModels: Renewal
using DynamicPPL: VarInfo
composed = IDModel(
    Renewal(;
        generation_time = [0.3, 0.4, 0.3],
        rt = PrefixLatentModel(; model = gp, prefix = "gp"),
        initialisation = Normal()
    ),
    NormalError()
)
keys(VarInfo(as_turing_model(composed, fill(10.0, 20), 20)))
nothing
# output
```

## `ExpGrowthRate`

Model unobserved infections via an internally generated time-varying exponential
growth rate.

```math
r_t \sim \text{latent}, \qquad I_t = g\!\left(\hat I_0 + \sum_{s \le t} r_s\right)
```

where the latent model `rt` supplies the (log) growth rates ``r_s``, ``g`` is
`transformation`, and the unconstrained initial infections ``\hat I_0`` come from
the prior in `initialisation`. The growth-rate process is generated *inside* the
model, so `as_turing_model` takes a [`ModelShape`](@ref) `n` and returns the
named tuple `(; I_t, Z_t)` with `Z_t` the growth-rate path.

This model carries no generation interval — it never uses one — so it takes a
`transformation` directly ([`Renewal`](@ref) is the only infection model that
carries a generation interval).

Handing `rt` a [`Stratify`](@ref) (or [`Replicate`](@ref)) and calling
`as_turing_model(model, (n_strata, n_time))` gives one growth-rate series per
stratum, each cumulated (and seeded) independently. This model has no coupling
slot. The cumulative sum has no incidence window for a mixing operator to act
on. See [`Renewal`](@ref) for coupled strata.

## Fields

  - `rt`: the latent process model (an [`AbstractPriorModel`](@ref)) generating
    the growth-rate path. A length-`n` PATH slot: a bare `Distribution` here is
    auto-wrapped in an [`Intercept`](@ref), giving a constant path (one shared
    draw broadcast to length `n`); use [`IID`](@ref) for `n` independent draws,
    or [`Stratify`](@ref)/[`Replicate`](@ref) for a strata axis.
  - `transformation`: the link mapping the unconstrained cumulative sum to
    non-negative infections (default: numerically equivalent to `exp`,
    implemented via `LogExpFunctions.xexpy` for numerical stability).
  - `initialisation`: prior for the unconstrained initial infections (a
    `Distribution` or prior model, sampled through [`as_turing_submodel`](@ref)).

# Examples
```jldoctest ExpGrowthRate; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
egr = ExpGrowthRate(; rt = RandomWalk(), initialisation = Normal())
rand(as_turing_model(egr, 10))
nothing
# output
```

Stratified, each stratum an independent growth-rate path:

```jldoctest ExpGrowthRate; output = false
using ComposableTuringIDModels: Replicate, RandomWalk
strat = ExpGrowthRate(; rt = Replicate(RandomWalk(); n_strata = 3), initialisation = Normal())
size(as_turing_model(strat, (3, 10))().I_t)
nothing
# output
```

## `FixedIntercept`

A fixed (non-sampled) intercept broadcast to a length-`n` latent process.

## `Gravity`

A gravity coupling operator with inferred exponents.

The exponents of [`gravity`](@ref) are prior slots, so the operator is
rebuilt from sampled values on every draw.
The coupling between strata is therefore estimated rather than assumed.
Handing one to [`Renewal`](@ref)'s `mixing` keyword is the only difference
from a fixed matrix.
The renewal draws it before the scan.

Each exponent slot takes a bare `Distribution` (one scalar draw), a
[`FixedIntercept`](@ref) to hold it fixed, or any other prior model, so a
partly-fixed operator needs no separate type.

Both the fixed and the inferred path call the same [`gravity`](@ref) function,
so they cannot drift.

## Fields

  - `pop`: the population of each stratum.
  - `dist`: the `strata × strata` distance matrix.
  - `α`: prior for the exponent on the destination population.
  - `β`: prior for the exponent on the origin population.
  - `γ`: prior for the exponent on distance.
  - `within`: the own-stratum weight, relative to a typical pairwise term.

# Examples
```jldoctest Gravity; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Gravity
pop = [1.0e6, 2.0e5]
dist = [0.0 50.0; 50.0 0.0]
g = Gravity(pop, dist; α = Normal(0, 0.5), β = Normal(0, 0.5),
    γ = truncated(Normal(2, 0.5), 0, Inf))
size(as_turing_model(g, (2, 20))())
nothing
# output
```

## `HalfNormal`

A half-normal prior distribution parameterised by its mean `μ`.

```math
X \sim \text{HalfNormal}(\mu) \iff X = |Y|,\quad
Y \sim \mathrm{Normal}\!\left(0, \mu\sqrt{\pi/2}\right)
```

so that ``\mathbb{E}[X] = \mu``.

# Examples
```jldoctest HalfNormal; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: HalfNormal
hn = HalfNormal(1.0)
nothing
# output
```

## `HierarchicalNormal`

A non-centred hierarchical normal latent process.

```math
\eta_t = \text{mean} + \sigma\, \epsilon_t, \quad \epsilon_t \sim
\mathrm{Normal}(0, 1), \quad \sigma \sim \text{std\_prior}
```

## Fields

  - `mean`: the mean of the normal process.
  - `std`: the prior for the standard deviation ``\sigma`` — a `Distribution`
    (a constant ``\sigma``, one scalar RV) or a process (a length-`n`, e.g.
    time-varying, scale). Drawn through the single [`as_turing_submodel`](@ref)
    seam and broadcast over the innovations, so a process makes the scale
    time-varying (stochastic volatility) with no other change.

# Examples
```jldoctest HierarchicalNormal; output = false
using ComposableTuringIDModels, Distributions
hn = HierarchicalNormal()
mdl = as_turing_model(hn, 10)
rand(mdl)
nothing
# output
```

## `Hierarchy`

Partially pool a per-group level across groups, where the cross-group
relationship is itself a prior model.

`Hierarchy` is a non-centred partial-pooling latent process over a grouping
dimension. Built with `as_turing_model(h, n_groups)` it draws a single shared
level ``\mu`` from `mean` and `n_groups` group deviations from `across`, and
returns the **numeric** length-`n_groups` vector

```math
\ell_g = \mu + \delta_g, \qquad g = 1, \ldots, n_{\text{groups}},
```

with ``\delta`` the group deviations. It returns numeric values (like every other
latent model), so it threads straight into any latent slot — e.g. an infection
model's `Z` — with no group-axis contract change.

The number of groups is **not** a field of the struct: it is supplied at build
time (read from the grouping dimension of the data), exactly the way a series
length `n` is passed to `as_turing_model(latent, n)`.

Both slots take a raw prior (a bare `Distribution`, or a latent/prior model),
sampled through [`as_turing_submodel`](@ref), so the pooling behaviour is
parameterised rather than hard-coded through `across`:

  - an i.i.d.-Normal ([`IID`](@ref)`(Normal())`, the default) gives **classic
    exchangeable partial pooling** — each group's deviation is an independent
    draw shrunk toward the shared level;
  - a [`RandomWalk`](@ref) relates **neighbouring** groups (adjacent age-bands /
    ordered strata), so the group effects are correlated along the grouping
    dimension;
  - any other [`AbstractPriorModel`](@ref) works — the hierarchy is a prior
    process *over the grouping dimension*.

This is the numeric, contract-compliant partial-pooling construct: it returns
length-`n_groups` values rather than per-group model variants, and takes its
cross-group relationship through the prior interface.

## Fields

  - `mean`: prior for the shared level ``\mu`` (a `Distribution` or prior model).
  - `across`: the cross-group relationship generating the group deviations
    (default `IID(Normal())`). A length-`n_groups` PATH slot: a bare
    `Distribution` here is auto-wrapped in an [`Intercept`](@ref) — a constant
    deviation shared across groups — so use [`IID`](@ref) for exchangeable
    (independent) group deviations.

# Examples
```jldoctest Hierarchy; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Hierarchy, IID
# Partially pool a per-group level across 3 groups with classic (exchangeable)
# pooling; n_groups is supplied at build time.
h = Hierarchy(; across = IID(Normal(0.0, 1.0)))
length(as_turing_model(h, 3)())
nothing
# output
```

## `HilbertSpaceGP`

A **Hilbert-space approximate Gaussian process** (HSGP) latent process.

A Gaussian process places a prior over functions and is a natural latent process
for a smoothly varying quantity such as ``\log R_t``. An exact GP is impractical
inside a sampler: it needs an ``n \times n`` covariance factorisation that costs
``O(n^3)`` per leapfrog step. This model uses the **Hilbert-space basis-function
approximation** of [riutortmayol2023practical](@citep), which writes the GP as a
short weighted sum of fixed basis functions

```math
f(x) \approx \sum_{j=1}^{m} \phi_j(x)\, \sqrt{S(\sqrt{\lambda_j})}\; \beta_j,
\qquad \beta_j \sim \mathrm{Normal}(0, 1),
```

where the eigenfunctions ``\phi_j`` and eigenvalues ``\lambda_j`` of the Laplacian
on the interval ``[-L, L]`` are

```math
\phi_j(x) = \sqrt{\tfrac{1}{L}}\, \sin\!\Big(\sqrt{\lambda_j}\,(x + L)\Big),
\qquad \sqrt{\lambda_j} = \frac{\pi j}{2 L},
```

and ``S`` is the spectral density of the chosen covariance `kernel`. The kernels are
`SqExponentialKernel` (the default) gives very smooth paths, while
`Matern32Kernel` / `Matern52Kernel` give progressively rougher ones. Only the
[`spectral_density`](@ref) changes between kernels; the basis is shared. The
Gaussian-process case study checks the basis against the Gram matrix
[`kernel_matrix`](@ref) builds
from the same kernel, and compares this model against [`ExactGP`](@ref).

Only ``\ell``, ``\sigma`` and the ``m`` weights ``\beta`` are sampled; the basis
``\phi_j`` and eigenvalues ``\lambda_j`` depend only on `n`, `m` and the boundary
factor `c`, **not** on any sampled parameter. [`as_turing_model`](@ref) therefore
builds them outside the `@model` body and captures them, so nothing in the basis
is differentiated and each log-density evaluation only reweights and combines a
fixed matrix. (Composed inside another model — a [`Renewal`](@ref) whose `rt`
slot is this GP — the enclosing `@model` reconstructs its submodels on every
evaluation, so the basis is rebuilt *inside* the traced call. It still depends
on no sampled parameter, but it is executed and taped like the rest of the body,
so it is not free; the Gaussian-process case study measures what that costs.)
The latent path is a cheap matrix–vector product of a fixed basis against a
small set of standard-normal weights — a non-centred parameterisation that is
fast and samples well under NUTS, including with
[Mooncake](https://chalk-lab.github.io/Mooncake.jl/) reverse-mode AD.

The accuracy/speed trade-off is controlled by two numbers
[riutortmayol2023practical](@citep): the number of basis functions `m` (more
basis functions resolve shorter length scales, at linear cost) and the boundary
factor `c` (the domain is extended to ``L = c\,S`` beyond the half-range ``S`` of
the standardised inputs, so that boundary effects do not distort the fit).
Because the inputs are standardised to unit standard deviation (see
[`standardised_index`](@ref)), ``\ell`` is scale-free — measured in standard
deviations of the inputs, not raw time steps — so a fixed `m` stays adequate as
the series length changes.

The two act at opposite ends of the length-scale range, and each sets the floor
on accuracy where the other cannot help. A **short** ``\ell`` needs a larger `m`:
the basis has to resolve wiggles finer than ``2L/m``. A **long** ``\ell`` —
comparable to the standardised half-range ``S \approx \sqrt 3`` — needs a larger
`c`, because the approximation is periodic on ``[-L, L]`` and a slowly varying
path feels that boundary; adding basis functions does nothing for it. Below
`c = 1.2` that boundary error cannot be cleared by any `m`, so the constructor
rejects it.

!!! warning "The defaults are tuned for the squared-exponential kernel"
    With `m = 20` and `c = 1.5` the squared-exponential covariance is
    reconstructed to a few parts in ten thousand for ``\ell`` between roughly
    0.3 and 0.5, degrading to 1.6% at ``\ell = 0.2`` and 26% at ``\ell = 0.1``
    (where `m` is what fixes it: `m = 60` brings ``\ell = 0.1`` back to three
    parts in ten thousand) and to 1.5% at ``\ell = 0.8`` (where `c` sets the
    floor instead). **The Matérn kernels are markedly worse at the same `m`** —
    their spectral density has an algebraic rather than Gaussian tail, so the
    truncated basis discards more of it. At ``\ell = 0.3`` the `Matern32Kernel`
    error is about 2.5%, roughly 110 times the squared-exponential figure, and
    at ``\ell = 0.5`` it is still 0.6%; `Matern52Kernel` sits between the two.

    A truncated basis loses variance rather than adding it, so where `m` is too
    small the process is systematically **under-dispersed**: at `m = 20` the
    implied marginal standard deviation against a nominal ``\sigma = 1`` is
    0.99/0.96/0.97 (squared-exponential / Matérn-3/2 / Matérn-5/2) at
    ``\ell = 0.2`` and 0.89/0.84/0.86 at ``\ell = 0.1``, which biases the
    inferred ``\sigma`` upward without being visible in a plot of the fit. The
    default ``\ell`` prior puts roughly a fifth of its mass below 0.15, so raise
    `m` for a fit that settles on a short length scale, and raise it further for
    a Matérn kernel. The prior's floor of 0.05 is a numerical guard on the
    spectral density, not a claim that a 20-function basis resolves that scale.

## Fields

  - `length_scale`: prior for the length scale ``\ell``; it must put no mass
    below zero, since ``\ell \le 0`` has no spectral density. Checked at
    construction.
  - `marginal_std`: prior for the marginal standard deviation ``\sigma``; it
    must put no mass below zero. Checked at construction.
  - `m`: number of basis functions.
  - `c`: boundary factor; the GP is approximated on ``[-L, L]`` with
    ``L = c S``.
  - `kernel`: the covariance kernel, a `Kernel` (default
    `SqExponentialKernel()`).

## Sampled variables

``\ell`` and ``\sigma`` are sampled under those names, and the `m` basis
weights as `β`, so a chain reads as `chain[:σ]` and a value is pinned with
`fix(model, (ℓ = 0.5, σ = 0.5))`.

Those names reach the top level of a composed model unprefixed, where `σ`
collides with the `σ` of an error model such as [`NormalError`](@ref) and
`check_model` fails. Wrap the process in [`PrefixLatentModel`](@ref) and its
hyperparameters become `gp.ℓ` and `gp.σ`. [Composable design](@ref) covers
why names are generic and prefixes local.

# Examples
```jldoctest HilbertSpaceGP; output = false
using ComposableTuringIDModels, Distributions
gp = HilbertSpaceGP()
mdl = as_turing_model(gp, 30)
rand(mdl)
nothing
# output
```

A rougher prior with a Matérn-3/2 kernel:
```jldoctest HilbertSpaceGP; output = false
using ComposableTuringIDModels: Matern32Kernel
gp_matern = HilbertSpaceGP(kernel = Matern32Kernel())
length(as_turing_model(gp_matern, 30)())
nothing
# output
```

Composed with an error model that owns a `σ` of its own, prefixed so the two
scales stay apart:
```jldoctest HilbertSpaceGP; output = false
using ComposableTuringIDModels: Renewal
using DynamicPPL: VarInfo
composed = IDModel(
    Renewal(;
        generation_time = [0.3, 0.4, 0.3],
        rt = PrefixLatentModel(; model = gp, prefix = "gp"),
        initialisation = Normal()
    ),
    NormalError()
)
keys(VarInfo(as_turing_model(composed, fill(10.0, 20), 20)))
nothing
# output
```

## `IDModel`

A composed epidemiological model linking an infection process and an observation
model.

The infection process owns its own latent (parameter) process internally, so
a composed model is just two parts: infections, then observations.

Sampling [`as_turing_model(model, y_t, n)`](@ref as_turing_model) runs the two
stages as submodels, with `n` the number of OBSERVATIONS:

```math
I_t \;\xrightarrow{\text{infections}}\;
y_t \;\xrightarrow{\text{observations}}\; \text{data}
```

The returned generated quantities are `(; generated_y_t, expected_y_t, I_t, Z_t)`,
with an `I_seed` for an infection model that exposes a seeding window (a
[`Renewal`](@ref) does).
`generated_y_t` is the observation model's sampled `y_t` (the observed-or-simulated
series, or a `NamedTuple` of streams for a [`SplitObservations`](@ref)); `expected_y_t` is its
pre-error `expected` series (the uniform observation return contract). `Z_t` is the
infection model's internal latent draw (e.g. the (log) ``R_t`` path), kept
accessible as a generated quantity, or `nothing` for infection models with no
exposable latent (e.g. [`ODEProcess`](@ref)). Pass `y_t = missing` to simulate
from the prior, or a data vector to condition.

An observation chain with delays in it consumes the head of the series it is
given, so the infection process is run over `n + observation_lead_in(model)`
time points and the observation model scores all `n` observations. That is
derived from the chain, not asked of the caller: `n` is always the number of
observations, and supplying a different number of them is an error rather than
a silent reinterpretation. [`data_requirements`](@ref) reports what a model
needs before it is built.

## Fields

  - `infection_model`: the infection process model generating ``I_t`` (and its
    internal latent ``Z_t``).
  - `observation_model`: the observation model mapping ``I_t`` to ``y_t``.

# Examples
```jldoctest IDModel; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
model = IDModel(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal()),
    PoissonError())
mdl = as_turing_model(model, missing, 20)
rand(mdl)
nothing
# output
```

## `IDProblem`

A composed model and the data it is fitted to.

An [`IDModel`](@ref) says what the process is. The data says how long it runs
and how many streams it has. Holding the two together means
[`as_turing_model(problem)`](@ref as_turing_model) and
[`data_requirements(problem)`](@ref data_requirements) need no length restated.

The shape of the infection process is fixed at build time rather than stored on
the problem. The observation model states what it can of its own stratum count
(see [`infection_strata`](@ref)), and the data is read only where the model
leaves that count open. A plain vector gives a single series, while a
`strata x time` matrix or a `NamedTuple` of streams gives a stratified process.
Data whose array dimensions mean something else does not stratify anything. A
[`ReportTriangle`](@ref)'s rows are reference days, and a
[`BinomialError`](@ref)'s `N` field is a trials covariate rather than a second
stream.

Construction refuses streams that disagree with each other. It cannot see a
length disagreement on a single series, because the observation count is read
from that same series, so ask [`data_requirements`](@ref) for that.

A problem whose observations have not arrived yet is one over a blank series,
`Vector{Missing}(missing, n)`. The data is attached, or swapped for a refit,
with `Accessors`:

```julia
using Accessors
fitted = @set problem.data = y
```

Printing an `IDProblem` shows the component tree and a summary of the data.

# Arguments

  - `model`: the composed [`IDModel`](@ref).
  - `data`: the observations. A vector, a `strata x time` matrix, or a
    `NamedTuple` of streams.

# Examples
```jldoctest IDProblem; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
model = IDModel(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal()),
    PoissonError())
problem = IDProblem(model, Vector{Missing}(missing, 20))
nothing
# output
```

```jldoctest IDProblem; output = false
rand(as_turing_model(problem))
nothing
# output
```

## Fields

  - `model`: the composed [`IDModel`](@ref).
  - `data`: the observations.

## `IID`

Model a latent process ``\epsilon_t`` as independent, identically distributed
draws from `ϵ_t`.

```math
\epsilon_t \sim \text{Prior}, \quad t = 1, \ldots, n
```

# Examples
```jldoctest IID; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: IID
model = IID(Normal(0, 1))
mdl = as_turing_model(model, 10)
rand(mdl)
nothing
# output
```

## `ImportedCases`

Imported-cases modifier for a [`Renewal`](@ref).

Adds an externally seeded importation rate to the renewal incidence,

```math
\iota_t = g(\tilde\iota_t), \qquad
I_t = \iota_t + \mathcal R_t \sum_{i=1}^{n-1} I_{t-i} g_i,
```

so infections can arrive from outside the modelled population — the mechanism
behind a renewal process that would otherwise die out from a zero initial
incidence, and behind reintroduction after local elimination.

For infection arriving from another *modelled* stratum, rather than from
outside the system altogether, use the renewal `mixing` slot instead;
handing this modifier a [`Stratify`](@ref) rate
gives a `strata × time` importation rate, one exogenous stream per stratum,
read per step with [`at`](@ref) exactly as a shared rate is.

`importation_rate` is a per-step parameter slot holding the **unconstrained**
rate ``\tilde\iota_t``, read at step ``t`` with [`at`](@ref): a bare
`Distribution` is one unknown constant shared across time, a
`Vector{<:Distribution}` or a latent process (e.g. a [`RandomWalk`](@ref)) is a
length-`n` path. The modifier maps whatever it gets onto the positive rate
``\iota_t`` with its own `transformation` ``g`` (default `exp`), so importation
is positive by construction and *any* latent process can drive it — a
time-varying ``\iota_t`` stays positive even as the underlying path crosses
zero.

The rate is drawn before the scan through the modifier seam (see
[`AbstractRenewalModifier`](@ref)), giving the ComposableRecurrences
`Transform(+, ι)` modifier that adds ``\iota_t`` at step ``t``.
Where it sits in the modifier tuple therefore decides how it composes:
placed *after* a [`SusceptibleDepletion`](@ref) the imports are added to
the depleted incidence, so they are not scaled by the susceptible fraction
and do not themselves deplete the pool; placed *before* it they are treated
as part of the incidence the pool depletes.

The drawn rate is named `import_rates`, prefixed by the modifier's **position**
in the renewal's modifier tuple, so its posterior is read from a chain as

```julia
model = Renewal(gen_int, SusceptibleDepletion(N), ImportedCases(Normal());
    rt = RandomWalk(), initialisation = Normal())
# `modifier_2` because importation is the second modifier; `exp` puts the
# draws back on the scale of imports per unit time.
exp.(vec(chain[@varname(modifier_2.import_rates)]))
```

Inserting or reordering modifiers renames it.

Nothing clamps the incidence afterwards: the renewal recursion stays positive
because ``\iota_t`` is, which is `transformation`'s job. Passing
`transformation = identity` hands that job to you, and a rate that goes negative
then subtracts from the incidence.

# Arguments

  - `importation_rate`: the unconstrained importation-rate prior — a
    `Distribution`, a `Vector{<:Distribution}`, or any prior/latent process.

# Keyword Arguments

  - `transformation`: the map from the unconstrained rate onto the positive
    importation rate (default `exp`).

# Examples

The rate's prior joins the renewal's parameters under the modifier's position,
here `modifier_1.import_rates`:

```jldoctest ImportedCases; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal
r = Renewal([0.2, 0.3, 0.5], ImportedCases(Normal(-1.0, 0.5));
    rt = FixedIntercept(0.0), initialisation = Normal())
keys(rand(as_turing_model(r, 5)))
nothing
# output
```

## Fields

  - `importation_rate`: the unconstrained importation-rate prior.
  - `transformation`: the map onto the positive importation rate.

## `InWindow`

Broadcast rule that places the latent process on a declared index window and
returns zero at every index outside it.

The inner process is generated over `length(window)` steps, so it costs nothing
outside the window and its own dynamics run only across it.

# Examples
```jldoctest InWindow; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: InWindow
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(InWindow(2:3), [1.0, 2.0], 5, 1)
nothing
# output
```

## Fields

  - `window`: the index window the process is placed on.

## `InfectionNoise`

Stochastic infections for a renewal process, giving the noise family and its width.

A deterministic renewal fixes infections at the renewal expectation ``\iota_t``.
`InfectionNoise` gives them a distribution of their own, matched to the first two moments of a negative binomial.

```math
\mathbb{E}[I_t] = \iota_t, \qquad
\mathrm{Var}[I_t] = \iota_t \left(1 + \iota_t \xi^2\right),
```

``\iota_t = R_t \sum_i I_{t-i} g_i`` is the renewal expectation and ``\xi`` the overdispersion, so ``\xi = 0`` leaves Poisson variance.
The coefficient of variation that follows is ``c_t = \sqrt{1/\iota_t + \xi^2}``, which diverges as ``\iota_t`` approaches zero.
An arbitrarily small expectation would then get an arbitrarily wide draw.
A smooth upper limit ``u - \mathrm{softplus}(u - c_t, k)`` holds it, with `cv_cap` = ``u`` and `cv_sharpness` = ``k``.
An infinite `cv_cap` removes the limit and restores the exact negative-binomial variance.

Being smooth costs the limit an absolute offset, ``\log(1 + e^{-k(u - c_t)}) / k``, which is 0.2% of the coefficient of variation at the defaults and ``6.7 \times 10^{-4}`` as ``c_t`` approaches zero.
Subtracting it from a smaller coefficient of variation would leave zero or less, which is no distribution at all, so the limit applies only while it returns a positive value.
Below that the limit is nowhere near binding, 0.5 against ``6.7 \times 10^{-4}``, and the exact coefficient of variation is used.
This is reached with `overdispersion = 0` past a few million infections.

`dist` is the family those moments are matched onto.
The default `LogNormal` keeps infections positive by construction, so no truncation is needed and no proposal can drive a downstream log-normal observation model to a negative mean.
`Normal` gives the linear form, at the cost of an unbounded support the renewal recursion can carry below zero.
Any family `ReparameterisedDistributions` registers for `(:mean, :sd)` works with `StochasticRenewal` and forward simulation.
Non-centred gradient sampling on `Renewal` also requires a parameter-differentiable `quantile` (`LogNormal` and `Normal` work; families such as `Gamma` do not until `EpiAwareADTools` supports `quantile_ad_safe`).

The same specification drives both parameterisations.

  - [`StochasticRenewal`](@ref) is **centred**.
    Infections are the sampled parameter and the likelihood informs them directly.
    Prefer it.
  - Used as a positional modifier on a [`Renewal`](@ref) it is **non-centred**.
    Standard normals are sampled and the location and scale applied inside the scan.
    That is what the modifier seam can express, and it is the worse parameterisation when the data are informative.

# Keyword Arguments

  - `dist`: the noise family (default `LogNormal`).
  - `overdispersion`: the prior for ``\xi``, or a fixed scalar that costs no parameter.
  - `cv_cap`: the soft upper limit on the coefficient of variation.
  - `cv_sharpness`: how sharply that limit is approached.

# Examples

A wider family and no cap, used by a [`StochasticRenewal`](@ref).

```jldoctest InfectionNoise; output = false
using ComposableTuringIDModels, Distributions, Random
noise = InfectionNoise(; dist = Normal, overdispersion = 0.3, cv_cap = Inf)
sr = StochasticRenewal(
    [0.2, 0.3, 0.5]; rt = FixedIntercept(0.0),
    initialisation = Normal(log(500.0), 0.0), noise = noise
)
as_turing_model(sr, 8)(Xoshiro(1)).I_t
nothing
# output
```

## Fields

  - `dist`: the noise family, matched to the negative-binomial moments.
  - `overdispersion`: the prior for ``\xi``, or a fixed scalar.
  - `cv_cap`: the soft upper limit on the coefficient of variation.
  - `cv_sharpness`: the sharpness of that limit.

## `Intercept`

Broadcast a single sampled intercept value to a length-`n` latent process.

The field `intercept` sets the prior the intercept is drawn from — a
`Distribution`, drawn with a native tilde (a single scalar draw broadcast to
length `n`).

# Examples
```jldoctest Intercept; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Intercept
int = Intercept(Normal(0, 1))
mdl = as_turing_model(int, 10)
rand(mdl)
nothing
# output
```

## `Kernel`

Abstract supertype of the stationary covariance kernels used by
[`ExactGP`](@ref) and [`HilbertSpaceGP`](@ref).

## `LatentDelay`

Apply a reporting delay to an underlying observation model.

The expected observations are convolved with the delay PMF before being passed
to the wrapped `model`. `LatentDelay` shortens the expected
observation vector by the length of the delay PMF to avoid fitting to partially
observed data.

The delay composes through the same constant-vs-process seam as every other
parameter, so it can be **fixed** (a known PMF, or a continuous distribution
discretised once at construction), **uncertain** (an [`UncertainDelay`](@ref)
whose distribution's parameters are prior slots, sampled and rediscretised per
draw so the delay is inferred), or **time-varying** (a delay that changes with
time). A time-varying delay is either a deterministic per-time sequence of PMFs or
an [`UncertainDelay`](@ref) with a process-valued parameter; it is applied with a
time-indexed convolution (one kernel per step). The uncertain and
process-valued cases thread their parameters through the same
[`as_turing_submodel`](@ref) seam every other component uses, so a prior on the
delay composes exactly like a prior anywhere else in the model.

## Constructors
  - `LatentDelay(model, pmf)` — from a fixed delay PMF (non-negative, sums to 1).
  - `LatentDelay(model, distribution; D, Δd)` — discretise a fixed continuous
    delay distribution once with `ComposableRecurrences.delay_masses`
    (a primary event uniform over `Δd`, via CensoredDistributions.jl). `D` is the truncation horizon; if omitted and
    `distribution` has finite support (e.g. it was built with `truncated`),
    the support's upper bound is used as `D` directly, so a caller who has
    already truncated the distribution does not need to repeat the horizon
    as a separate keyword — `truncated(dist, lower, upper)` is enough.
  - `LatentDelay(model, pmfs::AbstractVector{<:AbstractVector})` — a deterministic
    time-varying delay from a per-time sequence of PMFs (one per time point, all
    the same length, each non-negative and summing to 1).
  - `LatentDelay(model, delay::UncertainDelay)` — an inferred delay whose
    distribution parameters carry priors; time-invariant when the parameters are
    `Distribution`s and time-varying when any is a process (see
    [`UncertainDelay`](@ref)).

## Fields

  - `model`: the wrapped observation model the delayed expected observations are
    passed to.
  - `delay`: the delay specification — the fixed delay PMF (a vector), a
    per-time sequence of PMFs, or an [`UncertainDelay`](@ref) component that
    samples the delay parameters and builds the PMF(s) per draw. It is held as
    it was given, lag 0 first.

# Examples

A fixed delay:

```jldoctest LatentDelay; output = false
using ComposableTuringIDModels, Distributions
obs = LatentDelay(NegativeBinomialError(), truncated(Normal(5.0, 2.0), 0.0, Inf))
mdl = as_turing_model(obs, missing, fill(10, 30))
mdl()
nothing
# output
```

A fixed delay with an explicit horizon expressed on the distribution itself
(truncating above at 15, rather than passing `D = 15.0` separately):

```jldoctest LatentDelay; output = false
bounded = LatentDelay(
    NegativeBinomialError(), truncated(Normal(5.0, 2.0), 0.0, 15.0)
)
length(bounded.delay)
nothing
# output
```

A deterministic time-varying delay — a PMF per time point (here sharpening over
time), all the same length:

```jldoctest LatentDelay; output = false
n = 30
pmfs = [(w = [0.6 - 0.01t, 0.3, 0.1 + 0.01t]; w ./ sum(w)) for t in 1:n]
tv = LatentDelay(PoissonError(), pmfs)
as_turing_model(tv, missing, fill(100.0, n))().y_t
nothing
# output
```

## `LogNormalError`

A log-normal observation-error model with an inferred coefficient of variation.

The noise is **relative**. The distribution's real-space mean is the expected
value and its real-space standard deviation is proportional to it, so
``\sigma`` is a coefficient of variation rather than an absolute scale.

```math
\mathbb{E}[y_t] = Y_t, \qquad \mathrm{sd}[y_t] = \sigma Y_t, \qquad
y_t \sim \mathrm{LogNormal}(\mu_t, s)
```

A `LogNormal` is parameterised on the log scale, so those two moments are
converted to its native parameters:

```math
s^2 = \log(1 + \sigma^2), \qquad \mu_t = \log Y_t - s^2 / 2
```

``s`` does not depend on ``Y_t``, so a constant coefficient of variation is a constant variance on the log scale.
Reach for it where the spread grows with the level, which [`NormalError`](@ref) cannot express.

`cv` sets the prior for ``\sigma``, drawn through the single
[`as_turing_submodel`](@ref) seam and read per time point via `at`, so a
process makes the noise time-varying. It is sampled under the name `cv`.

Equivalent to `ObservationError(LogNormal; sd = cv, relative = true)`, which
is what to reach for with any other family.

# Examples
```jldoctest LogNormalError; output = false
using ComposableTuringIDModels, Distributions
lne = LogNormalError()
rand(as_turing_model(lne, missing, fill(100.0, 5)))
nothing
# output
```

## Fields

  - `cv`: prior for the coefficient of variation.

## `MA`

A moving-average MA(`q`) latent process.

```math
Z_t = \epsilon_t + \sum_{i=1}^{q} \theta_i \epsilon_{t-i}
```

with coefficients ``\theta`` from the prior in `θ` and innovations from the
error model `ϵ_t`. The order `q` is the length of the coefficient prior.

`ϵ_t` is a length-`n` path slot: a process gives time-varying innovations, while
a bare `Distribution` is auto-wrapped in an [`Intercept`](@ref), giving a
constant innovation path (one shared draw broadcast to every step). Use
[`IID`](@ref) for `n` independent innovations.

At order 1 the `θ` slot decides whether the coefficient is **constant or
time-varying**, through the same single-seam mechanism as [`AR`](@ref)'s damping:
`MA(θ = Normal(...))` is a constant coefficient (one scalar RV) while
`MA(θ = RandomWalk())` threads a per-step coefficient path. Higher-order (`q > 1`)
coefficients are constant.

# Examples
```jldoctest MA; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: MA
ma = MA()
mdl = as_turing_model(ma, 10)
rand(mdl)
nothing
# output
```

## `Matern32Kernel`

Matérn-3/2 kernel, ``k(r) = (1 + \sqrt{3} r) \exp(-\sqrt{3} r)`` for the
scaled distance ``r = |x - y| / \ell``.

## `Matern52Kernel`

Matérn-5/2 kernel, ``k(r) = (1 + \sqrt{5} r + 5 r^2 / 3) \exp(-\sqrt{5} r)``
for the scaled distance ``r = |x - y| / \ell``.

## `MissingObservations`

A partially-missing observation vector split into a concrete value vector and
a presence mask, so it carries no `Missing` in its type.

`value[i]` is the observed entry at `i` when `present[i]` is `true`, and an
unused placeholder otherwise. Defined here (rather than in `compose.jl`, where
`concrete_observations` builds one) so that it loads before the
observation-error models that score one directly, further down the include
order.

An absent entry is missing at random, so it is marginalised out: neither scored
nor sampled, and costing no parameter. Predictive values at those points come
from replaying the posterior afterwards, not from carrying them through the fit
(see [`forecast`](@ref)).

The carrier reads like the ragged vector it replaces. It reports `length` and
`size`. A scalar index gives `missing` at an absent entry, and a vector index
gives a carrier of the selected entries. A component that subsets its data
positionally, such as [`Aggregate`](@ref), therefore takes one unchanged.

# Examples
```jldoctest MissingObservations; output = false
using ComposableTuringIDModels: MissingObservations
carrier = MissingObservations([1.0, 0.0, 3.0], [true, false, true])
carrier[2], carrier[[1, 3]].value
nothing
# output
```

## `ModelShape`

The shape a shape-aware component's `n` argument can take.

`n::Int` asks for a length-`n` path; `n::Dims{2}` asks for an
`(n_strata, n_time)` matrix, which is `size(I_t)` for a stratified infection
process. A bare `Distribution` is the one exception to the contract: it ignores
whichever shape it is asked for and draws a single scalar.

# Examples
```jldoctest ModelShape; output = false
using ComposableTuringIDModels: ModelShape
ModelShape
nothing
# output
```

## `NegativeBinomialError`

A negative-binomial observation-error model with an inferred cluster factor.

The field `cluster_factor` sets the prior for the cluster factor — a
`Distribution` (a constant, one scalar RV) or a process (a length-`n`, e.g.
time-varying, overdispersion). It is drawn through the single
[`as_turing_submodel`](@ref) seam and read per time point via `at`, so a process
makes the overdispersion time-varying with no other change.

# Examples
```jldoctest NegativeBinomialError; output = false
using ComposableTuringIDModels, Distributions
nb = NegativeBinomialError()
mdl = as_turing_model(nb, missing, fill(10, 10))
rand(mdl)
nothing
# output
```

## `NegativeBinomialMeanClust`

Construct a [`SafeNegativeBinomial`](@ref) from a mean `μ` and cluster factor
`α` using the variance relationship ``\sigma^2 = \mu + \alpha\,\mu^2``.

# Arguments

  - `μ`: the mean of the distribution.
  - `α`: the cluster factor relating mean and variance.

# Examples
```jldoctest NegativeBinomialMeanClust; output = false
using ComposableTuringIDModels
NegativeBinomialMeanClust(10.0, 0.1)
nothing
# output
```

## `NormalError`

A normal (Gaussian) observation-error model with an inferred standard deviation.

Unlike [`PoissonError`](@ref) and [`NegativeBinomialError`](@ref), which model
**count** observations, `NormalError` models **continuous** observations: each
observed value is normally distributed about its expected value,

```math
y_t \sim \mathrm{Normal}(Y_t, \sigma),
```

with the standard deviation ``\sigma`` drawn from the prior in `std`. It is the
minimal non-count observation error, useful for already-aggregated or transformed
quantities (e.g. log-incidence, prevalence proportions, wastewater
concentrations) where a Gaussian likelihood is appropriate.

The noise is **absolute**, so ``\sigma`` does not scale with the expected value.
For noise proportional to it use [`LogNormalError`](@ref), and for any other family [`ObservationError`](@ref).

The field `std` sets the prior for ``\sigma`` — a `Distribution` (a constant, one
scalar RV) or a process (a length-`n`, e.g. time-varying, standard deviation). It
is drawn through the single [`as_turing_submodel`](@ref) seam and read per time
point via `at`, so a process makes the observation noise time-varying with no
other change.

# Examples
```jldoctest NormalError; output = false
using ComposableTuringIDModels, Distributions
ne = NormalError()
mdl = as_turing_model(ne, missing, fill(10.0, 10))
rand(mdl)
nothing
# output
```

## `Null`

A null latent model that generates `nothing` (no latent variables).

# Examples
```jldoctest Null
using ComposableTuringIDModels
using ComposableTuringIDModels: Null
null = Null()
mdl = as_turing_model(null, 10)
isnothing(mdl())

# output

true
```

## `ODEProcess`

An infection process defined by solving an ODE.

`ODEProcess` combines a parameter struct (`params`, e.g. [`SIRParams`](@ref) or
[`SEIRParams`](@ref), whose `as_turing_model` samples `(u0, p)`) with a `solver`,
extra `solver_options`, and a `sol2infs` link mapping the ODE solution to a
latent-infection series. The compartmental dynamics are fully determined by the
sampled ODE parameters, so the model carries no separate latent ``R_t`` process:
its `as_turing_model` samples the parameters, solves the ODE, and returns
`(; I_t, Z_t)` with `Z_t = nothing` (no exposable latent path).

# Arguments

  - `infection`: the [`ODEProcess`](@ref).
  - `n`: the requested series length; passed through to the parameter model
    (the ODE dimension is fixed, so `n` is otherwise unused — `nothing` is also
    accepted).

# Examples
```jldoctest ODEProcess; output = false
using ComposableTuringIDModels, OrdinaryDiffEq, Distributions, LogExpFunctions
sirparams = SIRParams(
    tspan = (0.0, 100.0),
    infectiousness = LogNormal(log(0.3), 0.05),
    recovery_rate = LogNormal(log(0.1), 0.05),
    initial_prop_infected = Beta(1, 99))
N = 1000.0
sir_process = ODEProcess(
    params = sirparams,
    sol2infs = sol -> softplus.(N .* sol[2, :]),
    solver_options = (; saveat = 1.0))
as_turing_model(sir_process, nothing)()
nothing
# output
```

## Fields

  - `params`: the ODE parameter model (an [`AbstractPriorModel`](@ref), e.g.
    [`SIRParams`](@ref) / [`SEIRParams`](@ref), whose `as_turing_model` samples
    `(u0, p)`).
  - `solver`: the ODE solver (default `AutoVern7(Rodas5P())`).
  - `sol2infs`: link mapping the ODE solution to an infection series.
  - `solver_options`: extra options passed to `solve`, as a `NamedTuple` (a
    `Dict` is converted to one when the process is built).

## `ObservationError`

An observation-error model parameterised by the moments of any family.

Each observed value has the expected value as its mean and a sampled spread as
its standard deviation, with the family's native parameters solved for from
that pair:

```math
\mathbb{E}[y_t] = Y_t, \qquad
\mathrm{sd}[y_t] = \sigma \ \text{or} \ \sigma Y_t, \qquad
y_t \sim F(Y_t, \sigma)
```

`relative` chooses between the two.
`false`, the default, makes ``\sigma`` an absolute standard deviation.
`true` makes it a coefficient of variation, so the noise scales with the expected value.
A relative log-normal is the usual choice for a concentration or another strictly positive continuous measurement.
An absolute normal is [`NormalError`](@ref).

The family is any `ReparameterisedDistributions` registers for `(:mean, :sd)`, which is how a new family becomes a call rather than a new type.
`Normal` and `LogNormal` take a closed-form path instead of the moment solve.
An invalid moment pair, which a diverging sampler reaches, scores ``-\infty`` rather than raising mid-gradient.

`sd` sets the prior for ``\sigma``, either a `Distribution` giving one scalar or a process giving a length-`n` spread.
It is drawn through the single [`as_turing_submodel`](@ref) seam and read per time point via `at`, so a process makes the observation noise time-varying.
It is sampled under the name `σ`.

# Arguments

  - `dist`: the observation family, e.g. `LogNormal`.

# Keyword Arguments

  - `sd`: the prior for the spread ``\sigma``.
  - `relative`: whether the spread scales with the expected value.

# Examples
```jldoctest ObservationError; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: HalfNormal
# A relative-noise gamma: 20% coefficient of variation about the expectation.
oe = ObservationError(Gamma; sd = HalfNormal(0.2), relative = true)
rand(as_turing_model(oe, missing, fill(100.0, 5)))
nothing
# output
```

## Fields

  - `dist`: the observation family.
  - `sd`: the prior for the spread.
  - `relative`: whether the spread scales with the expected value.

## `PoissonError`

A Poisson observation-error model.

# Examples
```jldoctest PoissonError; output = false
using ComposableTuringIDModels
poi = PoissonError()
mdl = as_turing_model(poi, missing, fill(10, 10))
rand(mdl)
nothing
# output
```

## `PrefixLatentModel`

Wrap an inner latent model so its sampled variables are prefixed with `prefix`.

The inner model is prefixed with `DynamicPPL.prefix` before being sampled as a
submodel, so its variables appear as `prefix.varname`.

# Arguments

  - `model`: the inner latent model.
  - `n`: the shape to generate — a length or an `(n_strata, n_time)` shape,
    whatever the inner model accepts.

# Examples
```jldoctest PrefixLatentModel; output = false
using ComposableTuringIDModels
pm = PrefixLatentModel(; model = HierarchicalNormal(), prefix = "Test")
rand(as_turing_model(pm, 10))
nothing
# output
```

The `model` slot takes a raw component: a latent model, or a `Distribution` (or a
vector of them).

## Fields

  - `model`: the latent model to prefix.
  - `prefix`: the string prefix applied to the inner model's variables.

## `PrefixObservationModel`

Wrap an inner observation model so its sampled variables are prefixed with
`prefix`.

The inner model is prefixed with `DynamicPPL.prefix` before being sampled as a
submodel, so its variables appear as `prefix.varname`.

# Arguments

  - `observation_model`: the [`PrefixObservationModel`](@ref).
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest PrefixObservationModel; output = false
using ComposableTuringIDModels
pm = PrefixObservationModel(; model = PoissonError(), prefix = "Test")
mdl = as_turing_model(pm, missing, fill(10.0, 5))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the inner observation model to prefix.
  - `prefix`: the string prefix applied to the inner model's variables.

## `R_to_r`

Exponential growth rate `r` implied by a reproduction number `R₀` and discrete
generation interval `w`.

Solves ``R_0 \sum_i w_i e^{-r i} = 1`` with `ComposableRecurrences.growth`,
the inverse of [`r_to_R`](@ref).
A non-positive or non-finite `R₀` has no growth rate and gives `NaN`.

# Arguments

  - `R₀`: the reproduction number.
  - `w`: the discrete generation interval weights (or a [`Renewal`](@ref) model,
    whose generation interval is used).

# Examples
```jldoctest R_to_r; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: R_to_r
R_to_r(1.5, [0.2, 0.3, 0.5])
nothing
# output
```

## `RandomWalk`

Model the latent process ``Z_t`` as a random walk.

```math
Z_t = Z_0 + \sum_{i=1}^{t} \epsilon_i
```

where ``Z_0`` is drawn from the prior in `init` and the increments
``\epsilon_i`` come from the error model `ϵ_t` (a `HierarchicalNormal` by
default, giving an inferred step standard deviation).

The `init` slot takes a raw prior: pass a bare `Distribution`, or a richer prior
model. It is sampled through [`as_turing_submodel`](@ref).

`ϵ_t` is a length-`n` PATH slot: a process gives time-varying increments, while
a bare `Distribution` is auto-wrapped in an [`Intercept`](@ref), giving a
**constant** increment path (one shared draw broadcast to every step). Use
[`IID`](@ref) for `n` independent increments.

# Examples
```jldoctest RandomWalk; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
rw = RandomWalk()
mdl = as_turing_model(rw, 10)
rand(mdl)
nothing
# output
```

## `RecordExpectedInfections`

Record an infection model's noise-free expectation as a tracked generated
quantity (`exp_I_t`).

The wrapped model runs unchanged, keeping its own variable names, and the
expectation is tracked with `:=` so a chain recovers it as `chain[:exp_I_t]`.
Where the wrapped model draws infections, as a [`StochasticRenewal`](@ref) does
and as a [`Renewal`](@ref) carrying an [`InfectionNoise`](@ref) modifier does,
`exp_I_t` is the incidence entering the draw, so it is
post-[`SusceptibleDepletion`](@ref) and pre-noise. Where the model draws none it
is the committed series itself.

A model used unwrapped computes no expectation at all.

# Arguments

  - `model`: the infection model whose expectation is recorded.

# Examples
```jldoctest RecordExpectedInfections; output = false
using ComposableTuringIDModels, Distributions, Random
using ComposableTuringIDModels: Renewal
rec = RecordExpectedInfections(
    Renewal(
        [0.2, 0.3, 0.5], InfectionNoise(); rt = FixedIntercept(0.0),
        initialisation = Normal(log(100.0), 0.0)
    )
)
out = as_turing_model(rec, 8)(Xoshiro(1))
out.exp_I_t
nothing
# output
```

## Fields

  - `model`: the infection model whose expected infections are recorded.

## `RecordExpectedLatent`

Record the inner latent vector as a tracked generated quantity (`exp_latent`).

# Arguments

  - `model`: the inner latent model whose output is recorded.
  - `n`: the shape to generate — a length or an `(n_strata, n_time)` shape,
    whatever the inner model accepts.

# Examples
```jldoctest RecordExpectedLatent; output = false
using ComposableTuringIDModels
rm = RecordExpectedLatent(FixedIntercept(0.1))
rand(as_turing_model(rm, 1))
nothing
# output
```

The `model` slot is a length-`n` PATH slot: a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref), giving a constant inner path; a process,
an [`IID`](@ref), or a vector passes through. Use [`IID`](@ref) for `n`
independent draws. It is composed through [`as_turing_submodel`](@ref).

## Fields

  - `model`: the latent model whose expected latent vector is recorded.

## `RecordExpectedObs`

Record the expected observations as a tracked generated quantity (`exp_y_t`).

The expected observations `Y_t` are tracked via the `:=` syntax before the inner
`model` is applied unchanged, so the expected observations are available in the
returned chain alongside the inner model's variables.

# Arguments

  - `model`: the [`RecordExpectedObs`](@ref) model.
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest RecordExpectedObs; output = false
using ComposableTuringIDModels
obs = RecordExpectedObs(PoissonError())
mdl = as_turing_model(obs, missing, fill(10.0, 5))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the inner observation model whose expected observations are recorded.

## `Renewal`

Model unobserved infections via a time-varying renewal process driven by an
internally generated (log) reproduction number.

```math
Z_t \sim \text{latent}, \qquad
\mathcal R_t = g(Z_t), \qquad
I_t = \mathcal R_t \sum_{i=1}^{n-1} I_{t-i} g_i
```

where the latent model `rt` supplies the (log) reproduction number ``Z_t``, ``g``
is `transformation`, ``g_i`` is the discrete generation interval, and the
pre-window infections decay at the growth rate implied by ``\mathcal R_1``. The
``R_t`` process is generated *inside* the model, so `as_turing_model` takes a
[`ModelShape`](@ref) `n` and returns the named tuple `(; I_t, Z_t, I_seed)` with
`Z_t` the (log) ``R_t`` path and `I_seed` the seeding window the scan started
from, which is not part of `I_t`.

The seeding window is deterministic unless `initialisation` is wrapped in a
[`SeedingPath`](@ref), which estimates the whole run-up instead of decaying a
single level.

Renewal is the one infection model that needs a generation interval, so it takes
one directly through the `generation_time` keyword, which dispatches on the value:
a discrete probability vector is used as-is, a continuous `Distribution` is
discretised internally (see the constructor), and a pmf-producing prior model
(e.g. an [`UncertainDelay`](@ref)) lets the generation interval itself be
**inferred** — its distribution's parameters carry priors and the interval is
rediscretised per draw through the [`as_turing_submodel`](@ref) seam.

The recursion is run by ComposableRecurrences.jl as a `Recurrence` whose kernel
is the generation interval, lag 1 first, and whose gain is ``\mathcal R_t``.
[`AbstractRenewalModifier`](@ref)s, given positionally or through the
`modifiers` keyword, become its modifiers. Either form takes any generation
time and the
discretisation keywords, so a modifier and a continuous generation time compose:
`Renewal(Gamma(2, 1.5), SusceptibleDepletion(N); D_gen = 15.0)`. Passing a
[`SusceptibleDepletion`](@ref)`(N)` gives a renewal process with a fixed
population ``N`` and susceptible depletion
```math
I_t = \frac{S_{t-1}}{N} \mathcal R_t \sum_{i=1}^{n-1} I_{t-i} g_i, \qquad
S_t = S_{t-1} - I_t.
```
Modifiers apply in the order given, and a modifier carrying priors (e.g. an
[`ImportedCases`](@ref) importation rate) draws them once before the scan, so
composing one takes no extra wiring:
`Renewal(gen_int, SusceptibleDepletion(N), ImportedCases(Normal(-1, 0.5)))`.

## Strata and coupling

Handing `rt` a [`Stratify`](@ref) (or [`Replicate`](@ref)) and calling
`as_turing_model(renewal, (n_strata, n_time))` runs one renewal recursion per
stratum. `R_t` is a `n_strata × n_time` matrix, each stratum has its own seed
(from a vector-valued `initialisation`, or the same scalar seed broadcast to
every stratum), and each stratum's incidence window advances on its own. The
`mixing` keyword couples the strata by mixing the generation-interval
convolutions before ``R_t``, so the force of infection on stratum ``g`` is
``R_{g,t} \sum_h K_{gh} \sum_i g_i I_{h,t-i}``. It defaults to `I`
(`LinearAlgebra.I`), leaving strata uncoupled: a `Dims{2}` shape with no mixing
is `n_strata` independent single-series renewal processes sharing one model.
It also takes a `strata × strata × lags` array from [`pairwise_gen_int`](@ref),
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
`UncertainDelay(LogNormal, [Hierarchy(), σ_prior]; D = 14.0)` drawn at
`n_strata`.

## Fields

  - `gen_int`: the discrete generation interval vector (non-negative, sums to 1),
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

## Constructor

  - `Renewal(; generation_time, modifiers = (), rt, initialisation,
    transformation = exp, mixing = I, D_gen = nothing, Δd = 1.0)` — one keyword
    constructor that dispatches on `generation_time`:

      + a discrete probability **vector** (non-negative, sums to 1) is used
        directly as the generation interval;
      + a continuous **`Distribution`** is discretised via double-interval
        censoring (CensoredDistributions.jl), using `D_gen`/`Δd`, with the
        delay-0 bin dropped and the remainder renormalised; and
      + a pmf-producing **prior model** (an [`AbstractPriorModel`](@ref) such as
        an [`UncertainDelay`](@ref)) is held as-is and sampled per draw, giving an
        **inferred** generation interval (an uncertain discretised distribution
        used as the generation interval). Its fixed horizon keeps the interval
        length constant across draws; the lag-0 bin is dropped and the remainder
        renormalised per draw, exactly as for the fixed distribution.

    `D_gen` and `Δd` are not fields, so a `gen_int` set with `Accessors.@set`
    is re-discretised with their defaults. Set it to a pmf vector, or rebuild
    the model, to keep a non-default horizon or bin width.

  - `Renewal(generation_time, modifiers...; rt, initialisation, ...)` — the same
    constructor with the generation time and the modifiers given positionally.

# Examples

A fixed generation interval:

```jldoctest Renewal; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal, RandomWalk
renewal = Renewal(; generation_time = [0.2, 0.3, 0.5], rt = RandomWalk(),
    initialisation = Normal())
rand(as_turing_model(renewal, 20))
nothing
# output
```

An inferred generation interval — an uncertain discretised distribution used as
the generation interval, whose `LogNormal` parameters carry priors:

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal, RandomWalk
gen = UncertainDelay(
    LogNormal, [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)]; D = 14.0)
renewal = Renewal(; generation_time = gen, rt = RandomWalk(),
    initialisation = Normal())
rand(as_turing_model(renewal, 20))

# With a fixed population and susceptible depletion.
depleting = Renewal([0.2, 0.3, 0.5], SusceptibleDepletion(1000.0);
    rt = RandomWalk(), initialisation = Normal())
rand(as_turing_model(depleting, 20))
nothing
# output
```

A continuous generation time discretised by the constructor, carrying a
modifier:

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal, RandomWalk
discretised = Renewal(Gamma(2, 1.5), SusceptibleDepletion(1000.0);
    D_gen = 15.0, rt = RandomWalk(), initialisation = Normal(log(50), 0.2))
length(discretised.gen_int)
nothing
# output
```

An estimated seeding window rather than a decaying one, through
[`SeedingPath`](@ref):

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal, RandomWalk
seeded = Renewal(; generation_time = [0.2, 0.3, 0.5], rt = RandomWalk(),
    initialisation = SeedingPath(RandomWalk(; init = Normal(log(50), 0.5))))
as_turing_model(seeded, 20)().I_seed
nothing
# output
```

A stratified renewal: one recursion per stratum, sharing a random walk in
`R_t`-space with partially pooled per-stratum deviations, left uncoupled
(`mixing` defaults to `I`):

```jldoctest Renewal; output = false
using ComposableTuringIDModels: Renewal, Stratify, RandomWalk, Hierarchy
strat = Renewal(; generation_time = [0.2, 0.3, 0.5],
    rt = Stratify(RandomWalk(), Hierarchy()), initialisation = Normal())
size(as_turing_model(strat, (3, 20))().I_t)
nothing
# output
```

## `RepeatBlock`

Broadcast rule that repeats the latent process in blocks of length `period`
(e.g. a piecewise-constant weekly process).

# Examples
```jldoctest RepeatBlock; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatBlock
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(RepeatBlock(), [1, 2, 3, 4, 5], 10, 2)
nothing
# output
```

## `RepeatEach`

Broadcast rule that repeats the latent process at each position within a period
(e.g. a fixed day-of-week effect).

# Examples
```jldoctest RepeatEach; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(RepeatEach(), [1, 2], 10, 2)
nothing
# output
```

## `Replicate`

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

## `ReportTriangle`

A **2D reporting-triangle** observation model (epinowcast-style nowcasting), the
*joint* counterpart to the [`RightTruncate`](@ref) marginal.

`ReportTriangle` consumes the expected eventual totals `Y_t = μ_t` (per reference
day, the same quantity the infection pipeline produces) together with a
reporting-delay PMF `p` drawn from a **submodel**, expands them to per-cell
expected means `μ_{t,d} = μ_t · p[d + 1]`, and scores **only the observed cells**
of a [`ReportingTriangle`](@ref) (`t + d ≤ now`) under a per-cell count error
model. The not-yet-reported cells are never sampled. Because the model's `Y_t`
stays the eventual total, the nowcast of the eventual total is just `Y_t` read out
as a generated quantity (and the completed triangle is `μ_{t,d}` over *all* `d`).

The delay PMF is supplied as a **composable submodel** `delay_model` — mirroring
how [`RightTruncate`](@ref) takes a [`ReportingCDF`](@ref) — sampled with
`to_submodel(..., false)` inside the model. The default [`ReportingPMF`](@ref)
wraps a fixed PMF (the fixed-delay, independent-cell variant: each observed cell is
an independent Poisson / negative-binomial draw about its mean, via the per-cell
[`AbstractObservationErrorModel`](@ref) supplied as `error_model`). Because the
delay is a submodel, an estimated / time-varying delay — and the multinomial-split
parameterisation — are the seams this grows from (a later phase of the nowcasting
design).

The default PMF is built with the same `ComposableRecurrences.delay_masses`
path that [`LatentDelay`](@ref) uses, with a `Uniform(0, Δd)` primary window, so
the triangle's per-cell means and the right-truncation nowcast share one delay
kernel.

## Constructors

  - `ReportTriangle(error_model, delay_model)` — from a delay submodel producing
    the PMF (e.g. a [`ReportingPMF`](@ref)); `Dmax` is read from it.
  - `ReportTriangle(error_model, pmf::AbstractVector)` — wrap a precomputed delay
    PMF (non-negative, sums to 1) in the default [`ReportingPMF`](@ref).
  - `ReportTriangle(error_model, distribution; D, Δd)` — discretise a continuous
    reporting-delay distribution via double-interval censoring
    (CensoredDistributions.jl) into a [`ReportingPMF`](@ref), exactly as
    [`LatentDelay`](@ref).

## The `y_t` data contract

The observation data is a [`ReportingTriangle`](@ref), built through the shared
[`define_y_t`](@ref) hook from either a matrix or a long-form table:

```julia
y_t = define_y_t(obs, N, Y_t)                       # from a count matrix
y_t = define_y_t(obs, reports, Y_t; now = now)      # from (reference, delay, count) rows
```

Pass `y_t = missing` to **simulate**: `ReportTriangle` builds a fully observed
triangle (`now = n + Dmax`) of `missing` cells and fills them predictively.

## Fields

  - `error_model`: the per-cell count-error model (e.g. [`PoissonError`](@ref),
    [`NegativeBinomialError`](@ref)).
  - `delay_model`: the delay submodel producing the reporting-delay PMF `p`
    (delays `0 … Dmax`); cell `(t, d)` has expected mean `Y_t[t] · p[d + 1]`. The
    default [`ReportingPMF`](@ref) holds a fixed PMF.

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

## `ReportingCDF`

A composable reporting-completeness component: a `Distribution` (or a precomputed
vector) turned into the cumulative reporting proportion by age, for use as the
correction submodel of [`RightTruncate`](@ref).

Given a series length `n`, sampling `as_turing_model(c::ReportingCDF, n)` returns a
length-`n` vector `F` where `F[a + 1]` is the fraction of a reference day's
eventual total reported within `a` days (`a = 0, 1, …, n - 1`), in `[0, 1]`.
Reference days older than the reporting delay's support are fully reported
(`F = 1`), so the vector is padded with ones to length `n`. The CDF built from a
delay distribution is non-decreasing, but `ReportingCDF` does **not** require
monotonicity — a precomputed curve may be non-monotonic, so an over-/under-reporting
correction that recovers can be expressed.

It is the **fixed-delay** default used by [`RightTruncate`](@ref): the completeness
is precomputed once and held constant. Because the correction is supplied to
`RightTruncate` as a submodel, a user can instead pass any latent component that
produces a length-`n` completeness curve — a flexible non-parametric CDF, or even
a non-monotonic correction — without changing `RightTruncate`.

## Constructors

  - `ReportingCDF(distribution; D, Δd)` — discretise a continuous reporting-delay
    distribution via double-interval censoring (CensoredDistributions.jl) and take
    the cumulative sum of the resulting PMF, exactly the released-CD path
    [`LatentDelay`](@ref) uses.
  - `ReportingCDF(cdf)` — from a precomputed completeness vector by age (in
    `[0, 1]`; need not be monotonic).

# Examples
```jldoctest ReportingCDF; output = false
using ComposableTuringIDModels, Distributions
c = ReportingCDF(truncated(Normal(5.0, 2.0), 0.0, Inf))
as_turing_model(c, 10)()
nothing
# output
```

## Fields

  - `cdf`: the reporting-completeness curve by age (`cdf[a + 1]`), in `[0, 1]`
    (need not be monotonic). Padded with ones up to the requested length when
    shorter.

## `ReportingPMF`

A composable reporting-delay PMF component: a `Distribution` (or a precomputed
vector) turned into the reporting-delay PMF `p` (delays `0 … Dmax`), for use as
the delay submodel of [`ReportTriangle`](@ref).

Sampling `as_turing_model(c::ReportingPMF, n)` returns the length-`(Dmax + 1)` PMF
(the argument `n` is the role-interface series length and is ignored — the PMF is
indexed by delay, not reference day). The PMF is non-negative and sums to one;
`Dmax = length(pmf) - 1`.

It is the **fixed-delay** default used by [`ReportTriangle`](@ref): the PMF is
precomputed once and held constant. Because the delay is supplied to
`ReportTriangle` as a submodel — mirroring how [`RightTruncate`](@ref) takes a
[`ReportingCDF`](@ref) — a user can instead pass any latent component producing the
delay PMF, the seam an estimated / time-varying delay grows from.

## Constructors

  - `ReportingPMF(distribution; D, Δd)` — discretise a continuous reporting-delay
    distribution into masses with `ComposableRecurrences.delay_masses` (a primary
    event uniform over `Δd` and an interval of width `Δd`), exactly the path
    [`LatentDelay`](@ref) uses.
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

## `ReportingTriangle`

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

## `RightTruncate`

Correct an underlying observation model for **right-truncation** (not-yet-reported
counts), the EpiNow2-style CDF-scaling nowcast.

The infection → expected-observation pipeline produces ``Y_t = \mu_t``, the
expected *eventual* total for reference day `t`. At the present time `now` (taken
to be the last reference day, `now = n`) a reference day of age ``a = now - t`` has
only had a fraction ``F[a + 1]`` of its eventual total reported, where ``F`` is the
reporting-completeness CDF. The **expected observed-so-far** is therefore
``\mu_t \cdot F[a + 1]``, and conditioning the inner observation error on that —
rather than on the full ``\mu_t`` — corrects the right-truncation. Recent,
still-maturing reference days are automatically down-weighted, while the model's
`Y_t` remains the eventual total (so the nowcast of the eventual total is just
`Y_t` read out as a generated quantity).

The modifier mirrors [`Ascertainment`](@ref): it wraps an inner observation model,
draws a length-`n` correction series from a **submodel**, transforms the
expected-observation vector, and delegates via `to_submodel(..., false)`. The
correction `cdf_model` is any component producing a length-`n` completeness curve
`F` (by age). The default is a fixed [`ReportingCDF`](@ref) built from a reporting
delay distribution (the released-CD case), but because the correction is a submodel
a user can supply a flexible non-parametric CDF — or even a non-monotonic
correction — without changing `RightTruncate`.

The completeness is indexed by **age**: the most recent reference day (`t = n`,
age `0`) is scaled by `F[1]` and the oldest (`t = 1`, age `n - 1`) by `F[n]`, so
the age-indexed series is **reversed** onto the reference-day axis. A
fully-reported correction (all ones) leaves the inner model unchanged.

This is the **fixed-delay** variant. An estimated / time-varying delay (a latent
correction with sampled parameters) is a planned follow-up, and is exactly the
submodel slot generalising to it.

## Constructors

  - `RightTruncate(model, cdf_model)` — from an inner observation model and a
    correction component (a latent-role submodel producing the length-`n`
    completeness curve, e.g. a [`ReportingCDF`](@ref)).
  - `RightTruncate(model, distribution; D, Δd)` — wrap a continuous reporting-delay
    distribution in the default [`ReportingCDF`](@ref) (the released-CD path).
  - `RightTruncate(model, cdf::AbstractVector)` — wrap a precomputed completeness
    vector in a fixed [`ReportingCDF`](@ref).

# Arguments

  - `obs_model`: the [`RightTruncate`](@ref) model.
  - `y_t`: the observed-so-far series (or `missing` when simulating predictively).
  - `Y_t`: the expected *eventual*-total series.

# Examples
```jldoctest RightTruncate; output = false
using ComposableTuringIDModels, Distributions
obs = RightTruncate(NegativeBinomialError(), truncated(Normal(5.0, 2.0), 0.0, Inf))
mdl = as_turing_model(obs, missing, fill(100.0, 30))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the inner observation-error model the corrected expected observations
    are passed to.
  - `cdf_model`: the correction submodel producing the length-`n` reporting
    completeness curve (by age).

## `SEIRParams`

SEIR compartmental model parameters and priors, usable as the latent component of
an [`ODEProcess`](@ref).

```math
\frac{dS}{dt} = -\beta S I, \quad
\frac{dE}{dt} = \beta S I - \alpha E, \quad
\frac{dI}{dt} = \alpha E - \gamma I, \quad
\frac{dR}{dt} = \gamma I
```

The sampled initial infected proportion is split between the exposed and
infectious compartments using the constant-incidence equilibrium proportions
``\gamma/(\alpha+\gamma)`` and ``\alpha/(\alpha+\gamma)``.

!!! tip "Declarative alternative"
    This model's vector field and Jacobian are hand-coded. To build a new or
    custom compartmental network without hand-deriving a Jacobian, use
    [`CatalystODEParams`](@ref): it reads any `Catalyst` reaction network and
    generates the ODE system and Jacobian symbolically (an opt-in extension).

# Arguments

  - `params`: the [`SEIRParams`](@ref) struct.
  - `n`: unused `Int` size argument; accepted for the common `as_turing_model`
    signature.

# Keyword Arguments

  - `tspan`: the ODE solution time span.
  - `infectiousness`: prior for ``\beta``.
  - `incubation_rate`: prior for ``\alpha``.
  - `recovery_rate`: prior for ``\gamma``.
  - `initial_prop_infected`: prior for the initial infected proportion.

# Examples
```jldoctest SEIRParams; output = false
using ComposableTuringIDModels, OrdinaryDiffEq, Distributions
seirparams = SEIRParams(
    tspan = (0.0, 30.0),
    infectiousness = LogNormal(log(0.3), 0.05),
    incubation_rate = LogNormal(log(0.1), 0.05),
    recovery_rate = LogNormal(log(0.1), 0.05),
    initial_prop_infected = Beta(1, 99))
rand(as_turing_model(seirparams, 0))
nothing
# output
```

## Fields

  - `prob`: the `ODEProblem` instance for the SEIR model.
  - `infectiousness`: prior for ``\beta``.
  - `incubation_rate`: prior for ``\alpha``.
  - `recovery_rate`: prior for ``\gamma``.
  - `initial_prop_infected`: prior for the initial infected proportion.

## `SIRParams`

SIR compartmental model parameters and priors, usable as the latent component of
an [`ODEProcess`](@ref).

```math
\frac{dS}{dt} = -\beta S I, \quad
\frac{dI}{dt} = \beta S I - \gamma I, \quad
\frac{dR}{dt} = \gamma I
```

!!! tip "Declarative alternative"
    This model's vector field and Jacobian are hand-coded. To build a new or
    custom compartmental network without hand-deriving a Jacobian, use
    [`CatalystODEParams`](@ref): it reads any `Catalyst` reaction network and
    generates the ODE system and Jacobian symbolically (an opt-in extension).

# Arguments

  - `params`: the [`SIRParams`](@ref) struct.
  - `n`: unused `Int` size argument (the ODE dimension is fixed); accepted for
    the common `as_turing_model` signature.

# Keyword Arguments

  - `tspan`: the ODE solution time span.
  - `infectiousness`: prior for ``\beta``.
  - `recovery_rate`: prior for ``\gamma``.
  - `initial_prop_infected`: prior for the initial infected proportion.

# Examples
```jldoctest SIRParams; output = false
using ComposableTuringIDModels, OrdinaryDiffEq, Distributions
sirparams = SIRParams(
    tspan = (0.0, 30.0),
    infectiousness = LogNormal(log(0.3), 0.05),
    recovery_rate = LogNormal(log(0.1), 0.05),
    initial_prop_infected = Beta(1, 99))
rand(as_turing_model(sirparams, 0))
nothing
# output
```

## Fields

  - `prob`: the `ODEProblem` instance for the SIR model.
  - `infectiousness`: prior for ``\beta``.
  - `recovery_rate`: prior for ``\gamma``.
  - `initial_prop_infected`: prior for the initial infected proportion.

## `SafeNegativeBinomial`

A negative binomial distribution parameterised by `(r, p)` that avoids
`InexactError` at very large means.

The package uses a mean/cluster-factor parameterisation when constructing this
distribution from an expected count (see
[`NegativeBinomialMeanClust`](@ref)).

Construction does not validate `r`/`p`, since these may transiently be
out-of-domain values on the automatic-differentiation path (e.g. built from a
sampled cluster factor while `logpdf` is evaluated). `rand` validates instead,
raising a `DomainError` naming the invalid parameter rather than the opaque
`sqrt`/`Gamma` error a bad value would otherwise surface as.

# Examples
```jldoctest SafeNegativeBinomial; output = false
using ComposableTuringIDModels, Distributions
bigμ = exp(48.0)
σ² = bigμ + 0.05 * bigμ^2
p = bigμ / σ²
r = bigμ * p / (1 - p)
d = SafeNegativeBinomial(r, p)
logpdf(d, 100)
nothing
# output
```

## `SafePoisson`

A Poisson distribution parameterised by its mean `λ` that avoids `InexactError`
for very large means.

Construction does not validate `λ`, since it may transiently be an
out-of-domain value on the automatic-differentiation path. `rand` validates
instead, raising a `DomainError` naming `λ`.

# Examples
```jldoctest SafePoisson; output = false
using ComposableTuringIDModels, Distributions
d = SafePoisson(exp(48.0))
logpdf(d, 100)
nothing
# output
```

## `SeedingPath`

Mark a latent process as the **seeding path** of a [`Renewal`](@ref): the whole
pre-window incidence is estimated, rather than decaying from a single initial
level.

[`Renewal`](@ref)'s `initialisation` slot is a *level*: one value (or one per
stratum) transformed to ``I_0``, with the pre-window incidence decaying at the
growth rate implied by ``\mathcal R_1``.
Wrapping a process in `SeedingPath` changes what that slot means. The process is
drawn at the **window shape** — `len_gen_int` values for a single series,
`n_strata × len_gen_int` for a stratified renewal (so the process needs a strata
axis, e.g. a [`Stratify`](@ref)) — transformed by the renewal's
`transformation`, and used directly as the initial incidence window. Nothing is
decayed and no growth rate is implied, so the data inform the shape of the
run-up.

The window runs oldest to newest, so its last value is the incidence at ``t_0``
and the recurrence's first step convolves the drawn window. It is returned as `I_seed`
in the renewal's generated quantities, whether it was drawn or decayed, so the
seeding phase can be inspected.

A geometric random walk over the seeding phase, with the default `exp`
transformation, is `SeedingPath(RandomWalk(; init = Normal(log(50), 0.5)))`.

## Fields

  - `model`: the latent process generating the (unconstrained) seeding path.

# Examples
```jldoctest SeedingPath; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal, RandomWalk
renewal = Renewal(;
    generation_time = [0.2, 0.3, 0.5], rt = RandomWalk(),
    initialisation = SeedingPath(RandomWalk(; init = Normal(log(50), 0.5))))
as_turing_model(renewal, 10)().I_seed
nothing
# output
```

## `SplitObservations`

SplitObservations one expected series into several named observation streams — the single
observation-composition construct for **parallel**, **cascade**, and
**data-driven strata** composition.

Each stream is a full [`AbstractObservationModel`](@ref) (a bare error family or
a delay / ascertainment / truncation pipeline). `SplitObservations` feeds every stream the
expected series arriving at the point where it sits in the pipeline and
automatically prefixes each stream's sampled variables with its name (via
`DynamicPPL.prefix`), so no manual prefix layer is needed. The uniform
`(; y_t, expected)` return contract exposes each stream's pre-error expected
series so streams can thread on one another.

## Composition by placement

`SplitObservations` is itself an observation model consuming an expected series, so *where*
it sits chooses the composition:

  - **Parallel** — placed high, on infections: every stream observes the same
    ``I_t`` (cases and deaths each a delayed, ascertained fraction of the *same*
    infections). `IDModel(inf, SplitObservations((cases = …, deaths = …)))`.
  - **Cascade** — placed low, inside a stream's pipeline: the shared upstream
    layers run first and `SplitObservations` branches on their expected output, so a later
    stream is observed *downstream* of an earlier one. For deaths as a delayed
    fraction of the *expected reported cases*, share the case delay then split:
    `LatentDelay(SplitObservations((cases = leaf, deaths = pipeline)), case_delay)`.
  - **Data-driven strata** — built from a single **template** model (or a set
    of named streams) plus a weight `map`: the infection→observation
    cardinality is entirely down to `map`, covering the same range of
    cardinalities as above. See [`StrataMap`](@ref) for the underlying
    projection.

The threaded quantity is always a stream's **expected** (pre-error) series, never
its realised noisy draw; observing a downstream stream off another's *sampled*
counts is out of scope.

## Data contract

`y_t` is a NamedTuple of observed series keyed by stream name (or `missing` to
simulate). The return value is `(; y_t, expected)`, each a NamedTuple of
per-stream series. When `SplitObservations` is nested inside another modifier the incoming
`missing` reaches it as a shared placeholder; the explicit stream names let it
still fan out.

In the data-driven strata mode (`m.names === nothing`), `y_t` may instead be
an `AbstractMatrix` (one stream per row, `"group1"`, `"group2"`, … as the
generated names) — the data contract a multi-stratum [`IDModel`](@ref) using
[`CombineInfections`](@ref) on the infection side uses.

The incoming expected series may be a single vector (broadcast to every stream),
a per-stream NamedTuple, an `inf_strata × time` matrix (one stream per row), or a
[`StrataMap`](@ref).

## Streams with different lead-ins

Streams run in parallel off one expected series, so a stream whose chain
consumes a longer lead-in (a longer delay, say) is left with fewer expected
values than its neighbours, and no single series length gives every stream as
many expected values as it has observations. Each stream right-aligns its data
against its own expected series, exactly as a single stream does, so pass each
stream the observations it has. The extra leading expected values of a
shorter-lead-in stream are unobserved run-in, not a length to pad away.

## Constructors

  - `SplitObservations(streams::NamedTuple)` — explicit named streams, one-to-one with the
    incoming expected series.
  - `SplitObservations(streams::NamedTuple, map::AbstractMatrix)` — explicit named streams
    fed by an `obs_strata × inf_strata` weight `map`, so named streams can
    still express a many-to-one, many-to-many, or finer/coarser mapping.
  - `SplitObservations(template::AbstractObservationModel)` — a data-driven strata split
    replicating the template once per `y_t` entry.
  - `SplitObservations(template::AbstractObservationModel, map::AbstractMatrix)` — a strata
    split that projects the incoming expected series (an `inf_strata × time`
    matrix, or a single vector treated as one infection stratum) onto the
    observation streams through the `obs_strata × inf_strata` weight `map`. This
    is the composed-model form of a [`StrataMap`](@ref): the strata come from the
    infection process at run time, so `IDModel(infection, SplitObservations(template, map))`
    maps infections onto streams end-to-end.

# Examples
```jldoctest SplitObservations; output = false
using ComposableTuringIDModels, Distributions
# Parallel: cases and deaths, each a delayed fraction of the SAME infections.
parallel = SplitObservations((
    cases = LatentDelay(NegativeBinomialError(), [0.4, 0.3, 0.2, 0.1]),
    deaths = LatentDelay(NegativeBinomialError(), [0.1, 0.2, 0.3, 0.4])))
rand(as_turing_model(parallel, (cases = missing, deaths = missing), fill(100.0, 12)))

# Cascade: share the case delay, then split so deaths sit downstream of cases.
cascade = LatentDelay(
    SplitObservations((
        cases = PoissonError(),
        deaths = LatentDelay(
            Ascertainment(PoissonError(), FixedIntercept(log(0.1))),
            [0.2, 0.3, 0.5]))),
    [0.5, 0.3, 0.2])
rand(as_turing_model(cascade, (cases = missing, deaths = missing), fill(100.0, 12)))

# Many-to-one: three age strata of infections observed as one hospitalisation
# stream, via a single aggregation row.
hospitalisations = SplitObservations((hosp = NegativeBinomialError(),), [1.0 1.0 1.0])
I_t = [10.0 10.0 10.0; 20.0 20.0 20.0; 5.0 5.0 5.0]   # 3 strata, 3 time steps
rand(as_turing_model(hospitalisations, (hosp = missing,), I_t))
nothing
# output
```

## Fields

  - `streams`: a NamedTuple of per-stream models, or a single strata template.
  - `names`: the stream names, or `nothing` in strata mode (names come from data).
  - `map`: an `obs_strata × inf_strata` weight matrix projecting infection strata
    onto streams, or `nothing` when the incoming expected series is used directly.

## `SqExponentialKernel`

Squared-exponential kernel, ``k(r) = \exp(-r^2 / 2)`` for the scaled distance
``r = |x - y| / \ell``.

## `StochasticRenewal`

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

The default `LogNormal` noise family keeps infections positive, which is where the centred draw's support constraint comes from.
A `Normal` family has no such bound.

Single-series only.
A stratified renewal needs one draw per stratum per step, which this does not provide.

## Fields

  - `gen_int`: the discrete generation interval, or the pmf-producing prior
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

## `StrataMap`

A strata mapping supplied as the expected series to a [`SplitObservations`](@ref): project a
**multi-stratum** expected series onto observation streams through a (possibly
weighted) linear map.

`strata` is an `inf_strata × time` matrix of per-infection-stratum expected
series; `map` is an `obs_strata × inf_strata` weight matrix. Stream `k` receives
``\sum_j \mathrm{map}[k, j]\,\mathrm{strata}[j, :]``, so `map` is the one
mechanism for every infection→observation cardinality:

  - **one-to-one** — `map = I(n)`, or no map at all.
  - **many-to-one** — one aggregation row, e.g. `[1.0 1.0 1.0]` summing three
    infection strata into a single observation stream.
  - **many-to-many** — a general weight matrix.
  - **finer or coarser than the infection process** — a non-square `map`, e.g.
    splitting one infection stratum across two reporting streams with weights
    that sum to 1.

The stream count is `size(map, 1)`, read from the data at model-build time.

## Fields

  - `strata`: the `inf_strata × time` expected series (per infection stratum).
  - `map`: the `obs_strata × inf_strata` weight matrix.

# Examples
```jldoctest StrataMap; output = false
using ComposableTuringIDModels
M = [10.0 10.0 10.0 10.0 10.0; 4.0 4.0 4.0 4.0 4.0]
W = [1.0 0.0; 0.0 1.0; 1.0 1.0]      # stratum 1, stratum 2, and their sum
sm = StrataMap(M, W)
size(sm.map, 1)                      # 3 observation streams
nothing
# output
```

## `Stratify`

Add a strata axis to a shared latent path.

`Stratify(shared, across)` draws `shared` once over the time axis and `across`
over the strata axis, then broadcasts the two together with `combine` into a
`n_strata × n_time` matrix,

```math
Z_{g,t} = \text{combine}(a_{g}, s_t), \qquad
g = 1, \ldots, n_{\text{strata}}, \quad t = 1, \ldots, n_{\text{time}},
```

with ``s`` the `shared` draw and ``a`` the `across` draw. Built with
`as_turing_model(m, (n_strata, n_time))`, so the stratum count is **not** a
field of the struct: it arrives through the shape argument, exactly the way a
series length `n` is passed to a plain path model. One `Stratify` therefore
serves any panel width.

`across` is drawn at [`across_shape`](@ref)`(m.across, n)`, which is
`n_strata` by default: `across` is a length-`n_strata` vector, and `combine`
broadcasts it against a `1 × n_time` row, `(g,) .+ (1, t) ⇒ (g, t)` — a
constant offset per stratum. An `across` model that itself spans both axes
(e.g. [`Replicate`](@ref)) overrides `across_shape` to draw the full
`(n_strata, n_time)` matrix instead, and the same broadcast,
`(g, t) .+ (1, t) ⇒ (g, t)`, now gives a time-varying deviation per stratum.
One `combine` line therefore serves both a constant per-stratum offset and a
time-varying one, with no branch on which `across` was supplied.

The `across` slot is where the pooling choice lives:

  - [`Hierarchy`](@ref) partially pools the per-stratum deviations towards a
    shared level;
  - [`IID`](@ref) draws each deviation independently, giving no pooling;
  - [`FixedIntercept`](@ref)`(0.0)` fixes every deviation to zero, giving full
    pooling — every stratum then shares `shared` exactly;
  - a [`RandomWalk`](@ref) correlates neighbouring strata, useful when the
    strata are ordered (e.g. adjacent age bands).

Both slots take a raw prior (a bare `Distribution`, or a latent/prior model),
sampled through [`as_turing_submodel`](@ref); a bare `Distribution` is
auto-wrapped in an [`Intercept`](@ref) (a constant path), the same PATH
convention used elsewhere (e.g. [`RandomWalk`](@ref)'s `ϵ_t`).

## Fields

  - `shared`: the path drawn once over the time axis.
  - `across`: the cross-stratum relationship generating the per-stratum
    offsets (or deviations, for an `across` that spans both axes).
  - `combine`: how `across` and `shared` are broadcast together (default `+`,
    a multiplicative effect on a log scale).

# Examples
```jldoctest Stratify; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Stratify, RandomWalk, Hierarchy
# A shared random walk in R_t-space with partially pooled per-stratum
# deviations; the strata count (3) arrives through the shape, not a field.
strat = Stratify(RandomWalk(), Hierarchy())
size(as_turing_model(strat, (3, 20))())
nothing
# output
```

## `StreamRequirement`

What a single observation stream requires of the data supplied for it.

## Fields

  - `name`: the stream's name, or `:y_t` for a model scoring a single series.
  - `n_required`: how long the supplied series should be along its own axis —
    time points, or reference days for a [`ReportTriangle`](@ref). This is the
    `n` the model was asked for.
  - `n_max`: the most this stream can score. It exceeds `n_required` only for a
    [`SplitObservations`](@ref) stream whose chain consumes a shorter lead-in than its
    neighbours: one series serves every stream, so it is long enough for the
    deepest, and a shallower stream is handed extra leading expected values it
    can score if earlier data happens to exist.
  - `n_scored`: how many of the expected values enter the likelihood. Equal to
    `n_max` except under an [`Aggregate`](@ref), which scores one value per
    reporting window and ignores the days between.
  - `lead_in`: the time points this stream's chain consumes (see
    [`observation_lead_in`](@ref)). Reported for explanation; it is already
    covered by the series [`as_turing_model`](@ref) builds.
  - `shape`: the shape the data takes — `:series` (one entry per time point) or
    `:triangle` (a reference-day × delay matrix).
  - `alignment`: `:right` when the stream right-aligns its data against its
    expected series, so a shorter series is scored at the end and the earlier
    expected values are unobserved; `:exact` when it does not
    ([`Aggregate`](@ref), [`ReportTriangle`](@ref)), so the lengths must match.
  - `fields`: the fields the scoring model reads when it needs more than the
    counts, e.g. `(:y, :N)` for [`BinomialError`](@ref); empty when a plain
    series is enough.
  - `n_supplied`: the length of the supplied series, or `nothing` when the
    requirements were asked for without data. It counts positions in the
    series, so one that is wholly `missing` reports its length rather than
    `nothing`.

## `SusceptibleDepletion`

Susceptible-depletion modifier for a [`Renewal`](@ref).

Scales the proposed incidence by the available susceptible fraction and depletes
the susceptible pool,

```math
I_t = \max\left(\frac{S_{t-1}}{N}, 10^{-6}\right) \, R_t \sum_{i=1}^{n-1} I_{t-i} g_i,
\qquad S_t = S_{t-1} - I_t,
```

with population size ``N`` = `pop_size` and ``S_0 = N``.
The fraction is floored because a large force of infection can take more than
the pool holds, leaving ``S`` negative for the rest of the run.
Adding it to a renewal gives a renewal process with a fixed population and
susceptible depletion, e.g. `Renewal(gen_int, SusceptibleDepletion(N))`.

`pop_size` is a scalar for one series, and a per-stratum vector for a
stratified renewal.
Each stratum then depletes its own pool.
A scalar given to a stratified renewal is shared by every stratum, so each
depletes a separate pool of the same size.

It samples nothing, and resolves to ComposableRecurrences'
`Depletion(N, Floor())`.

## Fields

  - `pop_size`: the population size, one value or one per stratum.

## `TransformLatentModel`

Apply a transformation function to the output of an inner latent model.

# Arguments

  - `model`: the inner latent model whose output is transformed.
  - `n`: the shape to generate — a length or an `(n_strata, n_time)` shape,
    whatever the inner model accepts.

# Examples
```jldoctest TransformLatentModel; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Intercept
trans = TransformLatentModel(Intercept(Normal(2, 0.2)), x -> exp.(x))
rand(as_turing_model(trans, 5))
nothing
# output
```

The `model` slot is a length-`n` PATH slot: a bare `Distribution` there is
auto-wrapped in an [`Intercept`](@ref), giving a constant inner path; a process,
an [`IID`](@ref), or a vector passes through. Use [`IID`](@ref) for `n`
independent draws. It is composed through [`as_turing_submodel`](@ref).

## Fields

  - `model`: the latent model to transform.
  - `transform`: the transformation function applied to the latent vector.

## `TransformObservationModel`

Apply a transformation function to the expected observations before passing them
to an inner observation model.

The expected observations `Y_t` are mapped through `transform` and the result is
passed to the inner `model`. The default `transform` applies a softplus
(`x -> log1pexp.(x)`), keeping the transformed expected observations positive.

# Arguments

  - `obs`: the [`TransformObservationModel`](@ref).
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest TransformObservationModel; output = false
using ComposableTuringIDModels
obs = TransformObservationModel(PoissonError(), x -> x .* 2)
mdl = as_turing_model(obs, missing, fill(10.0, 5))
rand(mdl)
nothing
# output
```

## Fields

  - `model`: the inner observation model the transformed expected observations are
    passed to.
  - `transform`: the transformation applied to the expected observations.

## `UncertainDelay`

A delay whose distribution's **parameters are prior slots**, so the reporting
delay is inferred rather than fixed.

`UncertainDelay(family, params; D, Δd)` describes a continuous delay distribution
`family(θ...)` whose positional parameters `θ` are drawn from the priors in
`params` (one prior per parameter). Each prior may be a bare `Distribution` (the
parameter is **constant** — uncertain but time-invariant) or a process (an
[`AbstractPriorModel`](@ref), e.g. a `RandomWalk`, so the parameter is
**time-varying**), through the same constant-vs-process seam every other component
uses. Each draw builds the right-truncated, discretised delay PMF
(the same `_discretised_pmf` path the fixed delay uses):

  - if every parameter is a `Distribution`, one time-invariant PMF is built and
    `as_turing_model(u::UncertainDelay)` returns it (drawing the parameters as one
    slot through the [`as_turing_submodel`](@ref) seam); and
  - if any parameter is a process, `as_turing_model(u::UncertainDelay, n)` builds
    one PMF **per time point** — each parameter is read at time `t` via
    [`at`](@ref) (a constant stays constant, a process path is indexed), so the
    delay, and its discretised PMF, varies with time. A time-varying delay needs a
    series length, so the no-`n` method raises an error.

The truncation horizon `D` is **required** and fixed: it holds the PMF length
constant across draws and across time points (only the parameters vary), which the
convolution relies on. `Δd` is the discretisation bin width.

## Constructor

  - `UncertainDelay(family, params; D, Δd = 1.0)` — `family` is a distribution
    constructor (e.g. `LogNormal`, `Gamma`) called as `family(θ...)`, and `params`
    is a vector or tuple of priors (a `Distribution` or a process), one per
    positional parameter of `family`.

## Fields

  - `params`: the priors for the delay distribution's positional parameters.
  - `family`: the distribution constructor built from the sampled parameters.
  - `D`: the fixed right-truncation horizon (keeps the PMF length constant).
  - `Δd`: the discretisation bin width.

# Examples

An uncertain (time-invariant) delay whose `LogNormal` parameters carry priors:

```jldoctest UncertainDelay; output = false
using ComposableTuringIDModels, Distributions
delay = UncertainDelay(
    LogNormal, [Normal(1.5, 0.4), truncated(Normal(0.4, 0.2), 0, Inf)]; D = 20.0)
obs = LatentDelay(NegativeBinomialError(), delay)
mdl = as_turing_model(obs, missing, fill(100.0, 40))
rand(mdl)
nothing
# output
```

A time-varying delay: the `LogNormal` meanlog is a `RandomWalk` (it drifts with
time) while the sdlog carries a constant prior:

```jldoctest UncertainDelay; output = false
using ComposableTuringIDModels: RandomWalk
tv = UncertainDelay(
    LogNormal, [RandomWalk(), truncated(Normal(0.4, 0.2), 0, Inf)]; D = 20.0)
tv_obs = LatentDelay(NegativeBinomialError(), tv)
as_turing_model(tv_obs, missing, fill(100.0, 40))().y_t
nothing
# output
```

## `across_shape`

The shape `Stratify` draws its `across` slot at.

The default method returns `n[1]`, the stratum count alone, so `across` draws
one value per stratum: a per-stratum offset, constant over time. An `across`
model that spans both axes (e.g. [`Replicate`](@ref)) overrides this method to
return the full shape `n`, so it draws a `(n_strata, n_time)` matrix instead —
a per-stratum deviation that varies over time. This is the extension point: a
new `across` model that needs a shape other than a bare stratum count adds a
method here.

# Arguments

  - `across`: the model in the `across` slot.
  - `n`: the `(n_strata, n_time)` shape the `Stratify` is being built at.

# Examples
```jldoctest across_shape; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: Hierarchy
ComposableTuringIDModels.across_shape(Hierarchy(), (3, 20))
nothing
# output
```

## `arima`

Build an ARIMA(p, d, q) latent process: an [`arma`](@ref) wrapped in a
`d`-fold [`DiffLatentModel`](@ref).

# Arguments

  - `ar_init`: prior(s) for the AR initial conditions.
  - `diff_init`: prior(s) for the differencing initial conditions (sets `d`).
  - `damp`: prior(s) for the AR damping coefficients.
  - `θ`: prior(s) for the MA coefficients.
  - `ϵ_t`: the innovation model (default [`HierarchicalNormal`](@ref)).

The differencing is the outer layer, so the ARMA parameters are namespaced
under `diff` (`diff.damp`, `diff.θ`, `diff.init`) and the bare `init` is the
differencing initial conditions. See [`DiffLatentModel`](@ref).

# Examples
```jldoctest arima; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: arima
model = arima()
rand(as_turing_model(model, 10))
nothing
# output
```

```jldoctest arima; output = false
using DynamicPPL: VarInfo
keys(VarInfo(as_turing_model(model, 10)))
nothing
# output
```

## `arma`

Build an ARMA(p, q) latent process: an [`AR`](@ref) whose innovation model is an
[`MA`](@ref).

# Arguments

  - `init`: prior(s) for the AR initial conditions.
  - `damp`: prior(s) for the AR damping coefficients.
  - `θ`: prior(s) for the MA coefficients.
  - `ϵ_t`: the innovation model (default [`HierarchicalNormal`](@ref)).

# Examples
```jldoctest arma; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: arma
model = arma(; θ = [truncated(Normal(0.0, 0.02), -1, 1)],
    damp = [truncated(Normal(0.0, 0.02), 0, 1)])
rand(as_turing_model(model, 10))
nothing
# output
```

## `as_turing_model`

Construct a `DynamicPPL.Model` from an `ComposableTuringIDModels` model component.

`as_turing_model` is the single generic entry point of the package. Every
concrete model struct implements exactly one

```julia
@model function as_turing_model(m::MyModel, args...; kwargs...)
    ...
end
```

method, and components are composed by sampling submodels of one another through
the [`as_turing_submodel`](@ref) seam:

```julia
z ~ as_turing_submodel(inner_model, n)
```

`as_turing_submodel` disables automatic variable prefixing by default so that
parameter names stay flat unless prefixing is explicitly requested
(`prefix = true`).

The fallback method below errors with a clear message when a struct does not yet
implement `as_turing_model`, which keeps the public surface honest.

# Arguments

  - `model`: an `ComposableTuringIDModels` model component (a subtype of
    [`AbstractComposableModel`](@ref)).
  - `args...`: positional arguments forwarded to the component's method, such as
    the series length `n` (latent models) or the expected/observed series
    (infection and observation models).
  - `kwargs...`: keyword arguments forwarded to the component's method.

# Examples

```jldoctest; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
turing_model = as_turing_model(RandomWalk(), 10)
rand(turing_model)
nothing
# output
```

A path model has no strata axis of its own; ask for one explicitly rather than
guessing whether a shared path was meant to be pooled across strata.

Every [`AbstractPriorModel`](@ref) speaks the length-`n` path contract
(`as_turing_model(m, n::Int)`).
This guard rejects a `Dims{2}` shape for any model that has not opted into a
strata axis, so a stratum-shaped call to a plain path model fails at the point
it is made rather than returning something silently wrong.
Wrap the model in a `Stratify` (or a `Replicate`) to give it one.

# Examples
```jldoctest ModelShape_guard; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
try
    as_turing_model(RandomWalk(), (3, 10))
catch e
    e
end
nothing
# output
```

Sample a raw prior `Distribution` as a **single scalar** RV.

Giving `as_turing_model` a `Distribution` method lets a **bare distribution** flow
through [`as_turing_submodel`](@ref) exactly like a full model, so a component's
parameter slot samples `θ ~ as_turing_submodel(model.slot, n)` uniformly whether
the slot holds a bare distribution or a process. A bare distribution draws ONE
scalar value (a constant, no length-`n` allocation) whatever shape it is asked
for — `n` is ignored, whether it is a length or an `(n_strata, n_time)` shape.
A component then reads a possibly-time-varying parameter per step with
[`at`](@ref), so the scalar stays constant while a process-valued slot
varies — this is the single seam behind [`AR`](@ref)'s optionally-time-varying
damping and the other per-step parameters.

For `n` **independent** draws (a white-noise process) use the explicit
[`IID`](@ref) component; for a **single shared** value broadcast to length `n` use
[`Intercept`](@ref); for **per-element** priors use a `Vector{<:Distribution}`.

# Arguments

  - `prior`: the prior distribution.
  - `n`: accepted for a uniform seam signature; ignored (the draw is scalar
    whatever shape is asked for).

# Examples
```jldoctest as_turing_model_distribution; output = false
using ComposableTuringIDModels, Distributions
as_turing_model(Normal(), 3)()   # a single scalar draw
nothing
# output
```

Sample a vector of prior `Distribution`s as a length-`n` prior submodel, one
independent draw per element.

The length is fixed by the vector, so `n` must match it. This is the explicit
way a prior slot asks for `n` independent draws with per-element priors (e.g. an
`AR`'s per-lag damping coefficients).

# Arguments

  - `prior`: the vector of prior distributions.
  - `n`: the required length (must equal `length(prior)`).

# Examples
```jldoctest as_turing_model_vector; output = false
using ComposableTuringIDModels, Distributions
as_turing_model([Normal(0, 1), Normal(5, 0.1)], 2)()
nothing
# output
```

Resolve a [`SusceptibleDepletion`](@ref) into the floored
ComposableRecurrences `Depletion` the recurrence applies.

# Arguments

  - `mod`: the [`SusceptibleDepletion`](@ref) modifier.
  - `n`: the renewal's [`ModelShape`](@ref).

Sample the importation rate ahead of the scan.

Draws the unconstrained rate slot through [`as_turing_submodel`](@ref) — a bare
`Distribution` giving one constant rate, a process giving a length-`n` path —
maps it onto the positive scale with the modifier's `transformation`, and
returns the ComposableRecurrences `Transform(+, ι)` the scan uses.
The map is broadcast, so a constant stays a scalar (no length-`n`
allocation), a path is read per time and a `strata × time` rate per stratum
and time.

# Arguments

  - `mod`: the [`ImportedCases`](@ref) modifier.
  - `n`: the length of the renewal series.

Sample the **non-centred** infection noise ahead of the scan.

Draws `n` standard normals through the [`IID`](@ref) seam and resolves the
overdispersion slot, returning the ComposableRecurrences modifier the recurrence
runs.
A fixed scalar `overdispersion` costs no parameter.
The draws are named `I_raw`, prefixed by the modifier's position in the renewal's
modifier tuple.

A `Dims{2}` shape wraps the [`IID`](@ref) seam in a [`Replicate`](@ref), giving
a `strata x time` block of standard normals, one per stratum per step, read via
`TimeVarying(PerStratum(...))`.
Each stratum therefore gets its own noise about its own expectation, in the same
way a [`Stratify`](@ref) or [`Replicate`](@ref) rate gives [`ImportedCases`](@ref)
one exogenous stream per stratum.
The draws are then named `I_raw.stratum<g>.ϵ_t` under the modifier's position,
following `Replicate`'s own naming.
A process-valued `overdispersion` still draws one path, so wrap it to vary that
across strata too.

The parameterisation is non-centred because a recurrence modifier is
deterministic. The sampled quantity is the standard normal ``\tilde I_t``, with
the location and scale applied against ``\iota_t`` inside the step.

!!! warning "Non-centred is the known-worse parameterisation here"
    When the observations inform the infections, which is the usual case for a
    renewal model, a non-centred latent path costs sampling efficiency.
    The cost shows up as maximum tree depth rather than as a wrong answer.
    [`StochasticRenewal`](@ref) draws the same noise centred and is what to
    reach for.
    Use this modifier when a non-centred draw is wanted, or for a stratified
    renewal, which the centred loop does not cover.

# Arguments

  - `mod`: the [`InfectionNoise`](@ref) specification.
  - `n`: the length of the renewal series.

# Examples
```jldoctest InfectionNoiseModifier; output = false
using ComposableTuringIDModels, Distributions, Random
using ComposableTuringIDModels: Renewal
r = Renewal(
    [0.2, 0.3, 0.5], InfectionNoise();
    rt = FixedIntercept(0.0), initialisation = Normal(log(500.0), 0.0)
)
as_turing_model(r, 8)(Xoshiro(1)).I_t
nothing
# output
```

Generate observations from an observation-error model.

Supports missing observations (`y_t === missing`, simulating predictively) and
observed and expected series of different lengths. The two are right-aligned,
so the last `min(length(y_t), length(Y_t))` entries of each are scored against
one another: a longer `y_t` has its head left unscored (the chain's lead-in),
and a longer `Y_t` has its head left unobserved (run-in the data does not
cover). Expected values are nudged by a tiny constant to avoid degenerate error
distributions.

A series with only *some* entries missing is fitted to the entries it has,
the absent ones being marginalised out as described under
[`MissingObservations`](@ref).

The error family supplies [`generate_observation_error_priors`](@ref) (sampled
as a submodel) and [`observation_error`](@ref) (the per-time-point distribution).

Returns the uniform `(; y_t, expected)` tuple: `y_t` is the observed (or
simulated) counts and `expected` is the pre-error series. Exposing `expected`
lets a [`SplitObservations`](@ref) thread one stream's expectation into another.

Sample a **constant-parameter** [`UncertainDelay`](@ref) over an axis,
returning the same pmf at every point.

Every parameter is a `Distribution` (uncertain but constant), so one pmf is
drawn — through the no-`n` method above — and copied across the axis. This is
what lets a stratified renewal's generation-interval slot take a fully
constant `UncertainDelay`: drawn at `n_strata`, every stratum gets the same
(uncertain) interval, with no new component. Give one of the parameters a
[`Hierarchy`](@ref) instead for a **partially pooled** per-stratum interval —
that makes the delay time-varying (see the method below) rather than needing
this one.

Sample a **time-varying** [`UncertainDelay`](@ref) as a length-`n` sequence of
delay pmfs.

Each parameter is drawn through the [`as_turing_submodel`](@ref) seam: a
`Distribution` parameter draws a scalar (constant across time), while a process
parameter (an [`AbstractPriorModel`](@ref)) draws a length-`n` path. The pmf at
time `t` is built from each parameter read at `t` via [`at`](@ref), so the delay
distribution — and its discretised pmf — varies with time. The fixed horizon `D`
keeps every pmf the same length.

Convenience 2-argument form: read the infection process's shape from the data.

`as_turing_model(model, y_t)` is `as_turing_model(model, y_t, shape)` with
`shape` read from `y_t` the same way [`IDProblem`](@ref) resolves it. The
observation model states what it can of its own stratum count (see
[`infection_strata`](@ref)), and the data is read only where the model leaves
that count open. A plain vector, a `strata x time` matrix, or a `NamedTuple` of
per-stream series gives the time length, and for stratified data the number of
infection strata the observation model consumes. Three age strata observed as
one hospitalisation stream is `SplitObservations(NegativeBinomialError(), [1.0 1.0 1.0])`,
and a `1 x T` data matrix then builds a 3-stratum infection process.

A scalar `missing` has no length to read, so simulating from the prior at a
chosen length is `as_turing_model(model, missing, n)`, or the two-argument form
over a blank series such as `Vector{Missing}(missing, n)`.

# Examples
```jldoctest IDModel_shape; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Stratify, RandomWalk, Hierarchy, IID
model = IDModel(
    DirectInfections(;
        Z = Stratify(RandomWalk(), Hierarchy(; across = IID(Normal(0, 0.5)))),
        initialisation = Normal(log(50), 0.2)),
    SplitObservations(PoissonError(), [1.0 1.0 1.0]))
# One observation stream, 12 time steps: the three infection strata come
# from the weight matrix, not from the data.
Ymiss = Matrix{Union{Missing, Float64}}(missing, 1, 12)
sim = as_turing_model(model, Ymiss)()
size(sim.I_t)
nothing
# output
```

Build the `DynamicPPL.Model` for an [`IDProblem`](@ref).

The problem holds the data, so `as_turing_model(problem)` is
`as_turing_model(problem.model, problem.data)`. There is no method taking data
alongside the problem. Fitting the same model to a different series is a
different problem, built with `Accessors`:

```julia
using Accessors
refit = @set problem.data = y_new
```

# Arguments

  - `problem`: the [`IDProblem`](@ref).

## `as_turing_submodel`

Compose a component as a Turing submodel: `to_submodel(as_turing_model(m,
args...), prefix)`.

This is the single public composition seam of the package. Every composition point
— a manipulator wrapping an inner model, an infection model owning its latent
process, a component sampling a vector/process-valued prior slot — threads its
sub-component through here, and third-party component authors use it as *the* way
to compose an `as_turing_model` inside their own `@model` body:

```julia
latent ~ as_turing_submodel(inner_model, n)
```

Because `as_turing_model` also has `Distribution` and
`Vector{<:Distribution}` methods, the same call composes a raw prior:

```julia
damp ~ as_turing_submodel(model.damp, p; prefix = true)   # a Distribution or a process
```

`prefix` defaults to `false` — the package standard, keeping the submodel's
variable names flat. Two kinds of call site pass `prefix = true`:

  - a **prior slot** (a component's `damp` / `init` / `θ` etc.), so the slot's
    left-hand name namespaces the whole prior submodel and a process-valued prior
    can never collide with the host's own variables;
  - the **deliberately-prefixing** components ([`PrefixLatentModel`](@ref),
    [`SplitObservations`](@ref)), which stream their children under an explicit name.

# Arguments

  - `m`: the component (or raw prior) to compose.
  - `args...`: positional arguments forwarded to `as_turing_model` (e.g. the
    series length `n`, or the observed/expected series for an observation model).

# Keyword Arguments

  - `prefix`: whether to prefix the submodel's variables with the tilde
    left-hand name (default `false`).

# Examples

Inside a component's `@model` body it is used on the right of a `~`:

```julia
latent ~ as_turing_submodel(inner_model, n)
damp ~ as_turing_submodel(model.damp, p; prefix = true)
```

It returns a Turing submodel; the underlying prior submodel returns a length-`n`
value:

```jldoctest as_turing_submodel; output = false
using ComposableTuringIDModels, Distributions
length(as_turing_model(Normal(), 4)())
nothing
# output
```

## `ascertainment_dayofweek`

Build an [`Ascertainment`](@ref) model for a day-of-week reporting effect.

The latent model is wrapped with [`broadcast_dayofweek`](@ref) so a 7-day effect
is broadcast across the expected-observation series, and combined multiplicatively
with the expected observations by default.

# Arguments

  - `model`: the underlying observation model.

# Keyword Arguments

  - `latent_model`: the latent model broadcast over the week (default
    [`HierarchicalNormal`](@ref)`()`).
  - `transform`: the function `(x, y)` combining expected observations with the
    broadcast effect (default `(x, y) -> x .* y`).
  - `latent_prefix`: the prefix applied to the latent model's variables (default
    `"DayofWeek"`).

# Examples
```jldoctest ascertainment_dayofweek; output = false
using ComposableTuringIDModels
obs = ascertainment_dayofweek(PoissonError())
mdl = as_turing_model(obs, missing, fill(10.0, 14))
rand(mdl)
nothing
# output
```

## `assert_prior_length`

Assert that a vector-of-`Distribution`s prior has exactly `k` elements.

Pairs with [`prior_order`](@ref): once a slot has fixed the order `k` (e.g.
from `damp`), a second per-lag/per-element slot given as a vector (e.g.
`init`) must match it. A single `Distribution` or a richer prior model
broadcasts to `k` and imposes no constraint, so it always passes.

# Arguments

  - `p`: the prior for the slot being checked. A vector of `Distribution`s is
    length-checked; anything else broadcasts and always passes.
  - `k`: the required number of elements, fixed earlier by another slot.
  - `what`: a short description of the slot, used in the assertion message.

# Examples
```jldoctest assert_prior_length; output = false
using ComposableTuringIDModels, Distributions
ComposableTuringIDModels.assert_prior_length([Normal(), Normal()], 2, :damp)
nothing
# output
```

## `at`

Read a possibly-time-varying parameter at step `t`.

A scalar (a constant parameter, drawn from a `Distribution` prior through the
single [`as_turing_submodel`](@ref) seam) is returned unchanged at every step; a
vector (a per-step path, drawn from a process prior) is indexed at `t`; a
matrix (a strata × time parameter) is indexed at column `t`. A component's
recursion writes `at(ρ, t) * …` so the *same* code serves a constant and a
time-varying (or strata-varying) parameter — the scalar branch is zero-cost
(no per-step allocation).

This is the read side of the widening seam a custom component uses to make any
per-step parameter optionally time-varying: draw the slot through
[`as_turing_submodel`](@ref), then read it per step with `at`. See [Time-varying
damping in an AR process](@ref tutorial-tvdamp) for the worked example.

# Examples
```jldoctest at; output = false
using ComposableTuringIDModels
(ComposableTuringIDModels.at(0.5, 3), ComposableTuringIDModels.at([0.1, 0.2, 0.3], 2))
nothing
# output
```

## `broadcast_dayofweek`

Build a [`BroadcastLatentModel`](@ref) for a day-of-week effect: a transformed
inner model repeated across a 7-day period.

# Arguments

  - `model`: the inner latent model.
  - `link`: link applied before broadcasting (default `x -> 7 * softmax(x)`,
    constraining the week effects to sum to 7).

# Examples
```jldoctest broadcast_dayofweek; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RandomWalk
broadcast_dayofweek(RandomWalk())
nothing
# output
```

## `broadcast_n`

Length of the inner series an [`AbstractBroadcastRule`](@ref) needs to produce a
length-`n` broadcasted series. Each rule implements its own method.

# Arguments

  - `rule`: the [`AbstractBroadcastRule`](@ref).
  - `n`: the length of the broadcasted output series.
  - `period`: the broadcast period.

# Examples
```jldoctest broadcast_n; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach, RepeatBlock
using ComposableTuringIDModels: broadcast_n
broadcast_n(RepeatEach(), 10, 7), broadcast_n(RepeatBlock(), 10, 7)
nothing
# output
```

## `broadcast_rule`

Expand an inner latent series to length `n` under an
[`AbstractBroadcastRule`](@ref). Each rule implements its own method.

# Arguments

  - `rule`: the [`AbstractBroadcastRule`](@ref).
  - `latent`: the inner latent series to expand.
  - `n`: the length of the broadcasted output series.
  - `period`: the broadcast period.

# Examples
```jldoctest broadcast_rule; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(RepeatEach(), [1, 2], 5, 2)
nothing
# output
```

## `broadcast_weekly`

Build a [`BroadcastLatentModel`](@ref) for a piecewise-constant weekly process.

# Arguments

  - `model`: the inner latent model.

# Examples
```jldoctest broadcast_weekly; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RandomWalk
broadcast_weekly(RandomWalk())
nothing
# output
```

## `broadcast_window`

Build a [`BroadcastLatentModel`](@ref) for an effect confined to an index window.

The result is a latent model that equals `model` on `window` and zero everywhere else, so summing it onto a base path with [`CombineLatentModels`](@ref) gives an effect that is active only over the window.

The `model` slot is a PATH slot, which is what lets one helper serve both a fixed and an estimated effect.
A bare `Distribution` is wrapped in an [`Intercept`](@ref), giving one estimated level held across the window.
A [`FixedIntercept`](@ref) gives a known constant.
A process gives an effect that varies within the window, generated over `length(window)` steps rather than over the whole series.

Windows touching either end of the series are ordinary cases here.

# Arguments

  - `model`: the latent model generating the effect inside the window.
  - `window`: the index window the effect applies on.

# Examples
```jldoctest broadcast_window; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk, IID
base = RandomWalk(; init = Normal(0, 0.1), ϵ_t = IID(Normal(0, 0.05)))
windowed = CombineLatentModels([base, broadcast_window(Normal(1, 0.2), 20:30)])
rand(as_turing_model(windowed, 40))
nothing
# output
```

## `data_fits`

Whether a dataset fits a model: a straight yes or no.

`true` when every observation supplied would be scored. A stream that
right-aligns its data (any of the per-time-point error families) is satisfied by
anything up to the number of expected values it is handed, because a shorter
series is scored at the end and the earlier expected values are simply
unobserved. More than that would leave the head of the data unscored, which is
`false`. An [`Aggregate`](@ref) and a [`ReportTriangle`](@ref) do not
right-align at all, so there the length has to match exactly.

Data that is not there to disagree — a `missing` stream, simulated at whatever
length the chain produces — fits by construction.

[`as_turing_model`](@ref) applies one further check this does not: a stream
short by *exactly* its chain's lead-in is the old meaning of `n`, where
the caller added the lead-in to the series length by hand, and is rejected
rather than fitted over a longer series than the caller means.

Takes a model and its data, or a report already built by
[`data_requirements`](@ref). When the answer is no, print the report to see
which stream is wrong and by how much.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).
  - `y_t`: the data.
  - `n`: the number of observations.

# Examples
```jldoctest data_fits; output = false
using ComposableTuringIDModels
obs = LatentDelay(PoissonError(), fill(1 / 10, 10))
data_fits(obs, fill(10, 30), 30), data_fits(obs, fill(10, 40), 30)
nothing
# output
```

## `data_requirements`

What a caller must supply to fit a model to `n` observations.

Returns a [`DataRequirements`](@ref): one [`StreamRequirement`](@ref) per
observation stream, naming the stream, the length its series must have, how many
of those entries are scored, the lead-in its chain consumes, and the shape the
data takes. Pass the data as well and each stream also reports how much was
supplied, which is what [`data_fits`](@ref) reads to answer whether a dataset
fits a model.

Printing it is the intended way to read it; the fields are there for a front end
that builds its own prompts from them.

## What each stream asks for

  - The **length** is `n` for every stream. [`as_turing_model`](@ref) builds the
    infection series long enough to cover the chain's lead-in, so `n` is the
    number of observations and nothing is dropped from the head.
  - **Scored** differs from the length only under an [`Aggregate`](@ref), which
    sums the expected series over reporting windows and scores one value per
    window: a daily series under weekly reporting is supplied in full and scored
    once a week.
  - The **shape** is a plain series unless the stream ends in a
    [`ReportTriangle`](@ref), which takes a reference-day × delay matrix and
    counts its requirement down the reference days.
  - **Fields** are named when the scoring model needs more than the counts:
    [`BinomialError`](@ref) reads `(y = successes, N = trials)`, so the stream is
    supplied as a `NamedTuple` rather than as a bare vector.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).
  - `y_t`: (optional) the data, to report what was supplied alongside what is
    required.
  - `n`: the number of observations (an `Int`, or the `(n_strata, n_time)` shape
    of a stratified model). An [`IDProblem`](@ref) already holds its data, so
    `data_requirements(problem)` needs neither.

# Examples
```jldoctest data_requirements; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
model = IDModel(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal()),
    SplitObservations((
        cases = LatentDelay(PoissonError(), fill(1 / 5, 5)),
        deaths = LatentDelay(NegativeBinomialError(), fill(1 / 20, 20)))))
data_requirements(model, 100)
nothing
# output
```

## `define_y_t`

Unpack the observed count series an observation-error model scores from the data
`y_t`, dispatching on the model type.

The default method covers every count family (Poisson, negative binomial) and the
Gaussian family: it accepts a plain observation vector, a `missing` (replaced by a
length-`Y_t` vector of `missing` for predictive simulation), a
[`MissingObservations`](@ref) carrier (rebuilt into a ragged
`Vector{Union{Missing,T}}`), or a `NamedTuple` carrying the counts in a `y`
field alongside any extra per-time-point data (a model that needs more than
the counts — e.g. [`BinomialError`](@ref), which also needs the number of
trials — reads those extra fields itself). This keeps the simple case
ergonomic (a plain vector just works) while letting a model opt into a richer
`NamedTuple` data contract.

# Arguments

  - `obs_model`: the observation-error model.
  - `y_t`: the observed data — a vector, `missing`, a `MissingObservations`
    carrier, or a `NamedTuple`.
  - `Y_t`: the expected-observation series (used to size a `missing` series).

# Examples
```jldoctest define_y_t; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: define_y_t
# A plain vector passes through; a NamedTuple's `y` field is unpacked.
define_y_t(PoissonError(), [1, 2, 3], fill(10.0, 3)),
define_y_t(PoissonError(), (y = [1, 2, 3],), fill(10.0, 3))
nothing
# output
```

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

## `equal_dimensions`

Partition `n` elements into `m` segments of as-equal-as-possible length.

Each segment gets `floor(n / m)`, and the `n mod m` leftover elements are handed
out one apiece to the leading segments. The segment lengths therefore always sum
to exactly `n` (differing by at most one), which is required by
[`ConcatLatentModels`](@ref)'s `sum(dims) == n` check. This is the
default `dimension_adaptor` for [`ConcatLatentModels`](@ref).

# Arguments

  - `n`: the total number of elements.
  - `m`: the number of segments.

# Examples
```jldoctest equal_dimensions; output = false
using ComposableTuringIDModels
ComposableTuringIDModels.equal_dimensions(10, 3)
nothing
# output
```

## `expected_Rt`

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

## `forecast`

Forecast observations over a future horizon from a fitted model.

Given a `model` fit to an observed series `y` of length ``T`` (yielding `chain`),
`forecast` predicts the observations for the next `horizon` time points
``t = T+1, \dots, T+h`` out of sample. Each posterior draw is carried forward:
the fitted parameters and the in-sample latent path are held fixed while the
latent process is extended over the horizon by drawing its future innovations
from the prior, so the returned forecast propagates both parameter and latent
uncertainty.

`y` extends along the TIME axis: a plain vector of length ``T`` (the
single-series case), a `strata x T` matrix (extended by `horizon` further
columns), or a `NamedTuple` of per-stream series (each stream extended in
turn). The strata count, when there is one, is read from the observation model
and `y` exactly as [`as_turing_model`](@ref) reads it at build time.

This works because the package's latent processes are non-centred: a
[`RandomWalk`](@ref), [`AR`](@ref) or [`MA`](@ref) accumulates an i.i.d. sequence
of standard innovations, so the future innovations are independent prior draws
that continue — rather than overwrite — the fitted trajectory. `forecast` extends
each draw's innovation stream to the horizon length with fresh prior draws and
then calls [`predict`](https://turinglang.org/) on the model rebuilt at length
``T + h``.

The observations are drawn rather than inferred. Nothing about `y_t` is a
parameter of the fitted model, so the horizon cannot be read out of the
posterior; it is *generated* from it, by replaying each draw through the model
at length ``T + h`` and sampling the observation error at the expected values
that replay produces. This is the same step a Stan `generated quantities` block
performs, and the same one [`predict`](https://turinglang.org/) on a
fully-missing series performs in-sample.

The result is a chain of the same shape as the input holding the predicted
observations, indexable per time point as `y_t[T+1] … y_t[T+h]`. The in-sample
points are generated too, so the same chain carries the in-sample posterior
predictive; the fitted latent path is unchanged either way, because `y_t` never
feeds back into it. Pass the chain to `DynamicPPL.returned` to recover the
extended latent trajectories per draw.

The extension is exact for the package's non-centred processes because their
future innovations are independent of the fitted history. A latent whose *stored*
stream is itself jointly correlated across time (e.g. an exact-GP `MvNormal`)
would instead need its tail drawn conditional on the history; `forecast` detects
that generically and errors rather than returning a mis-calibrated forecast.

# Arguments

  - `model`: the fitted [`IDModel`](@ref) (or an [`IDProblem`](@ref)).
  - `y`: the observed series the model was fit to (length ``T``).
  - `chain`: the posterior samples from fitting `model` to `y`.
  - `horizon`: the number of future time points ``h`` to forecast.

# Keyword arguments

  - `rng`: random number generator for the future innovations and the predictive
    draws.
  - `future`: the values over the horizon of any data field that is not a count.
    A [`BinomialError`](@ref) reads `(y = successes, N = trials)`, and future
    trial counts are data the model cannot invent, so
    `future = (N = trials_over_the_horizon,)` supplies them.
    A [`SplitObservations`](@ref) of such streams is keyed by stream and then by field.

# Examples
```jldoctest forecast; output = false
using ComposableTuringIDModels, Distributions, Turing, Random
using ComposableTuringIDModels: RandomWalk
using ComposableTuringIDModels: forecast
Random.seed!(1)
model = IDModel(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal(1.0, 0.5)),
    PoissonError())
y = fill(5, 15)
chain = sample(as_turing_model(model, y, length(y)), Prior(), 40;
    progress = false)
fc = forecast(model, y, chain, 7)
size(fc)
nothing
# output
```

Forecast from a fitted [`IDProblem`](@ref); see [`forecast`](@ref) for the model
method. The problem holds the series it was fitted to, so only the chain and the
horizon are needed.

## `generate_observation_error_priors`

Generate the priors required by an observation-error model. Returns a named
tuple consumed by [`observation_error`](@ref). The default is an empty tuple.

# Arguments

  - `obs_model`: the observation-error model whose priors are generated.
  - `y_t`: the observed series (or `missing` when simulating predictively).
  - `Y_t`: the expected-observation series.

# Examples
```jldoctest generate_observation_error_priors; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: generate_observation_error_priors
m = generate_observation_error_priors(NegativeBinomialError(), missing, fill(10.0, 5))
rand(m)
nothing
# output
```

## `gravity`

Build a gravity coupling operator from populations and distances.

```math
K_{gh} \propto \frac{n_g^{\alpha} n_h^{\beta}}{d_{gh}^{\gamma}},
\qquad g \neq h, \qquad K_{gg} \propto \text{within},
\qquad \textstyle\sum_h K_{gh} = 1.
```

Off-diagonal entry ``K_{gh}`` is the share of stratum `g`'s force of infection
that comes from stratum `h`; the diagonal is the share from itself. `within`
sets the self-weight relative to a typical pairwise term, so the default of
`1.0` makes a stratum's own history count about as much as a neighbour's.

Populations are taken in units of their mean and each row is normalised to sum
to one. Both are required rather than optional: the renewal computes
``R_g \sum_h K_{gh} \Lambda_h``, so any overall scale on `K` is
indistinguishable from scaling ``R_t``. Normalising leaves `K` carrying only
where a stratum's force comes from and ``R_t`` carrying its size. `pop` can
therefore be raw counts.

``\alpha`` is identifiable through the split between the diagonal and the
off-diagonals, so it needs `within` to be non-zero. At `within = 0` a common
row factor divides out and ``\alpha`` cancels.

# Arguments

  - `pop`: the population of each stratum, in any units.
  - `dist`: the `strata × strata` distance matrix. Only its off-diagonal
    entries are read.

# Keyword Arguments

  - `α`: the exponent on the destination population (default `1.0`).
  - `β`: the exponent on the origin population (default `1.0`).
  - `γ`: the exponent on distance (default `2.0`).
  - `within`: the own-stratum weight, relative to a typical pairwise term
    (default `1.0`).

# Examples
```jldoctest gravity; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: gravity
pop = [1.0e6, 2.0e5]
dist = [0.0 50.0; 50.0 0.0]
gravity(pop, dist; α = 0.0, β = 1.0, γ = 2.0)
nothing
# output
```

## `implements_infection_interface`

Check that `model` satisfies the [`AbstractInfectionModel`](@ref) interface: it is
an infection model and `as_turing_model(model, n)` returns a `DynamicPPL.Model`.

The infection model owns its latent process internally, so the construction check
passes only a series length `n` (no external latent path).

# Arguments

  - `model`: the component to check.

# Keyword Arguments

  - `n`: the shape argument used for the construction check (default `10`).
    An `Int` draws a length-`n` path.
    A `Dims{2}` (`n_strata, n_time`) draws a `strata x time` matrix.
    Pass the matching value for a component that needs a strata axis.

# Examples
```jldoctest; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
using ComposableTuringIDModels: implements_infection_interface
implements_infection_interface(
    DirectInfections(; Z = RandomWalk(), initialisation = Normal()))
nothing
# output
```

## `implements_observation_interface`

Check that `model` satisfies the [`AbstractObservationModel`](@ref) interface: it
is an observation model and `as_turing_model(model, y_t, Y_t)` returns a
`DynamicPPL.Model`.

# Arguments

  - `model`: the component to check.

# Keyword Arguments

  - `y_t`: the observed series for the construction check (default `missing`,
    i.e. predictive simulation).
  - `Y_t`: the expected-observation series (default `fill(10.0, 10)`).

# Examples
```jldoctest; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: implements_observation_interface
implements_observation_interface(PoissonError())
nothing
# output
```

## `implements_prior_interface`

Check that `model` satisfies the [`AbstractPriorModel`](@ref) interface: it is a
prior model and `as_turing_model(model, n)` returns a `DynamicPPL.Model`.

Every [`AbstractPriorModel`](@ref) is also an `AbstractPriorModel`, so this holds
for latent models (a latent process used directly as a prior) as well as for any
bespoke prior submodel. A bare `Distribution` is not a prior model (it composes
through [`as_turing_submodel`](@ref) instead), so this returns `false` for one.

# Arguments

  - `model`: the component to check.

# Keyword Arguments

  - `n`: the prior length used for the construction check (default `10`).

# Examples
```jldoctest; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RandomWalk
using ComposableTuringIDModels: implements_prior_interface
implements_prior_interface(RandomWalk())
nothing
# output
```

## `infection_strata`

The number of infection strata an observation model consumes.

The seam an observation model uses to say how many infection strata it
consumes, given the number of observation streams in the data. The default
passes the observation stream count straight through (a one-to-one mapping).
[`SplitObservations`](@ref) with a weight `map` overrides it with the map's column count,
so a many-to-one or many-to-many mapping can build the right-shaped infection
process from the data alone.

# Arguments

  - `obs`: the observation model.
  - `n_obs_strata`: the number of observation streams in the data.

# Examples
```jldoctest infection_strata; output = false
using ComposableTuringIDModels
ComposableTuringIDModels.infection_strata(
    SplitObservations(PoissonError(), [1.0 1.0 1.0]), 1)
nothing
# output
```

## `is_noise`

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

## `kernel_matrix`

Gram matrix of `kernel` with length scale `ℓ` over the inputs `x`, with unit
marginal variance.

# Arguments

  - `kernel`: a [`Kernel`](@ref), such as `Matern32Kernel()`.
  - `x`: the input locations, a vector of reals.
  - `ℓ`: the length scale.

# Examples

```jldoctest kernel_matrix; output = false
using ComposableTuringIDModels: kernel_matrix, SqExponentialKernel
K = kernel_matrix(SqExponentialKernel(), [0.0, 0.5, 1.0], 0.7)
size(K)
# output
(3, 3)
```

## `observation_components`

Every component of an observation chain, outermost first.

Returns a `Vector` holding `model` itself, then the models it wraps, depth first
and in order — so a nesting of modifiers comes back in the order the expected
series passes through them, and a [`SplitObservations`](@ref) is followed by each of its
streams in turn.

This is what replaces reaching into a chain by field path. Locating a component
is a `filter` over the walk:

```julia
delays = filter(x -> x isa LatentDelay, observation_components(obs))
```

and a quantity accumulated over a chain is a `sum` over it. A quantity that does
*not* simply accumulate reads the branching structure through
[`wrapped_models`](@ref) instead: a [`SplitObservations`](@ref)'s streams run in parallel off
one expected series, so what each consumes is a property of the stream rather
than of the chain as a whole.

## Arguments

  - `model`: an observation model, or an [`IDModel`](@ref) (whose observation
    chain is walked).

# Examples
```jldoctest observation_components; output = false
using ComposableTuringIDModels, Distributions
obs = LatentDelay(Ascertainment(PoissonError(), FixedIntercept(log(0.1))),
    [0.5, 0.3, 0.2])
ComposableTuringIDModels.observation_components(obs)
nothing
# output
```

## `observation_error`

The per-time-point observation-error distribution given an expected value and
the sampled priors. Each error family implements its own method.

# Arguments

  - `obs_model`: the observation-error model.
  - `Y_t`: the expected observation at a single time point.
  - additional positional arguments: any sampled priors produced by
    [`generate_observation_error_priors`](@ref) for the family (e.g. the squared
    cluster factor for [`NegativeBinomialError`](@ref)).

# Examples
```jldoctest observation_error; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: observation_error
observation_error(PoissonError(), 10.0)
nothing
# output
```

## `observation_lead_in`

The number of leading time points an observation model consumes before it scores
anything — the chain's **lead-in**.

Each [`LatentDelay`](@ref) convolves the expected series with a delay PMF and
returns a series shorter by `length(pmf) - 1`, because the head of a convolution
is only partially observed. The lead-in is what those delays cost, summed down
the chain.

[`as_turing_model`](@ref) adds it to the series it builds, so `n` is the number
of observations and a caller never does this arithmetic. Reading it back is for
saying *why* a model runs its infection process over more time points than the
data covers:

```julia
mdl = as_turing_model(model, y, length(y))   # infections run for
                                             # length(y) + observation_lead_in(model)
```

The walk is structural, over [`wrapped_models`](@ref): a modifier that preserves
the series length ([`Ascertainment`](@ref), [`RightTruncate`](@ref),
[`TransformObservationModel`](@ref), [`ReportTriangle`](@ref),
[`PrefixObservationModel`](@ref), [`RecordExpectedObs`](@ref)) passes its inner
model's lead-in through unchanged.

## SplitObservations streams

[`SplitObservations`](@ref) runs its streams in parallel off one expected series, so their
lead-ins do not add up. Streams that consume the same amount report that shared
lead-in as a single number. Streams that consume different amounts (a short
infection→report delay beside a long infection→death one) have no single answer,
so the lead-in comes back as a `NamedTuple` keyed by stream. The series is then
built to cover the deepest of them.

## Aggregations

A lead-in is counted on the axis the delay sits on, and an [`Aggregate`](@ref)
moves that axis onto reporting windows. A delay nested *inside* an aggregation
therefore consumes windows, which are taken from the series the aggregation was
already given, so it reports `0`: the infection series does not lengthen, and
what the delay costs is scored windows rather than time points. A delay applied
*outside* an aggregation sits on the time axis and lengthens the series as
usual.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).

# Examples
```jldoctest observation_lead_in; output = false
using ComposableTuringIDModels, Distributions
obs = LatentDelay(LatentDelay(PoissonError(), fill(1 / 15, 15)), fill(1 / 30, 30))
observation_lead_in(obs)
nothing
# output
```

Streams with different delays report one lead-in each:

```jldoctest observation_lead_in; output = false
streams = SplitObservations((
    cases = LatentDelay(PoissonError(), fill(1 / 5, 5)),
    deaths = LatentDelay(PoissonError(), fill(1 / 20, 20))))
observation_lead_in(streams)
nothing
# output
```

## `observation_streams`

The number of observation streams a data value holds for a model, or `nothing`
when it holds a single series.

The seam a component uses to say how its data is laid out. The count is what
stratifies the infection process an [`IDProblem`](@ref) builds, mapped through
[`infection_strata`](@ref).

The default reads a stream axis off the value itself. A matrix is a panel with
one row per stream, a `NamedTuple` is one entry per stream, and anything else is
one series. A component whose data means something else says so with a method of
its own. [`ReportTriangle`](@ref) has one, because its matrix is reference days
by reporting delay and names no streams. An error family counts the axis of the
`y` field [`define_y_t`](@ref) unpacks, so a [`BinomialError`](@ref)'s `(y, N)`
is one stream and a trials covariate rather than two streams.

Returning `nothing` rather than `1` is deliberate. A single series and a one-row
panel build different infection processes and name their variables differently,
so a value with no stream axis leaves the shape a plain length.

## Arguments

  - `model`: an observation model, an [`IDModel`](@ref) or an [`IDProblem`](@ref).
  - `y_t`: the data supplied for it.

# Examples
```jldoctest observation_streams; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: observation_streams
observation_streams(PoissonError(), fill(5.0, 2, 10))
nothing
# output
```

A reporting triangle's rows are reference days, so it names no streams:

```jldoctest observation_streams; output = false
obs = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
observation_streams(obs, [10 5 2; 12 6 3])
nothing
# output
```

## `pairwise_gen_int`

Fold per-pair generation intervals into a coupling operator.

Returns the `strata × strata × lags` array a [`Renewal`](@ref)'s `mixing` takes,
with entry `[g, h, i]` equal to `K[g, h] * G[g, h, i]`: the weight stratum `h`
puts on stratum `g` at lag `i`. A between-stratum transmission can therefore
carry a longer effective interval than a within-stratum one, which a single
shared interval cannot express.

Lags are indexed forwards, so `[:, :, 1]` is lag 1.

# Arguments

  - `K`: the `strata × strata` coupling weights.
  - `G`: the per-pair generation intervals, either a `strata × strata × lags`
    array whose `[g, h, :]` is the interval from `h` to `g`, or a single vector
    used for every pair.

# Examples
```jldoctest pairwise_gen_int; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: pairwise_gen_int
K = [0.9 0.1; 0.05 0.95]
size(pairwise_gen_int(K, [0.2, 0.3, 0.5]))
nothing
# output
```

## `path_prior`

Widen a raw prior into a well-defined length-`n` PATH prior.

A bare `Distribution` given to a length-`n` PATH slot (an innovation, or a
latent process such as [`Hierarchy`](@ref)'s `across`) is wrapped in an
[`Intercept`](@ref) so it is a **constant path** (one shared draw broadcast to
length `n`), not a scalar. A process, an explicit [`IID`](@ref)/`Intercept`,
or a vector passes through unchanged.

A component author writing a new PATH-slot constructor calls this on the raw
argument, exactly as [`AR`](@ref), [`MA`](@ref) and [`Hierarchy`](@ref) do for
their innovation/across slots. **Per-step PARAMETER slots** (`damp`, `θ`,
`std`, …) keep the bare `Distribution` — a scalar constant — and must **not**
use this; use [`IID`](@ref) for `n` independent draws instead.

# Examples
```jldoctest path_prior; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Intercept
ComposableTuringIDModels.path_prior(Normal()) isa Intercept
nothing
# output
```

## `prior_order`

The order (`p`/`q`/`d`) implied by a prior slot.

A vector of `Distribution`s fixes the order to the vector length (one
independent per-lag/per-element prior); a single `Distribution` or a richer
prior model (an [`AbstractPriorModel`](@ref)) defaults to order 1. This is
how [`AR`](@ref) and [`MA`](@ref) infer their order from `damp`/`θ` without a
separate order argument; a component author defining a similar per-lag slot
uses it the same way.

# Examples
```jldoctest prior_order; output = false
using ComposableTuringIDModels, Distributions
(ComposableTuringIDModels.prior_order(Normal()),
    ComposableTuringIDModels.prior_order([Normal(), Normal()]))
nothing
# output
```

## `r_to_R`

Reproduction number implied by an exponential growth rate `r` and discrete
generation interval `w`: ``1 / \sum_i w_i e^{-r i}``.

# Arguments

  - `r`: the exponential growth rate.
  - `w`: the discrete generation interval weights.

# Examples
```jldoctest r_to_R; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: r_to_R
r_to_R(0.1, [0.2, 0.3, 0.5])
nothing
# output
```

## `renewal_recurrence`

Build the ComposableRecurrences `Recurrence` for a renewal process from a
generation interval, a resolved coupling and a tuple of resolved modifiers.

A vector `gen_int` is shared across strata, a `strata × lags` matrix gives one
interval per stratum, and a `strata × strata × lags` coupling supplies one
generation interval per ordered pair of strata (see [`pairwise_gen_int`](@ref)).

# Arguments

  - `gen_int`: discrete generation interval vector or `strata × lags` matrix.
  - `coupling`: resolved coupling operator (e.g. `I`, a matrix, or a 3-D array).
  - `modifiers`: tuple of resolved ComposableRecurrences modifiers.

# Examples
```jldoctest renewal_recurrence; output = false
using ComposableTuringIDModels, LinearAlgebra
rec = ComposableTuringIDModels.renewal_recurrence([0.2, 0.3, 0.5], I, ())
rec([1.5, 1.2, 1.0]; history = [10.0, 12.0, 15.0])
nothing
# output
```

## `resolve_coupling`

Resolve a renewal's `mixing` slot into the coupling passed to
[`renewal_recurrence`](@ref).

A fixed coupling (such as `I`, a matrix, or a ComposableRecurrences coupling)
samples nothing and is returned unchanged.
An [`AbstractMixingModel`](@ref) is drawn as a submodel prefixed with `mixing`.

# Arguments

  - `mixing`: a fixed coupling or an [`AbstractMixingModel`](@ref).
  - `n`: the renewal's [`ModelShape`](@ref).

# Examples
```jldoctest resolve_coupling; output = false
using ComposableTuringIDModels, LinearAlgebra
ComposableTuringIDModels.resolve_coupling(I, 10)()
nothing
# output
```

## `resolve_modifiers`

Resolve a tuple of renewal modifiers into a tuple of ComposableRecurrences
modifiers before the scan.

Each modifier carrying priors is drawn in order as a submodel prefixed by its
position (`modifier_1`, `modifier_2`, ...).
Modifiers that draw nothing resolve without adding a submodel level.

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

## `rewrap`

Rebuild a component around new wrapped models, returning a new component.

The inverse of [`wrapped_models`](@ref): `rewrap(model, wrapped_models(model))`
reproduces `model`, and passing different models in puts the same wrapper back
around them. Everything else the component holds — a delay PMF, an ascertainment
prior, a [`SplitObservations`](@ref)'s stream names and weight map — is carried across
unchanged.

Updating a whole chain is this plus [`wrapped_models`](@ref), via
[`swap`](@ref).

## The contract for a new modifier

The default replaces the component's observation-model fields, in declaration
order, with `models` and rebuilds through `ConstructionBase.constructorof`. A
component that holds what it wraps somewhere the field walk cannot see it (a
[`SplitObservations`](@ref)'s `NamedTuple` of streams) must define its own `rewrap`,
alongside its [`wrapped_models`](@ref).

A component that transforms or derives a field at construction needs no `rewrap`
method either, and no `ConstructionBase.constructorof`. It needs the derivation
to be **idempotent**, and to run in the constructor taking the fields in
declaration order, which is the one a rebuild calls. The rebuild then
re-derives, idempotence makes it a fixed point, and the same constructor gives
`Accessors.@set` the component the derivation implies.
[`Ascertainment`](@ref) prefixes its prior that way, [`Aggregate`](@ref) derives
its presence mask, and [`Renewal`](@ref) bakes its accumulation step.

## Arguments

  - `model`: the component to rebuild.
  - `models`: a `Tuple` of replacements, one per entry of
    `wrapped_models(model)`, in the same order.

# Examples
```jldoctest rewrap; output = false
using ComposableTuringIDModels
obs = LatentDelay(PoissonError(), [0.5, 0.3, 0.2])
ComposableTuringIDModels.rewrap(obs, (NegativeBinomialError(),))
nothing
# output
```

## `spectral_density`

Spectral density ``S(\omega)`` of a [`HilbertSpaceGP`](@ref) covariance `kernel` at
frequency `ω`, for marginal standard deviation `σ` and length scale `ℓ`.

The kernels are the package's own types. A kernel enters the Hilbert-space approximation only through this spectral
density — the Fourier transform of the stationary covariance — so switching kernel
just reweights the shared basis by ``\sqrt{S(\sqrt{\lambda_j})}``. Adding a new
kernel means adding a `spectral_density` method; nothing else changes.

`ω` may be a scalar or a vector (the call broadcasts). The one-dimensional
squared-exponential, Matérn-3/2 and Matérn-5/2 spectral densities are
[riutortmayol2023practical](@citep)

```math
S_{\mathrm{SE}}(\omega) = \sigma^2 \sqrt{2\pi}\, \ell \,
    \exp\!\Big(-\tfrac{1}{2}\ell^2\omega^2\Big), \qquad
S_{3/2}(\omega) = \sigma^2 \frac{4\nu_\ell^3}{(\nu_\ell^2 + \omega^2)^2}, \qquad
S_{5/2}(\omega) = \sigma^2 \frac{16}{3}\frac{\nu_\ell^5}{(\nu_\ell^2 + \omega^2)^3},
```

with ``\nu_\ell = \sqrt{2p+1}/\ell`` for Matérn order ``p``. The
squared-exponential (`SqExponentialKernel`) gives infinitely differentiable, very
smooth paths; `Matern32Kernel` (once-differentiable) and `Matern52Kernel`
(twice-differentiable) give progressively rougher ones — the three choices most
often used for a smooth epidemiological latent process.
[`HilbertSpaceGP`](@ref) weights each basis function by ``\sqrt{S(\sqrt{\lambda_j})}``.

Requires ``\ell > 0`` and ``\sigma \ge 0``. Both are asserted rather than
allowed through: at ``\ell = 0`` the Matérn densities are ``\infty/\infty`` and
return `NaN`, which would silently propagate into the basis weights. A new
method should assert the same.

# Examples
```jldoctest spectral_density; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: spectral_density, SqExponentialKernel
spectral_density(SqExponentialKernel(), [0.0, 1.0, 2.0], 1.0, 0.8)
nothing
# output
```

## `standardised_index`

Standardise the integer index ``1:n`` to zero mean and unit standard deviation.

This is the input grid both [`HilbertSpaceGP`](@ref) and [`ExactGP`](@ref) hand
to their covariance kernel, so a given length scale ``\ell`` means the same
thing for both. It also makes ``\ell`` scale-free: the half-range approaches
``\sqrt 3`` as ``n`` grows rather than scaling like ``(n-1)/2``, so a short
``\ell`` stays representable by a fixed number of basis functions ``m``
regardless of series length.

It is public so that a comparison against another Gaussian-process
implementation — an [AbstractGPs.jl](https://juliagaussianprocesses.github.io/AbstractGPs.jl/)
`GP`, say — can be built on the same coordinates rather than on a
reimplementation of this formula. Requires `n > 1`, since the standard deviation
of a single point is zero.

# Arguments

  - `n`: the series length.

# Examples
```jldoctest standardised_index; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: standardised_index
standardised_index(5)
nothing
# output
```

## `swap`

Rebuild every component of a given type in an observation chain.

`swap(f, obs)` applies `f` to the whole chain and to every observation model it
wraps, outermost first, with each component rebuilt by [`rewrap`](@ref) around
its own replacements. `f` returns the replacement for the component it is
given, so a type-keyed swap is a `filter`-like one-liner:

```julia
swap(x -> x isa PoissonError ? NegativeBinomialError() : x, obs)
```

Everything a wrapper holds beyond its inner model — a delay PMF, an
ascertainment prior, a [`SplitObservations`](@ref)'s stream names and weight map — is the
`rewrap` contract's to carry across, so it survives the swap. The original
chain is left untouched.

To target a *single* component rather than every one of a type, address it by
position through [`wrapped_models`](@ref) and [`rewrap`](@ref) directly:

```julia
# Replace only the first component an error model wraps.
wrapped = ComposableTuringIDModels.wrapped_models(obs)
inner = rewrap(obs, (NegativeBinomialError(), Base.tail(wrapped)...))
```

## Arguments

  - `f`: a callable mapping an observation model to its replacement, applied to
    the chain and to each component it wraps.
  - `model`: an observation model (or an [`IDModel`](@ref), whose
    observation chain is traversed).

# Examples
```jldoctest swap; output = false
using ComposableTuringIDModels
obs = LatentDelay(
    SplitObservations((cases = PoissonError(), deaths = PoissonError())),
    [0.5, 0.3, 0.2])
ComposableTuringIDModels.swap(
    x -> x isa PoissonError ? NegativeBinomialError() : x, obs)
nothing
# output
```

## `with_expected_infections`

The infection model `model`, rebuilt to return its noise-free expectation as
`exp_I_t` alongside its usual output.

The seam [`RecordExpectedInfections`](@ref) reads through. An infection model
implements a method here when it has a noise layer, so that the expectation is
the value entering that layer rather than the drawn series. The default method
returns the committed `I_t`, which is the honest answer for a model that draws
no infections. A [`DirectInfections`](@ref) path, or a [`Renewal`](@ref) with
no [`is_noise`](@ref) modifier, is its own expectation.

# Arguments

  - `model`: the infection model.
  - `n`: the shape to generate, as [`as_turing_model`](@ref) takes it.

# Examples
```jldoctest with_expected_infections; output = false
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: RandomWalk
inf = DirectInfections(; Z = RandomWalk(), initialisation = Normal())
out = ComposableTuringIDModels.with_expected_infections(inf, 5)()
out.exp_I_t == out.I_t
nothing
# output
```

## `wrapped_models`

The observation models a component wraps directly, as a `Tuple`.

This is the seam an observation chain is traversed through. A component that
consumes the expected series itself — any [`AbstractObservationErrorModel`](@ref)
— wraps nothing and returns `()`. A modifier wraps one model and returns it in a
one-element tuple. A [`SplitObservations`](@ref) branches rather than nests, so it returns
every stream at once, in stream order.

## The contract for a new modifier

The default reads the fields of the component that are themselves
`AbstractObservationModel`s, in declaration order, so a modifier holding its
inner model in a plainly typed field needs no method of its own — whatever the
field is called ([`ReportTriangle`](@ref) calls it `error_model`, everything else
`model`).

A component that holds what it wraps inside a container (a `NamedTuple`, a
vector) **must** define its own `wrapped_models`, and a matching
[`rewrap`](@ref). The field's declared type does not matter: the walk tests the
value it finds, so a loosely typed field holding a model directly is read like
any other.
Without one the walk reports it as wrapping nothing, and a traversal reads a
shorter chain than the model actually has.

## Arguments

  - `model`: an observation model.

# Examples
```jldoctest wrapped_models; output = false
using ComposableTuringIDModels
obs = LatentDelay(PoissonError(), [0.5, 0.3, 0.2])
ComposableTuringIDModels.wrapped_models(obs)
nothing
# output
```
