# Composable design

`ComposableTuringIDModels` treats an epidemiological model as a composition of independent parts. A full model has two top-level parts.
- An **infection model** generates unobserved infections $I_t$. It _owns_ a **latent model** internally, an unobserved process $Z_t$ such as a log reproduction number or growth rate, which it maps to $I_t$.

- An **observation model** maps infections to the observed data $y_t$.

A **latent model** describes an unobserved process $Z_t$ over time. It is not a mandatory top-level component. The latent is not always the estimand, so it is folded into the infection model that consumes it. You choose an infection model and hand it whatever latent process you want to drive it. Only the [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) model then carries a generation interval.

Every part is a plain struct that implements a single method of the generic constructor [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model). There is no deep type hierarchy. A part is identified by the method it implements, not by its place in a tree.

## One constructor, composed by submodels

`as_turing_model(component, args...)` returns a `DynamicPPL.Model`. A component that contains another component builds the inner model and samples it as a submodel.

```julia
z ~ as_turing_submodel(inner_model, n)
```

`as_turing_submodel` disables automatic variable prefixing by default, so parameter names stay flat. Pass `prefix = true` to namespace a slot.

Every component speaks the same `as_turing_model` protocol, so components nest freely. A [`LatentSeries`](/lib/public#ComposableTuringIDModels.LatentSeries) of an ARIMA can take its innovations from a [`HierarchicalNormal`](/lib/public#ComposableTuringIDModels.HierarchicalNormal), and that whole latent process can be folded into a [`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) model observed with a [`NegativeBinomialError`](/lib/public#ComposableTuringIDModels.NegativeBinomialError).

## Parameter names, and prefixing where they clash

A component names its own parameters for what they are rather than for which component owns them. An initial value is `init`, an autoregressive coefficient is `φ`, a marginal standard deviation is `σ`. Names stay short because a component knows nothing about what it will be composed with, and a self-describing name would be wrong as soon as the same component appeared twice.

The cost is that two components can want the same name. A Gaussian process draws a marginal standard deviation `σ`, and so does [`NormalError`](/lib/public#ComposableTuringIDModels.NormalError). Composed bare, both reach the top level of the same model and land on one variable.

```julia
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal
using DynamicPPL: DebugUtils, VarInfo

renewal(rt) = Renewal(;
    generation_time = [0.3, 0.4, 0.3], rt = rt, initialisation = Normal())
gp = HilbertSpaceGP(; length_scale = truncated(Normal(0, 7); lower = 1))
bare = as_turing_model(
    IDModel(renewal(gp), NormalError()), fill(10.0, 20), 20)
keys(VarInfo(bare))
```

```ansi
4-element Vector{AbstractPPL.VarName}:
 ℓ
 σ
 β
 init_incidence
```

There are four names for five parameters.

```julia
DebugUtils.check_model(bare; error_on_failure = false)
```

```ansi
false
```

`sample` runs `check_model` first and refuses to run a model that fails it.

The fix is a prefix applied where the conflict is, rather than a longer name everywhere. The [`PrefixLatentModel`](/lib/public#ComposableTuringIDModels.PrefixLatentModel) wraps a latent process so its variables are namespaced, and [`PrefixObservationModel`](/lib/public#ComposableTuringIDModels.PrefixObservationModel) does the same for an observation model.

```julia
prefixed = as_turing_model(
    IDModel(
        renewal(PrefixLatentModel(; model = gp, prefix = "gp")),
        NormalError()
    ), fill(10.0, 20), 20)
keys(VarInfo(prefixed))
```

```ansi
5-element Vector{AbstractPPL.VarName}:
 gp.ℓ
 gp.σ
 gp.β
 init_incidence
 σ
```

The Gaussian process's hyperparameters are now `gp.ℓ` and `gp.σ`, and the error model keeps its own `σ`. A chain reads each by its own path, `chain[@varname(gp.σ)]`, and a value is pinned the same way with `fix(prefixed, (gp = (σ = 0.2,),))`.

Components that compose several children of the same kind prefix them already, so nothing needs adding there. The [`CombineLatentModels`](/lib/public#ComposableTuringIDModels.CombineLatentModels) names its components `Combine.1`, `Combine.2` and so on, [`ConcatLatentModels`](/lib/public#ComposableTuringIDModels.ConcatLatentModels) uses `Concat.1`, `Concat.2`, and [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) prefixes each observation stream by its name.

## The latent is folded into the infection model

The latent process is supplied to the infection model rather than to the composer. An infection model takes a latent slot, `Z` for [`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) and `rt` for [`ExpGrowthRate`](/lib/public#ComposableTuringIDModels.ExpGrowthRate) and [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal), and generates that process internally before mapping it to infections. So `as_turing_model` for an infection model takes only a series length and returns `(; I_t, Z_t)`. Only [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) needs a generation interval, so it alone takes one. The others take a `transformation` directly.

## Swap-in, swap-out

A modelling assumption changes by replacing a part, not by rewriting the model. Which tool to reach for depends on how many parts you are aiming at. Rebuilding the assembly with one argument different is the plainest case. That is the right thing when the two models share little. When they share almost everything, derive one from the other.

```julia
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: AR, RandomWalk
base = IDModel(
    DirectInfections(; Z = LatentSeries(RandomWalk()), initialisation = Normal()),
    PoissonError())
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: LatentSeries(RandomWalk)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: PoissonError
```

[`swap`](/lib/public#ComposableTuringIDModels.swap) replaces **every** component matching a predicate. Reach for it when the target is "the error model, wherever it is" rather than a known address.

```julia
using ComposableTuringIDModels: swap
negbin = swap(x -> x isa PoissonError ? NegativeBinomialError() : x, base)
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: LatentSeries(RandomWalk)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

`Accessors.@set` replaces **one** component named by its path. The path is the object's own field path, so a component nested several levels down is one line. A printed tree labels each branch with the `_model` suffix trimmed, so the `infection` branch is the `infection_model` field.

```julia
using Accessors
autoregressive = @set base.infection_model.Z = LatentSeries(AR(1))
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: LatentSeries(AR)
│     └─ ϵ_t: HierarchicalNormal
└─ observation: PoissonError
```

The target does not have to be an observation model, and it does not have to be a whole component. Changing a prior on a nested component is the case a path handles and a predicate cannot, because a distribution carries no identity to match on.

```julia
higher_start = @set base.infection_model.Z.init = Normal(log(2.0), 0.1)
higher_start.infection_model.Z.init
```

```ansi
(Normal(0.6931471805599453, 0.1),)
```

A path also reaches one branch of a [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations), and everything wrapped around it comes through untouched, down to a [`LatentDelay`](/lib/public#ComposableTuringIDModels.LatentDelay)'s stored pmf.

```julia
split_obs = LatentDelay(
    SplitObservations((cases = PoissonError(), deaths = PoissonError())), [0.5, 0.3, 0.2])
deaths_negbin = @set split_obs.model.streams.deaths = NegativeBinomialError()
```

```ansi
LatentDelay
└─ model: SplitObservations
   ├─ cases: PoissonError
   └─ deaths: NegativeBinomialError
```

Both tools rest on a seam a component _author_ implements rather than one a user calls. The `swap` function walks a chain with `ComposableTuringIDModels.wrapped_models` and rebuilds it with `ComposableTuringIDModels.rewrap`. The `@set` macro goes through `ConstructionBase.constructorof`, which a component whose public constructor derives a field defines for itself. [Inspecting and updating an observation chain](/explanation/design#obs-traversal) covers the walk and both seams.

## Composing recurrences

The recurrences that drive the time series run on [ComposableRecurrences.jl](https://github.com/EpiAware/ComposableRecurrences.jl). A [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) is a `Recurrence` whose kernel is the generation interval and whose gain is $R_t$, and a [`LatentDelay`](/lib/public#ComposableTuringIDModels.LatentDelay) is a causal `Convolution`. Each operator brings its own gradient rules. The growth path of an [`ExpGrowthRate`](/lib/public#ComposableTuringIDModels.ExpGrowthRate) is a unit lag-1 `Recurrence`. Autoregressions, moving averages, random walks and differencing come from [ComposableTimeSeries.jl](https://github.com/EpiAware/ComposableTimeSeries.jl), and [`LatentSeries`](/lib/public#ComposableTuringIDModels.LatentSeries) gives them priors. A new recursion is written as a `Recurrence`, or as a renewal modifier, so the package keeps no scan machinery of its own.

Within the renewal family the recurrence's modifiers compose. A renewal is a generation-interval convolution plus an ordered tuple of modifiers that act on each step's new infections. The first modifier, [`SusceptibleDepletion`](/lib/public#ComposableTuringIDModels.SusceptibleDepletion), draws the proposed incidence from a pool of susceptibles, turning the renewal process into one with a fixed population. Passing the modifier to [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) composes it onto the recurrence.

```julia
generation_time = [0.2, 0.3, 0.5]

depleting = Renewal(generation_time, SusceptibleDepletion(1000.0);
    rt = LatentSeries(RandomWalk()))
```

```ansi
Renewal
└─ rt: LatentSeries(RandomWalk)
   └─ ϵ_t: HierarchicalNormal
```

A scan is a deterministic function, so a modifier that needs _sampled_ parameters, an importation rate say, draws them before the scan runs. That is the modifier's `as_turing_model(mod, n)` method, which samples through the same [`as_turing_submodel`](/lib/public#ComposableTuringIDModels.as_turing_submodel) seam as everything else and returns the ComposableRecurrences modifier the recurrence applies. A modifier that samples nothing returns its ComposableRecurrences form directly, so the renewal resolves its whole modifier tuple with one call and nothing in the renewal model tests what a modifier is. The [`ImportedCases`](/lib/public#ComposableTuringIDModels.ImportedCases) is the worked example, and modifiers apply in the order given.

```julia
seeded = Renewal(generation_time, SusceptibleDepletion(1000.0),
    ImportedCases(Normal(0.0, 1.0)); rt = LatentSeries(RandomWalk()))
```

```ansi
Renewal
└─ rt: LatentSeries(RandomWalk)
   └─ ϵ_t: HierarchicalNormal
```

The generation time is a slot like any other, so a modifier composes onto a continuous generation time the constructor discretises for you. The discretisation keywords stay available alongside the modifiers, which keeps one discretisation path rather than a second one written outside the package.

```julia
discretised = Renewal(Gamma(2, 1.5), SusceptibleDepletion(1000.0);
    max_delay = 15, rt = LatentSeries(RandomWalk()))
```

```ansi
Renewal
└─ rt: LatentSeries(RandomWalk)
   └─ ϵ_t: HierarchicalNormal
```

See [Renewal modifiers](/tutorials/renewal-modifiers#renewal-modifiers) for what each contributes to a fitted model.

## Recording the noise-free expectation

A stochastic infection process draws infections around an expectation. That expectation is a quantity to report rather than one to sample, so it is opt-in. Wrapping an infection model in a [`RecordExpectedInfections`](/lib/public#ComposableTuringIDModels.RecordExpectedInfections) tracks it as `exp_I_t`, next to [`RecordExpectedLatent`](/lib/public#ComposableTuringIDModels.RecordExpectedLatent) for a latent path and [`RecordExpectedObs`](/lib/public#ComposableTuringIDModels.RecordExpectedObs) for expected observations.

```julia
recording = RecordExpectedInfections(
    Renewal(generation_time, InfectionNoise(), SusceptibleDepletion(1000.0);
        rt = LatentSeries(RandomWalk())))
as_turing_model(recording, 20)().exp_I_t[1:3]
```

```ansi
3-element Vector{Float64}:
 0.13971651470750399
 0.08953776915179161
 0.056442551163399676
```

Where the incidence stops being an expectation is set by the `is_noise` trait on each modifier. The recorded value is the one entering the first modifier that draws, so under `(InfectionNoise, SusceptibleDepletion)` it is before both the draw and the depletion. Noise comes before a depletion, so that the pool loses the infections that happened. A model whose chain draws nothing commits its own expectation, so wrapping a [`DirectInfections`](/lib/public#ComposableTuringIDModels.DirectInfections) or a plain [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) records `I_t` itself.

Only the wrapper records the series, via `ComposableRecurrences.Trace()` on `Renewal` or step tracking on `StochasticRenewal`. An unwrapped model computes no expectation at all.

## The seeding window

A renewal process needs infections before the modelled window starts. By default `initialisation` is a level at $t_0$, one value decaying backwards at the growth rate implied by $\mathcal R_1$. Wrapping a process in a [`SeedingPath`](/lib/public#ComposableTuringIDModels.SeedingPath) estimates that run-up instead, so the data inform its shape rather than $\mathcal R_1$ fixing it.

```julia
seeding = Renewal(; generation_time, rt = LatentSeries(RandomWalk()),
    initialisation = SeedingPath(
        LatentSeries(RandomWalk(); init = Normal(log(50), 0.5))))
as_turing_model(seeding, 20)().I_seed
```

```ansi
3-element Vector{Float64}:
 42.11003759589539
 42.591317216186745
 42.823056654667276
```

The window is returned as `I_seed`, whether it was drawn or decayed, and is not part of `I_t`.

## Inference

A composed model is an ordinary Turing model. Pass observed data instead of `missing` to condition it, then sample. We set the automatic-differentiation backend explicitly with `NUTS(; adtype = ...)`. [Mooncake](https://chalk-lab.github.io/Mooncake.jl/) is the recommended default for this package, described under [Automatic differentiation backend](/benchmarks/ad-comparison#ad-backends).

```julia
using Turing, Mooncake
using ADTypes: AutoMooncake
y = as_turing_model(base, fill(missing, 30), 30)().generated_y_t
posterior = as_turing_model(base, y, 30)
chain = sample(posterior, NUTS(; adtype = AutoMooncake(; config = nothing)),
    MCMCThreads(), 1_000, 2)
```

The standard Turing tools all apply unchanged: `rand` for prior draws, `fix` to pin parameters, `condition` to condition on values, and `sample` for inference.

## What data a model needs

The `n` passed to `as_turing_model` is the number of **observations**. That is not always the length of the infection series behind it. Every [`LatentDelay`](/lib/public#ComposableTuringIDModels.LatentDelay) in an observation chain convolves the expected series with a delay PMF and returns a series shorter by `length(pmf) - 1`.

The model reads the chain's lead-in, runs the infection process over `n + lead_in` time points, and leaves `n` expected values to compare with the observations after the delays, so every observation is scored. When streams have different delays, a stream with a shorter one has more expected values than observations, and the last `n` are used.

Effects that count days start at the first observation, whatever the delays. This holds for a [`broadcast_dayofweek`](/lib/public#ComposableTuringIDModels.broadcast_dayofweek), [`broadcast_weekly`](/lib/public#ComposableTuringIDModels.broadcast_weekly) or [`broadcast_window`](/lib/public#ComposableTuringIDModels.broadcast_window) effect and for the segments of a [`ConcatLatentModels`](/lib/public#ComposableTuringIDModels.ConcatLatentModels). Inside an [`Aggregate`](/lib/public#ComposableTuringIDModels.Aggregate) they count its windows, and across strata they count strata. A component of your own that can hold such an effect says which of its fields run over days with a method of [`daily_slots`](/lib/public#ComposableTuringIDModels.daily_slots). [Write your own component](/how-to/own-component#own-component) shows how. The [`observation_lead_in`](/lib/public#ComposableTuringIDModels.observation_lead_in) function reads the number off an assembled model, and [`data_requirements`](/lib/public#ComposableTuringIDModels.data_requirements) reports what a caller must supply:

```julia
delayed = LatentDelay(
    LatentDelay(PoissonError(), fill(1 / 15, 15)), fill(1 / 30, 30))
y = fill(10, 60)

observation_lead_in(delayed)
```

```ansi
43
```

```julia
data_requirements(delayed, y, length(y))
```

```ansi
DataRequirements: 60 observations per stream
  infection series built at length 103
  y_t: 60 values, after a lead-in of 43 — supplied 60
```

[`data_fits`](/lib/public#ComposableTuringIDModels.data_fits) is the same question as a yes or no. It asks whether every observation supplied would be scored, so more data than the model can score is `false`, and supplying that number to `as_turing_model` is an error.

```julia
data_fits(delayed, y, length(y)), data_fits(delayed, vcat(y, y), length(y))
```

```ansi
(true, false)
```

An [`IDProblem`](/lib/public#ComposableTuringIDModels.IDProblem) holds a model and its data together, so [`data_requirements`](/lib/public#ComposableTuringIDModels.data_requirements) reads the observation count off the data rather than being told it. The [`forecast`](/lib/public#ComposableTimeSeries.forecast-Tuple{IDModel,%20Any,%20Any,%20Integer}) function extends the observations by the horizon and derives the rest.

Length-preserving modifiers ([`Ascertainment`](/lib/public#ComposableTuringIDModels.Ascertainment), [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate), [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle), a [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations)'s streams) consume nothing of their own, so the lead-in comes from the delays alone. A [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations)'s streams run in parallel, so their lead-ins do not add up and the series covers the deepest of them. A stream with a shorter lead-in is then handed more expected values than `n`, which the report says as `up to`. Supply `n` for every stream and every one is scored, or supply the extra earlier values for that stream if you have them.

What a stream asks for follows the model that scores it, not the shape of the data. A [`BinomialError`](/lib/public#ComposableTuringIDModels.BinomialError) takes `(y = successes, N = trials)`, a [`ReportTriangle`](/lib/public#ComposableTuringIDModels.ReportTriangle) a reference-day × delay matrix counted down its reference days, and an [`Aggregate`](/lib/public#ComposableTuringIDModels.Aggregate) a full series of which only the reporting windows are scored. Printing the requirements says which, per stream.

## Infection↔observation mappings

An infection model does not have to generate a single curve. Two components widen `I_t` to an `inf_strata x time` matrix, one row per stratum.
- [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) puts a stratum axis on **one shared** process, combining a shared path with a per-stratum deviation. This is a partially pooled panel, the "same many" case.

- [`CombineInfections`](/lib/public#ComposableTuringIDModels.CombineInfections) draws **several distinct** infection processes independently and stacks them. This is the "different many" case, such as a region-level epidemic where each region's curve is genuinely its own process.

When the shape is read from the data, named streams share one series of infections unless a part of the infection model has strata. On the observation side, [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) reads that matrix and projects it onto observation streams through an optional [`StrataMap`](/lib/public#ComposableTuringIDModels.StrataMap) `obs_strata x inf_strata` weight. One mechanism therefore covers every mapping cardinality. Here, `map = I` is one-to-one, an aggregation row is many-to-one, and a general matrix is many-to-many. Build the infection side with [`Stratify`](/lib/public#ComposableTuringIDModels.Stratify) and pass it straight to the plain `IDModel(infection_model, observation_model)` constructor. See [Partial pooling across groups](/tutorials/hierarchy-stacked#tutorial-hierarchy) and [Multiple observation streams](/tutorials/split-observations#tutorial-split) for worked examples.

## Inspecting and updating an observation chain

An observation model is a nesting of modifiers around an error model, each holding what it wraps in a field, so a chain with a few modifiers is several levels deep. Displaying one prints the whole tree.

```julia
using ComposableTuringIDModels, Distributions
obs = LatentDelay(
    Ascertainment(
        SplitObservations((cases = PoissonError(), deaths = PoissonError())),
        FixedIntercept(log(0.1))
    ),
    [0.5, 0.3, 0.2]
)
```

```ansi
LatentDelay
└─ model: Ascertainment
   ├─ model: SplitObservations
   │  ├─ cases: PoissonError
   │  └─ deaths: PoissonError
   └─ latent: PrefixLatentModel
      └─ model: FixedIntercept
```

Reading a component out of that structure without knowing where it sits goes through a walk rather than a field path. The `ComposableTuringIDModels.wrapped_models` function reports what a single component wraps. The `ComposableTuringIDModels.observation_components` function is the walk built on it, giving every component of a chain outermost first, with a [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations)'s branches followed in stream order. Both are public but not exported, so they are reached through the module name.

Locating a component is a `filter` over the walk.

```julia
using ComposableTuringIDModels: observation_components
delays = filter(x -> x isa LatentDelay, observation_components(obs))
only(delays).delay
```

```ansi
3-element Vector{Float64}:
 0.5
 0.3
 0.2
```

A quantity accumulated over a chain is a `sum` over the same walk. A quantity that does not accumulate reads the branching structure through `wrapped_models` instead, because a `SplitObservations`'s streams run in parallel off one expected series rather than nesting.

`ComposableTuringIDModels.rewrap` is the other direction, rebuilding the same wrapper around new wrapped models with everything else it holds carried across. The [`swap`](/lib/public#ComposableTuringIDModels.swap) function is those two together, applied to every component matching a predicate.

```julia
using ComposableTuringIDModels: swap
swapped = swap(x -> x isa PoissonError ? NegativeBinomialError() : x, obs)
```

```ansi
LatentDelay
└─ model: Ascertainment
   ├─ model: SplitObservations
   │  ├─ cases: NegativeBinomialError
   │  └─ deaths: NegativeBinomialError
   └─ latent: PrefixLatentModel
      └─ model: FixedIntercept
```

Neither is what you call to change one known component. That is `Accessors.@set` on its path, as in [Swap-in, swap-out](/explanation/design#swapping), and it reaches one stream of a [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) the same way.

```julia
using Accessors
one_swapped = @set obs.model.model.streams.deaths = NegativeBinomialError()
```

```ansi
LatentDelay
└─ model: Ascertainment
   ├─ model: SplitObservations
   │  ├─ cases: PoissonError
   │  └─ deaths: NegativeBinomialError
   └─ latent: PrefixLatentModel
      └─ model: FixedIntercept
```

Several components derive a field from the others on construction. The [`Ascertainment`](/lib/public#ComposableTuringIDModels.Ascertainment) stores its prior already wrapped in a [`PrefixLatentModel`](/lib/public#ComposableTuringIDModels.PrefixLatentModel), [`Aggregate`](/lib/public#ComposableTuringIDModels.Aggregate) derives its presence mask from its window lengths, and [`Renewal`](/lib/public#ComposableTuringIDModels.Renewal) bakes its accumulation step from the generation interval, the coupling operator and the modifiers. None of them declares a `ConstructionBase.constructorof`. Two properties make that unnecessary.
1. The derivation is **idempotent**, so applying it to its own output changes nothing.

2. It runs in the constructor taking the fields in **declaration order**, which is the one a rebuild calls.

A rebuild from the stored fields then re-derives and lands back where it started. The same constructor gives a field set with `Accessors.@set` the component the derivation implies. Setting an ascertainment prior re-applies the prefixing, and setting a generation interval, a coupling operator or a modifier re-bakes the step. The package already relies on this for `path_prior`, which widens a bare `Distribution` in a path slot. The same reasoning covers every other derived field.

A field that is not stored is better still. The [`HierarchicalNormal`](/lib/public#ComposableTuringIDModels.HierarchicalNormal) adds its `mean` only when it is non-zero and makes that test where it is used, so no stored flag can disagree with `mean`.

A modifier defined outside the package inherits both functions as long as it holds what it wraps in its own field. One that holds it somewhere the field walk cannot see, such as inside a container, must define `wrapped_models` and `rewrap` for itself. One that derives a field needs only the two properties above. A constructor that cannot accept its own stored fields back is the thing to fix, not to work around.
