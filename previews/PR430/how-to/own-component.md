# Write your own component

A component is a struct with a method of [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model) that returns a Turing model. Once it has that method it goes in any slot that takes its kind, beside the components of this package. The kind is set by its supertype:

|               Kind |                  Supertype |                                                      Method |
| ------------------:| --------------------------:| -----------------------------------------------------------:|
| A process or prior |       `AbstractPriorModel` |                  `as_turing_model(m, n)` returns `n` values |
|         Infections |   `AbstractInfectionModel` |    `as_turing_model(m, n)` returns at least `I_t` and `Z_t` |
|       Observations | `AbstractObservationModel` | `as_turing_model(m, y_t, Y_t)` returns `y_t` and `expected` |

The supertypes and the helpers on this page are public but not exported, so import the ones you use.

```julia
using ComposableTuringIDModels, Distributions, Turing, Random
using ComposableTuringIDModels: AbstractPriorModel, Renewal, at
Random.seed!(1)
```

## A process

This process jumps to a new level on one day. Its fields are prior slots, so each takes a `Distribution` or another process.

```julia
struct Step{B, S} <: AbstractPriorModel
    "Prior for the level before the change."
    before::B
    "Prior for the size of the change."
    change::S
    "The first day after the change."
    day::Int
end

@model function ComposableTuringIDModels.as_turing_model(m::Step, n::Int)
    before ~ as_turing_submodel(m.before, n; prefix = true)
    change ~ as_turing_submodel(m.change, n; prefix = true)
    return [at(before, t) + (t >= m.day) * at(change, t) for t in 1:n]
end
```

[`as_turing_submodel`](/lib/public#ComposableTuringIDModels.as_turing_submodel) draws what is in a slot. A `Distribution` gives one value and a process gives one for each day, and `at` reads the value for a day from either. With `prefix = true` the variables of a process are named after the slot, so two slots never clash.

It now works in a renewal, with a random walk as its level.

```julia
using ComposableTimeSeries: RandomWalk
renewal = Renewal(;
    generation_time = [0.2, 0.5, 0.3],
    rt = Step(LatentSeries(RandomWalk()), Normal(-0.5, 0.2), 15),
    initialisation = Normal(log(100), 0.2)
)
keys(rand(as_turing_model(renewal, 30)))
```

```ansi
5-element Vector{AbstractPPL.VarName}:
 before.init
 before.std
 before.ϵ_t
 change
 init_incidence
```

A process whose slot can hold an effect of particular days, such as [`broadcast_dayofweek`](/lib/public#ComposableTuringIDModels.broadcast_dayofweek), says which slots run over days. Those effects then start at the first observation when a delay adds days before it.

```julia
ComposableTuringIDModels.daily_slots(::Step) = (:before, :change)
```

A component that draws a series for each stratum itself also needs `ComposableTuringIDModels.draws_strata` to be `true` for it.

Make any working array inside `as_turing_model`, and do not fill one that the component holds. Enzyme can take what a component holds as constant, and its gradient is then wrong with no error. ForwardDiff and ReverseDiff stop with an error.

## An observation error

An error model needs a distribution for an observation given its expected value, and priors for its other parameters. It subtypes `AbstractObservationErrorModel` and has two methods. The package does the rest, such as missing observations, delays and simulation.

```julia
using ComposableTuringIDModels: AbstractObservationErrorModel

struct StudentError{S, D} <: AbstractObservationErrorModel
    "Prior for the scale."
    scale::S
    "The degrees of freedom."
    dof::D
end

@model function ComposableTuringIDModels.generate_observation_error_priors(
        m::StudentError, y_t, Y_t
    )
    scale ~ as_turing_submodel(m.scale, length(Y_t); prefix = true)
    return (; scale, m.dof)
end

function ComposableTuringIDModels.observation_error(
        ::StudentError, Y, scale, dof
    )
    return Y + scale * TDist(dof)
end
```

The values that the first method returns are the arguments of the second, in the same order.

```julia
student = LatentDelay(
    StudentError(truncated(Normal(0, 5); lower = 0), 4.0), [0.2, 0.5, 0.3]
)
as_turing_model(IDModel(renewal, student), missing, 30)().generated_y_t[1:3]
```

```ansi
3-element Vector{Union{Missing, Float64}}:
 62.82259688915635
 44.00250996949974
 33.898235709173925
```

## A change to the expected observations

A wrapper changes the expected observations and passes them to the model inside it. Return what the inner model returns, so that the wrapper can go inside another one.

```julia
using ComposableTuringIDModels: AbstractObservationModel

struct Background{M, B} <: AbstractObservationModel
    "The model of the observations."
    model::M
    "Prior for the cases seen each day that no infection leads to."
    background::B
end

@model function ComposableTuringIDModels.as_turing_model(
        m::Background, y_t, Y_t
    )
    background ~ as_turing_submodel(m.background, length(Y_t); prefix = true)
    expected = [Y_t[t] + at(background, t) for t in eachindex(Y_t)]
    inner ~ as_turing_submodel(m.model, y_t, expected)
    return (; y_t = inner.y_t, expected = inner.expected)
end

background = Background(NegativeBinomialError(), Exponential(5.0))
as_turing_model(IDModel(renewal, background), missing, 30)().expected_y_t[1:3]
```

```ansi
3-element Vector{Float64}:
 208.06745211797806
 363.54432214078696
 644.5152141837395
```

A wrapper that holds the inner model in a field works with the functions in [Inspecting and updating an observation chain](/explanation/design#obs-traversal).

## The same parts in a model of your own

A component also works in a Turing model that you write yourself, without an [`IDModel`](/lib/public#ComposableTuringIDModels.IDModel). Pass the data through `concrete_observations` before it goes into the model, and give the data of a [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) by name. An `IDModel` does this for you.

```julia
using ComposableTuringIDModels: concrete_observations

streams = SplitObservations(
    (cases = PoissonError(), deaths = NegativeBinomialError())
)

@model function outbreak(data, n)
    infections ~ as_turing_submodel(renewal, n)
    obs ~ as_turing_submodel(streams, data, infections.I_t)
    return obs.expected
end

data = concrete_observations(
    (cases = [2, missing, 5, 4], deaths = [0, 1, missing, 1])
)
outbreak(data, 4)().cases
```

```ansi
4-element Vector{Float64}:
 163.64317287319227
 129.31796988348867
  90.35986425142401
  49.926470441143586
```

`concrete_observations` holds a series with gaps as its values and a record of which are there, so that the model can be differentiated.

## Check it

`implements_prior_interface`, `implements_infection_interface` and `implements_observation_interface` build the model of a component and say whether it has the right form.

```julia
using ComposableTuringIDModels: implements_prior_interface,
    implements_observation_interface
(
    implements_prior_interface(renewal.rt),
    implements_observation_interface(background),
)
```

```ansi
(true, true)
```

The renewal has slots of its own for changes to each day's infections, and [Renewal modifiers](/tutorials/renewal-modifiers#renewal-modifiers) shows them.
