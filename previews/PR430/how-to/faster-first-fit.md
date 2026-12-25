# Make the first fit start sooner

Julia compiles the gradient of a model the first time it is used in a session, which can take longer than the sampling. A small package of your own can do this work once and keep it. It runs a short fit of a small model when it is installed, and later sessions start from the compiled code.

## Make the package

Create the package beside your project, and add what your models use.

```julia
using Pkg
Pkg.generate("StartUp")
Pkg.activate("StartUp")
Pkg.add(["ComposableTimeSeries", "ComposableTuringIDModels", "Distributions",
    "Mooncake", "PrecompileTools", "Turing"])
```

Replace `StartUp/src/StartUp.jl` with a short fit of a model like your own. Two weeks of made-up counts are enough.

```julia
module StartUp

using ComposableTuringIDModels, Distributions, Mooncake, Turing
using ComposableTuringIDModels: Renewal
using ComposableTimeSeries: RandomWalk
using PrecompileTools: @compile_workload

function small_model()
    renewal = Renewal(; generation_time = Gamma(6.5, 0.62),
        rt = LatentSeries(RandomWalk()), initialisation = Normal(3, 0.5))
    observation = LatentDelay(
        ascertainment_dayofweek(NegativeBinomialError()),
        truncated(LogNormal(1.6, 0.5); upper = 14))
    return IDModel(renewal, observation)
end

@compile_workload begin
    problem = IDProblem(small_model(), fill(50, 14))
    sample(as_turing_model(problem),
        NUTS(5, 0.8; adtype = AutoMooncake()), 5; progress = false)
end

end
```

Add it to your project. This step runs the short fit, and takes two to three minutes.

```julia
Pkg.activate(".")
Pkg.develop(path = "StartUp")
Pkg.precompile()
```

Then load it at the start of each session, before the model is built.

```julia
using StartUp
```

## What it saves

These are the times in seconds for the first fit in a new session, of 84 days of counts with 500 steps of warm-up and 500 draws. Each is from one run, and the slower ones vary by up to 30 seconds between runs.

|                                                                                   | Without the package | With it | The same fit again |
| ---------------------------------------------------------------------------------:| -------------------:| -------:| ------------------:|
|                                                      The model above, with Turing |                 103 |      26 |                 15 |
|                                           The model above, with Wren (two chains) |                 170 |      42 |                 30 |
| Another model with Turing, with an autoregressive $R_t$ and no day-of-week effect |                 100 |      43 |                 13 |

## Get the most from it
- Use the same parts in the small model as in the real one. Each part that differs is compiled again.

- Give it data of the same type, such as whole numbers for counts. The length does not matter.

- Load everything the real model uses, as a package loaded later can undo some of the saving.

- Use the sampler and the automatic differentiation backend of the real fit.

The short fit is run again when a package it uses is updated.

## With Wren

For the [Wren extension](/extensions/wren#extension-wren), load `Wren` in place of `Turing`, add `ADTypes`, and use this fit in the workload and in the real fit:

```julia
nuts(problem, 10, 2; adtype = AutoMooncake(), progress = false)
```

Name Mooncake here, because the default of `nuts` is Enzyme. Do not put a gradient from Enzyme in the package, as Julia can crash in the next session when the compiled code is used.
