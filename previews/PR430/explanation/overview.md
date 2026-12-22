# Overview

`ComposableTuringIDModels` builds an epidemiological model by assembling small parts rather than writing one bespoke model. Each part becomes a [Turing](https://turinglang.org) / `DynamicPPL` model through a single generic constructor, [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model). Because every part speaks that one interface, parts nest inside one another and a whole model is _composed_ from the pieces.

## Three roles, one interface

A model is put together from parts filling three roles.
- A **latent** process describes an unobserved series $Z_t$ over time, such as a log reproduction number or a growth rate.

- An **infection** process turns that latent series into unobserved infections $I_t$ (directly, through exponential growth, or through the renewal equation). It takes the latent process as a slot and draws it while building the infections.

- An **observation** process turns infections into the observed data $y_t$, adding reporting delays, ascertainment, day-of-week effects, right-truncation, and count noise.

Each part is a plain struct with a single method of [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model), which returns a `DynamicPPL.Model`. There is no deep type hierarchy. A part is identified by the method it implements, not by its place in a tree. A part that contains another part builds the inner model and samples it as a submodel.

The three roles feed one another and plug into that single interface.

Composable design of ComposableTuringIDModels
A latent process nested inside an infection model feeds an observation model through the single as_turing_model interface; any of the three roles can be swapped.

Infection model
takes a latent process as a slot

Latent process  Zt
random walk · AR · differenced AR …
drawn, then mapped to infections It

It

Observation model
maps infections to the observed data

reporting delay · ascertainment
day-of-week · right-truncation
counts: Poisson / negative-binomial

yt

data
yt

as_turing_model
the one interface every part implements, so parts compose as submodels
Swap any part to change one assumption without touching the rest
Latent
RandomWalk
AR · MA · ARIMA
DiffLatentModel
Infection
DirectInfections
Renewal  (drives Rt)
ExpGrowthRate
Observation
PoissonError
NegativeBinomialError
LatentDelay wrapper

The three roles plug into one as_turing_model interface, and any part can be swapped for a compatible one.

## Swap a part to change an assumption

Because the parts share one interface, you compare modelling assumptions by swapping one struct for another and leaving the rest untouched.

One latent process: an ARIMA-style differenced AR.

```julia
using ComposableTuringIDModels, Distributions
using ComposableTuringIDModels: AR
latent = DiffLatentModel(; model = AR(), init = [Normal(), Normal()])
```

```ansi
DiffLatentModel
└─ model: AR
   └─ ϵ_t: HierarchicalNormal
```

Fold it into a direct-infections process observed with Poisson noise.

```julia
poisson_model = IDModel(
    DirectInfections(; Z = latent, initialisation = Normal()),
    PoissonError())
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: DiffLatentModel
│     └─ model: AR
│        └─ ϵ_t: HierarchicalNormal
└─ observation: PoissonError
```

[`swap`](/lib/public#ComposableTuringIDModels.swap) then changes the count noise.

```julia
using ComposableTuringIDModels: swap
negbin_model = swap(
    err -> err isa PoissonError ? NegativeBinomialError() : err, poisson_model)
```

```ansi
IDModel
├─ infection: DirectInfections
│  └─ Z: DiffLatentModel
│     └─ model: AR
│        └─ ϵ_t: HierarchicalNormal
└─ observation: NegativeBinomialError
```

Each assembly is turned into one Turing model. `missing` data simulates from the prior and exposes the generated quantities.

```julia
turing_model = as_turing_model(poisson_model, missing, 20)
(; generated_y_t, I_t, Z_t) = turing_model()
Z_t
```

```ansi
20-element Vector{Float64}:
  -0.2397993578417176
  -1.0681029832518307
  -2.2704715754731857
  -3.279914990508653
  -4.051043152585153
  -4.955471517434948
  -5.933283313734114
  -6.891210380022155
  -7.725819160192917
  -8.546538900769335
  -9.446296738433052
 -10.335221843800065
 -11.382722570635586
 -12.503933315152821
 -13.509358435944426
 -14.474921481865668
 -15.321201187347755
 -15.983016788312655
 -16.44458178412802
 -16.875925445947498
```

## Where to go next
- [Composable design](/explanation/design#Composable-design) explains the `as_turing_model` protocol and how parts nest as submodels in more detail.

- The [tutorials](/tutorials/index#tutorials-overview) build complete models and fit them to real surveillance data, from a renewal model to a compartmental SIR.

- The [Public API](/lib/public#public-api) lists every component you can compose.
