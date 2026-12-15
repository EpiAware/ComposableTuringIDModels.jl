# Internal Documentation

Documentation for `ComposableTuringIDModels`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`ComposableTuringIDModels.ARStep`](#ComposableTuringIDModels.ARStep)
- [`ComposableTuringIDModels.ImportedRate`](#ComposableTuringIDModels.ImportedRate)
- [`ComposableTuringIDModels.LDStep`](#ComposableTuringIDModels.LDStep)
- [`ComposableTuringIDModels.MAStep`](#ComposableTuringIDModels.MAStep)
- [`ComposableTuringIDModels.PriorLike`](#ComposableTuringIDModels.PriorLike)
- [`ComposableTuringIDModels.RWStep`](#ComposableTuringIDModels.RWStep)
- [`ComposableTuringIDModels.SafeIntValued`](#ComposableTuringIDModels.SafeIntValued)
- [`ComposableTuringIDModels.TVARStep`](#ComposableTuringIDModels.TVARStep)
- [`ComposableTuringIDModels.TimeVaryingLDStep`](#ComposableTuringIDModels.TimeVaryingLDStep)
- [`ComposableTuringIDModels._n_strata`](#ComposableTuringIDModels._n_strata)
- [`ComposableTuringIDModels._n_time`](#ComposableTuringIDModels._n_time)
- [`ComposableTuringIDModels._require_finite_for_int`](#ComposableTuringIDModels._require_finite_for_int)
- [`ComposableTuringIDModels.concrete_observations`](#ComposableTuringIDModels.concrete_observations)
- [`ComposableTuringIDModels.hsgp_basis`](#ComposableTuringIDModels.hsgp_basis)
- [`ComposableTuringIDModels.neg_MGF`](#ComposableTuringIDModels.neg_MGF)
- [`ComposableTuringIDModels.remake_ode_problem`](#ComposableTuringIDModels.remake_ode_problem)

## Internal API

ComposableTuringIDModels.ARStep

Autoregressive step for use with [`accumulate_scan`](/lib/public#ComposableTuringIDModels.accumulate_scan).

ComposableTuringIDModels.ImportedRate

A resolved [`ImportedCases`](/lib/public#ComposableTuringIDModels.ImportedCases): the drawn importation rate, ready to scan.

This is what [`ImportedCases`](/lib/public#ComposableTuringIDModels.ImportedCases) returns from its pre-scan `as_turing_model` seam — the prior has been sampled and transformed, so the scan sees a plain deterministic modifier. Its substate is the step counter, so step $t$ adds $\iota_t$ read with [`at`](/lib/public#ComposableTuringIDModels.at) (a constant rate stays a scalar).

**Fields**
- `rate`: the positive importation rate, constant or one value per time.

ComposableTuringIDModels.LDStep

LatentDelay step for use with [`accumulate_scan`](/lib/public#ComposableTuringIDModels.accumulate_scan).

ComposableTuringIDModels.MAStep

Moving-average step for use with [`accumulate_scan`](/lib/public#ComposableTuringIDModels.accumulate_scan).

ComposableTuringIDModels.PriorLike

The types accepted in a prior / process slot: a raw `Distribution`, a vector of `Distribution`s, or an [`AbstractPriorModel`](/lib/public#ComposableTuringIDModels.AbstractPriorModel) (a latent process used as a prior). Bounding a widened slot to `PriorLike` keeps the fail-fast role guard — a wrong-role component (an observation or infection model) is rejected at construction — while accepting a bare distribution alongside a process.

ComposableTuringIDModels.RWStep

Random walk step for use with [`accumulate_scan`](/lib/public#ComposableTuringIDModels.accumulate_scan).

ComposableTuringIDModels.SafeIntValued

A value-support tag for real-valued count distributions whose `eltype` must stay integer-typed inside a `Turing` model even when `rand` is called.

ComposableTuringIDModels.TVARStep

Order-1 AR step for use with [`accumulate_scan`](/lib/public#ComposableTuringIDModels.accumulate_scan).

The damping coefficient is read per step via [`at`](/lib/public#ComposableTuringIDModels.at), so the _same_ step serves both a constant coefficient (a scalar `ρ`, drawn from a `Distribution` prior) and a time-varying coefficient path (a vector `ρ`, drawn from a process prior):

$$z_t = \rho_t\, z_{t-1} + \epsilon_t, \qquad \rho_t = \texttt{at}(\rho, t).$$

Each element of the driving sequence is a `(t, ϵ_t)` pair; the state is the scalar previous value $z_{t-1}$ and the default [`get_state`](/lib/public#ComposableTuringIDModels.get_state) prepends the seed $z_1$. A scalar `ρ` stays scalar (no per-step allocation), matching the efficiency of a constant AR(1).

ComposableTuringIDModels.TimeVaryingLDStep

Time-varying LatentDelay step for use with [`accumulate_scan`](/lib/public#ComposableTuringIDModels.accumulate_scan).

The time-invariant [`LDStep`](/lib/internals#ComposableTuringIDModels.LDStep) holds one reversed delay kernel and applies it at every step. `TimeVaryingLDStep` instead reads a fresh reversed kernel from the scan input at each step, so the delay can vary with time:

$$\mu_t = \langle \text{rev\_pmf}_t,\, \text{window}_t \rangle,$$

with `rev_pmf_t` supplied through the driving tuple `input = (ϵ, rev_pmf_t)`. The window slides exactly as in [`LDStep`](/lib/internals#ComposableTuringIDModels.LDStep) (drop the oldest entry, append `ϵ`), so all kernels must share the same length `d` (a constant convolution window). When every kernel is identical this reduces exactly to [`LDStep`](/lib/internals#ComposableTuringIDModels.LDStep).

ComposableTuringIDModels._n_strata

The number of strata implied by a [`ModelShape`](/lib/public#ComposableTuringIDModels.ModelShape): `1` for a length-`n` path, the first dimension for an `(n_strata, n_time)` matrix.

ComposableTuringIDModels._n_time

The time-axis length implied by a [`ModelShape`](/lib/public#ComposableTuringIDModels.ModelShape): `n` itself for a length-`n` path, the second dimension for an `(n_strata, n_time)` matrix.

ComposableTuringIDModels._require_finite_for_int

Guard shared by every entry point that floors a `SafePoisson` / `SafeNegativeBinomial` parameter, quantile or summary statistic to an integer. Raises a clear `DomainError` naming the offending value for a non-finite input, instead of letting the eventual `floor`/`Int` conversion fail with an opaque `InexactError` deep in `Distributions.jl` or `Base`.

ComposableTuringIDModels.concrete_observations

Narrow a data argument to a concrete element type before conditioning a model on it, when nothing in it is actually `missing`.

Data simulated from a model's prior keeps a `Union{Missing, T}` element type even once every entry is concrete. Conditioning on that makes DynamicPPL `deepcopy` the argument on every evaluation, which Enzyme cannot differentiate in reverse mode. Narrowing avoids both the copy and the failure.

A vector with any `missing` in it is split into a [`MissingObservations`](/lib/public#ComposableTuringIDModels.MissingObservations) carrier instead: a concrete value vector plus a presence mask, neither of which admits `Missing` in its type. This is also what detaches the data from the caller: the carrier is scored by reading it, so a blank's draw can never be written back into the array that was handed over. Data reached through a `NamedTuple` field or a struct field is not a model argument, so this is the only thing standing between it and the `y_t[i] ~ …` sugar's `setindex!!`.

A partially- or fully-missing matrix (the strata data a data-driven [`Split`](/lib/public#ComposableTuringIDModels.Split) reads shape from) and a scalar `missing` are returned unchanged, and so is an array whose element type is already concrete. A `Vector{Missing}` is returned unchanged too: it carries no value type to build a carrier from, and nothing can be written into it either (the sugar widens it into a fresh array). A `NamedTuple` of streams is narrowed field-wise, so each per-stream submodel receives a concrete vector (or a `MissingObservations` carrier).

[`as_turing_model(::IDModel, y_t, n)`](/lib/public#ComposableTuringIDModels.as_turing_model) applies this to its `y_t` automatically, and so does every observation model that reads its series out of a `NamedTuple` or a struct. It is exposed for data built elsewhere by simulating from a prior.

A gap in a fitted series is marginalised out, as described under [`MissingObservations`](/lib/public#ComposableTuringIDModels.MissingObservations).

**Arguments**
- `y`: the data argument to narrow — an `AbstractArray`, a `NamedTuple` of them, or a scalar (e.g. `missing`, returned unchanged).

ComposableTuringIDModels.hsgp_basis

Build the Hilbert-space GP basis for `n` evenly spaced inputs.

Returns `(Φ, sqrt_λ)` where `Φ` is the $n \times m$ matrix of eigenfunctions $\phi_j$ evaluated at the standardised inputs and `sqrt_λ` is the length-`m` vector of $\sqrt{\lambda_j}$. The integer indices $t = 1, \ldots, n$ are **standardised** to zero mean and unit standard deviation, so the length scale $\ell$ is scale-free: the half-range $S = \max_i |x_i|$ approaches $\sqrt 3$ as $n$ grows rather than scaling like $(n-1)/2$, and the GP is approximated on $[-L, L]$ with $L = c S$. Standardising keeps a fixed $\ell$ prior (and a fixed `m`) meaningful across series lengths: $\ell$ is measured in standard deviations of the inputs, not raw time steps. Both outputs depend only on `n`, `m` and `c` — none of the sampled parameters — so [`HilbertSpaceGP`](/lib/public#ComposableTuringIDModels.HilbertSpaceGP) calls this once per model construction rather than from inside the `@model` body; see [`HilbertSpaceGP`](/lib/public#ComposableTuringIDModels.HilbertSpaceGP) for what that leaves when the GP is composed inside another model. Requires `n > 1` so the standard deviation (and hence $S$) is positive; `n = 1` would give $S = L = 0$ and a basis of `NaN`.

ComposableTuringIDModels.neg_MGF

Negative moment generating function of a discrete generation interval `w` at rate `r`: $\sum_i w_i e^{-r i}$.

**Arguments**
- `r`: the exponential growth rate.

- `w`: the discrete generation interval weights.

**Examples**

```julia
using ComposableTuringIDModels
ComposableTuringIDModels.neg_MGF(0.1, [0.2, 0.3, 0.5])
nothing
# output
```

ComposableTuringIDModels.remake_ode_problem

Rebuild an `ODEProcess`'s `ODEProblem` with freshly sampled state `u0` and parameters `p`.

This is the single seam through which `ODEProcess` re-instantiates its problem on every sample. The default applies the plain-vector `remake(prob; u0, p)` that the hand-coded [`SIRParams`](/lib/public#ComposableTuringIDModels.SIRParams) / [`SEIRParams`](/lib/public#ComposableTuringIDModels.SEIRParams) problems expect.

Parameter models whose problem stores parameters differently — e.g. a `ModelingToolkit`/`Catalyst`-built problem carrying a structured `MTKParameters` object plus an initialization system — specialise this on their own type to inject the remake form they need. The Catalyst extension uses the plain-vector `build_initializeprob = false` path to bypass the init system (and stay reverse-mode differentiable). Dispatching on the parameter model keeps `ODEProcess` itself backend-agnostic.

**Arguments**
- `params`: the ODE parameter model (the `ODEProcess`'s `params` field).

- `prob`: the template `ODEProblem` to rebuild.

- `u0`: the sampled initial state vector.

- `p`: the sampled parameter vector.
