# Internal Documentation

Documentation for `ComposableTuringIDModels`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`ComposableTuringIDModels.PriorLike`](#ComposableTuringIDModels.PriorLike)
- [`ComposableTuringIDModels._moment_dist`](#ComposableTuringIDModels._moment_dist)
- [`ComposableTuringIDModels._moment_draw`](#ComposableTuringIDModels._moment_draw)
- [`ComposableTuringIDModels._n_strata`](#ComposableTuringIDModels._n_strata)
- [`ComposableTuringIDModels._n_time`](#ComposableTuringIDModels._n_time)
- [`ComposableTuringIDModels._require_finite_for_int`](#ComposableTuringIDModels._require_finite_for_int)
- [`ComposableTuringIDModels.remake_ode_problem`](#ComposableTuringIDModels.remake_ode_problem)

## Internal API

ComposableTuringIDModels.PriorLike

The types accepted in a prior / process slot: a raw `Distribution`, a vector of `Distribution`s, or an [`AbstractPriorModel`](/lib/public#ComposableTuringIDModels.AbstractPriorModel) (a latent process used as a prior). Bounding a widened slot to `PriorLike` keeps the fail-fast role guard — a wrong-role component (an observation or infection model) is rejected at construction — while accepting a bare distribution alongside a process.

ComposableTuringIDModels._moment_dist

The distribution of family `family` with mean `mean` and standard deviation `sd`, or a rejection distribution when that pair describes no member of the family.

The guarded entry point every moment-parameterised component builds its per-time-point distribution through. An invalid pair scores $-\infty$, so a diverging proposal is rejected rather than raising mid-gradient. Asking one for a value raises instead, because there is no proposal to reject and no honest number to return.

**Arguments**
- `family`: the distribution family (a type, e.g. `LogNormal`).

- `mean`: the mean the distribution is matched to.

- `sd`: the standard deviation it is matched to.

ComposableTuringIDModels._moment_draw

A non-centred draw from the family `family` matched to `mean` and `sd`: the quantile at the standard normal draw `z`.

$$X = F^{-1}_{m, s}(\Phi(z)), \qquad z \sim \mathrm{Normal}(0, 1)$$

`NaN` for a `(mean, sd)` pair describing no member of the family, which a guarded observation model downstream turns into a $-\infty$ score. The guard keeps `quantile` off such a pair, which it raises on as `rand` does.

**Arguments**
- `family`: the distribution family (a type, e.g. `LogNormal`).

- `mean`: the mean the draw is matched to.

- `sd`: the standard deviation it is matched to.

- `z`: the standard normal draw.

ComposableTuringIDModels._n_strata

The number of strata implied by a [`ModelShape`](/lib/public#ComposableTuringIDModels.ModelShape): `1` for a length-`n` path, the first dimension for an `(n_strata, n_time)` matrix.

ComposableTuringIDModels._n_time

The time-axis length implied by a [`ModelShape`](/lib/public#ComposableTuringIDModels.ModelShape): `n` itself for a length-`n` path, the second dimension for an `(n_strata, n_time)` matrix.

ComposableTuringIDModels._require_finite_for_int

Guard shared by every entry point that floors a `SafePoisson` / `SafeNegativeBinomial` parameter, quantile or summary statistic to an integer. Raises a clear `DomainError` naming the offending value for a non-finite input, instead of letting the eventual `floor`/`Int` conversion fail with an opaque `InexactError` deep in `Distributions.jl` or `Base`.

ComposableTuringIDModels.remake_ode_problem

Rebuild an `ODEProcess`'s `ODEProblem` with freshly sampled state `u0` and parameters `p`.

This is the single seam through which `ODEProcess` re-instantiates its problem on every sample. The default applies the plain-vector `remake(prob; u0, p)` that the hand-coded [`SIRParams`](/lib/public#ComposableTuringIDModels.SIRParams) / [`SEIRParams`](/lib/public#ComposableTuringIDModels.SEIRParams) problems expect.

Parameter models whose problem stores parameters differently — e.g. a `ModelingToolkit`/`Catalyst`-built problem carrying a structured `MTKParameters` object plus an initialization system — specialise this on their own type to inject the remake form they need. The Catalyst extension passes `symbol => value` maps for `u0` and `p`, with `build_initializeprob = false` to skip the initialization system. Dispatching on the parameter model keeps `ODEProcess` itself backend-agnostic.

**Arguments**
- `params`: the ODE parameter model (the `ODEProcess`'s `params` field).

- `prob`: the template `ODEProblem` to rebuild.

- `u0`: the sampled initial state, in the form `params` returns it.

- `p`: the sampled parameters, in the form `params` returns them.
