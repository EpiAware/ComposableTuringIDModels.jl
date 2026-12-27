# Tutorials

These worked examples build complete models from the package's components and fit them with [Turing](https://turinglang.org). Most use real epidemic surveillance data and recreate published analyses. The Gaussian-process study instead fits data simulated from the model itself, where the point is to recover a known truth. Each one is self-contained and runs when the documentation is built, so the numbers you see are produced by the code on the page.

>
> To keep the documentation build to a sensible time, these tutorials draw moderate NUTS samples, two chains of 200-300 draws each, run in parallel with `MCMCThreads()`. The target acceptance rate (`adapt_delta`) has been raised across these tutorials to avoid divergent transitions. That is enough to demonstrate the models and produce stable figures. A real analysis would use more draws and check convergence diagnostics carefully.
>

To fit a renewal model to reported cases, start with [Renewal model with negative-binomial reporting](/tutorials/renewal-negbin#tutorial-renewal). Follow it with [Reporting delays and day-of-week effects](/tutorials/delays-dayofweek#tutorial-delays) for a realistic observation process.

The table groups the pages by theme. The infection, observation, and latent themes are the package's three component roles. Those names are also used on the [Composable design](/explanation/design#Composable-design) page and in the [Public API](/lib/public#public-api). A page covering more than one theme appears under each.

| Theme                      | Tutorials                                                                                                                                                                                                                                                                                                                                                                   |
|:-------------------------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| End-to-end worked examples | [Renewal with negative-binomial reporting](/tutorials/renewal-negbin#tutorial-renewal), [Reporting delays and day-of-week effects](/tutorials/delays-dayofweek#tutorial-delays), [An SIR compartmental model](/tutorials/sir-ode#tutorial-sir)                                                                                                                              |
| Infection processes        | [Renewal with negative-binomial reporting](/tutorials/renewal-negbin#tutorial-renewal), [Renewal modifiers](/tutorials/renewal-modifiers#renewal-modifiers), [An SIR compartmental model](/tutorials/sir-ode#tutorial-sir), [Declarative compartmental models](/tutorials/catalyst-ode#tutorial-catalyst), [Coupled patch models](/tutorials/patch-models#tutorial-patches) |
| Observation models         | [Reporting delays and day-of-week effects](/tutorials/delays-dayofweek#tutorial-delays), [Real-time nowcasting](/tutorials/realtime-nowcast#tutorial-nowcast), [Multiple observation streams](/tutorials/split-observations#tutorial-split)                                                                                                                                 |
| Latent processes           | [A Gaussian-process latent process](/tutorials/gaussian-process#tutorial-gp), [Time-varying damping in an AR process](/tutorials/time-varying-damping#tutorial-tvdamp), [Renewal with negative-binomial reporting](/tutorials/renewal-negbin#tutorial-renewal)                                                                                                              |
| Multiple strata and groups | [Multiple observation streams](/tutorials/split-observations#tutorial-split), [Partial pooling across groups](/tutorials/hierarchy-stacked#tutorial-hierarchy), [Coupled patch models](/tutorials/patch-models#tutorial-patches)                                                                                                                                            |
| Mechanistic and ODE models | [An SIR compartmental model](/tutorials/sir-ode#tutorial-sir), [Declarative compartmental models](/tutorials/catalyst-ode#tutorial-catalyst)                                                                                                                                                                                                                                |
| Nowcasting and forecasting | [From a line list to a nowcast](/tutorials/line-list-nowcast#tutorial-line-list), [Real-time nowcasting](/tutorials/realtime-nowcast#tutorial-nowcast), [Renewal with negative-binomial reporting](/tutorials/renewal-negbin#tutorial-renewal)                                                                                                                              |

## The tutorials
- [Renewal model with negative-binomial reporting](/tutorials/renewal-negbin#tutorial-renewal). A time-varying reproduction number $R_t$ driven by an autoregressive latent process, mapped to infections through the renewal equation and observed with overdispersed counts. This is the canonical renewal model of [Cori _et al._ [1]](/reference/references#cori2013new) and [Mishra _et al._ [2]](/reference/references#mishra2020derivation).

- [Reporting delays and day-of-week effects](/tutorials/delays-dayofweek#tutorial-delays). The same renewal core wrapped in an observation model that convolves infections through reporting delays and modulates them with a day-of-week reporting pattern, in the style of real-time estimation tools [[3](/reference/references#abbott2020estimating)].

- [Real-time nowcasting: correcting right-truncation](/tutorials/realtime-nowcast#tutorial-nowcast). The same renewal core fit to a right-truncated real-time snapshot, contrasting a naive fit (which shows the artefactual recent-$R_t$ down-turn) with a [`RightTruncate`](/lib/public#ComposableTuringIDModels.RightTruncate)-corrected fit that removes it, again following real-time estimation practice [[3](/reference/references#abbott2020estimating)].

- [From a line list to a nowcast](/tutorials/line-list-nowcast#tutorial-line-list). The delay from onset to report is estimated from a dated list of reported cases, and then gives the number of onsets in the last few days.

- [Multiple observation streams: cases, deaths, and strata](/tutorials/split-observations#tutorial-split). One renewal infection process observed through several named streams with a single [`SplitObservations`](/lib/public#ComposableTuringIDModels.SplitObservations) construct. It covers parallel streams (cases and deaths off shared infections), a cascade (deaths downstream of reported cases) and data-driven strata (one stream per age band). The design follows from the differing biases of surveillance streams [[4](/reference/references#sherratt2021surveillance)].

- [An SIR compartmental model](/tutorials/sir-ode#tutorial-sir). An alternative infection process where dynamics come from an ordinary differential equation solved by the SciML stack [[5](/reference/references#rackauckas2017differentialequations)], following the Bayesian compartmental-inference example of [Chatzilena _et al._ [6]](/reference/references#chatzilena2019contemporary).

- [Declarative compartmental models with Catalyst](/tutorials/catalyst-ode#tutorial-catalyst). The same SIR dynamics declared as a [Catalyst.jl](https://github.com/SciML/Catalyst.jl) reaction network [[7](/reference/references#loman2023catalyst)] instead of a hand-written vector field, so the ODE system and its Jacobian are generated rather than maintained by hand.

- [A Gaussian-process latent process](/tutorials/gaussian-process#tutorial-gp). Plugs a Hilbert-space approximate Gaussian process [[8](/reference/references#riutortmayol2023practical)] into the renewal model as the latent $\log R_t$ process, fits it under NUTS with Mooncake, and checks it against an exact GP and against the simulated latent.

- [Time-varying damping in an AR process](/tutorials/time-varying-damping#tutorial-tvdamp). The same autoregressive latent process with its damping coefficient itself allowed to vary over time, so the amount of mean reversion in $\log R_t$ is learned rather than fixed.

- [Partial pooling across groups](/tutorials/hierarchy-stacked#tutorial-hierarchy). A panel of groups sharing one infection process structure but with group-level parameters drawn from a common population distribution, so information is pooled across groups without forcing them to be identical.

- [Coupled patch models](/tutorials/patch-models#tutorial-patches). Several patches over one time axis, built a layer at a time, from independent patches to a shared partially pooled process to a mixing matrix that moves infection pressure between them. The finished model is fit to data simulated from itself, and the coupling is then swapped for a [`Gravity`](/lib/public#ComposableTuringIDModels.Gravity) model and for one written as a single method.

- [Renewal modifiers](/tutorials/renewal-modifiers#renewal-modifiers). One delayed renewal process compared against the same process extended with [`SusceptibleDepletion`](/lib/public#ComposableTuringIDModels.SusceptibleDepletion), [`ImportedCases`](/lib/public#ComposableTuringIDModels.ImportedCases) and [`InfectionNoise`](/lib/public#ComposableTuringIDModels.InfectionNoise), so each modifier's contribution is visible against a shared baseline, and both stochastic parameterisations are fitted back to simulated data.

Every example uses the same recipe. Assemble components into a model, call [`as_turing_model`](/lib/public#ComposableTuringIDModels.as_turing_model) on it, simulate by passing `missing` data, and fit by passing observed data and sampling. Because the components share one interface, you swap a modelling assumption by swapping a struct. The [Composable design](/explanation/design#Composable-design) page explains the mechanism.

## References

The methods these tutorials recreate and adapt are described in the following works. Individual pages link back to the relevant entries here.
