# [Catalyst + ModelingToolkit extension](@id extension-catalyst)

`ComposableTuringIDModelsCatalystExt` is loaded automatically when Catalyst + ModelingToolkit is available alongside ComposableTuringIDModels.

## Scope

The extension builds an ODE infection model from any Catalyst reaction network.
`CatalystODEParams` takes a `@reaction_network` plus priors for its initial conditions and rate parameters.
Catalyst and ModelingToolkit generate the ODE system and its symbolic Jacobian from that network.
Species and parameters are found by name, so the order you give them in does not matter.
`sol2infs` reads the solution by the name of a species.
Take the name out of the network first, as in `infected = sir.I` and `sol2infs = sol -> sol[infected, :]`, because Enzyme cannot follow a network that `sol2infs` holds.
Combine species after reading them, as in `sol[susceptible, :] .+ sol[infected, :]`.
Every gradient backend works, apart from a network with events, which needs `AutoForwardDiff()`.
Load `Catalyst` and `ModelingToolkit` alongside ComposableTuringIDModels to use it.
The hand-coded `SIRParams` and `SEIRParams` models stay the default and need neither package.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTuringIDModels, :ComposableTuringIDModelsCatalystExt)]
```
