# [Catalyst + ModelingToolkit extension](@id extension-catalyst)

`ComposableTuringIDModelsCatalystExt` is loaded automatically when Catalyst + ModelingToolkit is available alongside ComposableTuringIDModels.

## Scope

The extension builds an ODE infection model from any Catalyst reaction network.
`CatalystODEParams` takes a `@reaction_network` plus priors for its initial conditions and rate parameters.
Catalyst and ModelingToolkit generate the ODE system and its symbolic Jacobian from that network.
Sampling and rebuilding the problem refer to species and parameters by name, so the order in which the network lists them does not matter.
Load `Catalyst` and `ModelingToolkit` alongside ComposableTuringIDModels to use it.
The hand-coded `SIRParams` and `SEIRParams` models stay the default and need neither package.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTuringIDModels, :ComposableTuringIDModelsCatalystExt)]
```
