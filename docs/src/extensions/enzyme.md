# [Enzyme extension](@id extension-enzyme)

`ComposableTuringIDModelsEnzymeExt` is loaded automatically when Enzyme is available alongside ComposableTuringIDModels.

## Scope

The extension marks two calls as inactive for Enzyme.
One rebuilds a partially missing observation series, whose `Union{Missing, T}` vector Enzyme's type analysis cannot handle.
The other computes the returned quantities of a model, which carry no derivative of the log density.
Load `Enzyme` alongside ComposableTuringIDModels to get the rules.
It adds no user-facing functions.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTuringIDModels, :ComposableTuringIDModelsEnzymeExt)]
```
