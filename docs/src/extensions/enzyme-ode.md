# [Enzyme + ForwardDiff extension](@id extension-enzyme-ode)

`ComposableTuringIDModelsEnzymeODEExt` is loaded automatically when Enzyme + ForwardDiff is available alongside ComposableTuringIDModels.

## Scope

The extension gives Enzyme forward mode a rule for the incidence from an ODE solve.
Enzyme cannot differentiate the solver's linear algebra, so the rule differentiates the solve with ForwardDiff instead.
One call returns the derivative for each requested tangent direction.
Load `Enzyme` and `ForwardDiff` alongside ComposableTuringIDModels to get the rule.
It adds no user-facing functions.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTuringIDModels, :ComposableTuringIDModelsEnzymeODEExt)]
```
