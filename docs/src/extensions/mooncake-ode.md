# [ForwardDiff + Mooncake extension](@id extension-mooncake-ode)

`ComposableTuringIDModelsMooncakeODEExt` is loaded automatically when ForwardDiff + Mooncake is available alongside ComposableTuringIDModels.

## Scope

The extension gives Mooncake forward mode a rule for the incidence from an ODE solve.
Mooncake has no forward rule for the stiff solver's linear algebra, which the default composite solver reaches whenever a draw is stiff.
The rule differentiates the solve with ForwardDiff instead.
Load `Mooncake` and `ForwardDiff` alongside ComposableTuringIDModels to get the rule.
It adds no user-facing functions.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ComposableTuringIDModels, :ComposableTuringIDModelsMooncakeODEExt)]
```
