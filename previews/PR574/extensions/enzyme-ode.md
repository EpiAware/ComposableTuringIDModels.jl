# Enzyme + ForwardDiff extension

`ComposableTuringIDModelsEnzymeODEExt` is loaded automatically when Enzyme + ForwardDiff is available alongside ComposableTuringIDModels.

## Scope

The extension gives Enzyme a rule, in both directions, for the incidence from an [`ODEProcess`](/lib/public#ComposableTuringIDModels.ODEProcess). The rule differentiates the solve with ForwardDiff, in the initial state and the parameters. SciMLSensitivity is not needed. Load `Enzyme` and `ForwardDiff` alongside ComposableTuringIDModels to get the rule. It adds no user-facing functions.

## Public API

The extension's docstrings render here.
