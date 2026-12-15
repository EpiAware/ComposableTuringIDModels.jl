# Strict Enzyme reverse mode: findings so far

Not for merge.
This branch records the bisect state.

## Setup

Strict means `AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)`, without `set_runtime_activity`.
Julia 1.12.7, Enzyme 0.13.223, DynamicPPL 0.42.14.
Harness run: `ADFixtures._enzyme()` with `mode = Enzyme.Reverse`, `run_selected.jl --backend "Enzyme reverse"`.

## Result

Of 50 scenarios, 15 pass and 35 fail with `EnzymeRuntimeActivityError` at DynamicPPL `model.jl:918` (`_evaluate!!`).
The failing value is always a `Vector{...}` of distributions held in the model arguments.

Passing: RandomWalk, AR, HierarchicalNormal, Broadcast (2), Hierarchy, AR-as-prior, Stratify, Replicate, DirectInfections+Poisson, ExpGrowthRate+Poisson, +Aggregate, +TransformObservation, +RecordExpected, BinomialError ascertainment.

## Root cause

A DynamicPPL model with a heap vector of structs in its arguments that returns a freshly allocated array fails strict mode.
`repro_dynamicppl_return_with_vector_arg.jl` is a pure DynamicPPL reproduction with no CTIDM code.
The model passes without the vector argument, and with the vector argument when it returns a drawn variable or `nothing`.
`bisect_ma_returns.jl` shows the same on `MA`: drawing alone passes, returning any computed array fails.

## Ruled out

- `as_turing_submodel` for a vector prior: a copy in `Main` and the CTIDM method behave the same once the throw message is a single literal.
- String messages built with `"a" * "b $(x)"` in a throw branch change the generated code, and a single literal avoids it, but rewriting all 39 messages flipped no scenario.

## Left

- Decide the split: the DynamicPPL-model scenarios that fail only through this pattern use `EpiAwareADTools.dynamicppl_runtime_activity` (ADTools `9a2e659`), the rest stay strict.
- Strict Enzyme forward mode has not been measured.
