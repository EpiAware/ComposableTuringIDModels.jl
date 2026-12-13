# Changes

Changes are documented in GitHub releases.
The notes below cover the breaking changes in 0.2.0.

## 0.2.0

The renewal, latent and delay recursions now run on ComposableRecurrences.jl, and the Julia floor is 1.12.

### Removed

- `accumulate_scan`, `AbstractAccumulationStep` and the step structs (`RenewalStep`, `ConstantRenewalStep`, `MixingStep`).
  A custom coupling extends `ComposableRecurrences.forward!` instead of `renewal_pressure`.
- `Renewal` no longer has a `recurrent_step` field or type parameter.
- The `_at`, `_path_prior`, `_prior_order` and `_assert_prior_length` aliases.
  Use `at`, `path_prior`, `prior_order` and `assert_prior_length`.
- `AbstractLatentModel`, which was an alias for `AbstractPriorModel`.
  Use `AbstractPriorModel`.
- The legacy series-length error that named the old meaning of `n`.
  A series shorter than `n` by the lead-in is now scored as it is, right-aligned.
- The Enzyme forward rule for `LinearAlgebra.dot`.

### Changed

- A missing value in a bare `y_t` is marginalised instead of sampled as a latent.
  A series with every value missing now takes the predictive route.
- Delay distributions are discretised with `ComposableRecurrences.delay_masses`, so the primary window is one step wide.
- `CensoredDistributions` compatibility is widened to `0.2.22, 0.3`.
