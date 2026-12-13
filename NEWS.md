# Changes

Changes are documented in GitHub releases.
The notes below cover the breaking changes in 0.2.0.

## 0.2.0

The renewal, latent and delay recursions now run on ComposableRecurrences.jl, and the Julia floor is 1.12.

### Removed

- `accumulate_scan`, `AbstractAccumulationStep` and the step structs (`RenewalStep`, `ConstantRenewalStep`, `MixingStep`, `AbstractConstantRenewalStep`).
  A custom coupling extends `ComposableRecurrences.forward!` instead of `renewal_pressure`.
- `apply_modifier`, `get_state`, `modifier_init_state`, `renewal_foi`, `renewal_init_state` and `renewal_init_window`.
  Modifiers are resolved before the scan with `resolve_modifiers`, and the recursion comes from `renewal_recurrence`.
- `Renewal` no longer has a `recurrent_step` field or type parameter.
- The `_at`, `_path_prior`, `_prior_order` and `_assert_prior_length` aliases.
  Use `at`, `path_prior`, `prior_order` and `assert_prior_length`.
- `AbstractLatentModel`, which was an alias for `AbstractPriorModel`.
  Use `AbstractPriorModel`.
- The `newton_steps` and `Δd` keywords of `R_to_r`, and `neg_MGF`.
  `R_to_r` now solves the Euler–Lotka equation exactly with `ComposableRecurrences.growth`, so the seed values of a `Renewal` initialisation shift slightly.
- The legacy series-length error that named the old meaning of `n`.
  A series shorter than `n` by the lead-in is now scored as it is, right-aligned.
- The Enzyme forward rule for `LinearAlgebra.dot`.

### Added

- `observation_streams` names the data axes a component treats as streams, so a stratified or multi-stream observation model states its shape.
- `StochasticRenewal`, `InfectionNoise`, `RecordExpectedInfections`, `is_noise` and `with_expected_infections` for stochastic infections, centred or non-centred.
- `ObservationError` and `LogNormalError`, error models parameterised by mean and standard deviation.

### Changed

- A missing value in a bare `y_t` is marginalised instead of sampled as a latent.
  A series with every value missing now takes the predictive route.
- Delay distributions are discretised with `ComposableRecurrences.delay_masses`, so the primary window is one step wide.
- `CensoredDistributions` compatibility is widened to `0.2.22, 0.3`.

### Known issues

- A truncated and an untruncated delay differ in the last bin by about 1e-3 after discretisation.
  `maximum` of a primary-censored distribution ignores the primary window, so the last bin counts one lag twice (CensoredDistributions.jl#911, fixed in CensoredDistributions 0.3).
