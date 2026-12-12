# Release notes

Every release of this package is published as a GitHub release. The most recent are reproduced below, as they were written there.

## v0.1.2

Released 2026-08-14. [Read it on GitHub](https://github.com/EpiAware/ComposableTuringIDModels.jl/releases/tag/v0.1.2).

[Diff since v0.1.1](https://github.com/EpiAware/ComposableTuringIDModels.jl/compare/v0.1.1...v0.1.2)
- AD support sweep with code changes to allow most AD backends to work at the cost of some performance.

**Merged pull requests:**
- feat: Hilbert-space approximate Gaussian-process latent model + case study (#53) (@seabbs-bot)

- chore: auto-increment version to 0.1.2 (#217) (@github-actions[bot])

- docs: add the Related packages section the README check requires (#224) (@seabbs-bot)

- fix(benchmark): seed Sampling/eval-model data to stabilise benchmark history (#225) (@seabbs-bot)

- docs: move case studies to a top-level Tutorials section (#229) (@seabbs-bot)

- Fold grouping into IDModel; flexible infection-to-observation mappings (#231) (@seabbs-bot)

- fix(ad): close the AD backend/scenario coverage gap (#232) (@seabbs-bot)

- docs: describe LoweredDistributions.jl correctly (#234) (@seabbs-bot)

- docs: streamline the Gaussian-process case study (#235) (#237) (@seabbs-bot)

- test: make the Gaussian-process tests able to fail, and tighten three GP guards (#239) (@seabbs-bot)

- docs: describe components by what they do, not what they replaced (#240) (@seabbs-bot)

- Remove the TimeVaryingAR wrapper (#242) (@seabbs-bot)

- Multi-strata infection processes, coupling, and arbitrary strata mappings (#245) (@seabbs-bot)

- ci(deps): bump the github-actions group with 10 updates (#249) (@dependabot[bot])

**Closed issues:**
- Multi-strata infection process with flexible mapping to observation strata (1:1, many:1, many:many) (#45)

- Design: composable accumulation steps + a Steps submodule (port of upstream #408) (#48)

- Enzyme reverse: Renewal+Split cascade posterior fails type analysis (#97)

- Add TimeVaryingAR to ADFixtures scenario matrix (Mooncake/Enzyme coverage) (#115)

- README: add a Related packages section per the org convention (#164)

- Design: group-structured process with a coupling matrix (#175)

- README lacks the org-standard Related packages section (#179)

- Grouping should be part of IDModel with flexible infection↔observation mappings (#180)

- Remove the TimeVaryingAR wrapper (#182)

- NegativeBinomialError: hoist per-step computation out of the observation loop (#186)

- Investigate the efficiency impact of the PriorLike union (#188)

- Add renewal importation step and make susceptibility depletion take a distribution or submodel (#189)

- AD tests coverage are very low (#202)

- Our case studies and their overview should all move to tutorials I think? (#216)

- CI is non-deterministic: the test env tracks EpiAwarePackageTools main with no committed manifest (#227)

- docs: Related packages section describes LoweredDistributions.jl wrongly and omits CensoredDistributions.jl (#228)

- IDProblem does not support grouped/panel IDModels (#230)

- Should CensoredDistributions be an extension rather than a hard dependency? (#233)

- Review GP extension (#235)

- Widen PriorLike so component structs need not know about Turing or Distributions (#236)

- HilbertSpaceGP: the default m = 20 is too small for much of the default length-scale prior (#238)

- ADFixtures: one bad scenario aborts the whole registry with no name (#244)

- Enzyme reverse cannot differentiate a partially-missing observation vector (#251)

## v0.1.1

Released 2026-07-31. [Read it on GitHub](https://github.com/EpiAware/ComposableTuringIDModels.jl/releases/tag/v0.1.1).

[Diff since v0.1.0](https://github.com/EpiAware/ComposableTuringIDModels.jl/compare/v0.1.0...v0.1.1)

Added nowcasting support, streamlined the news file, and added composition for renewals.

## v0.1.0

Released 2026-07-31. [Read it on GitHub](https://github.com/EpiAware/ComposableTuringIDModels.jl/releases/tag/v0.1.0).

**Merged pull requests:**
- ci(deps): bump EpiAware/.github/.github/workflows/downgrade.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#1) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/docs-preview-cleanup.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#2) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tagbot.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#3) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/ad.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#4) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tests.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#5) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/format-check.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#6) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/coverage.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#7) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/documentation.yml from dc919e0d1674c16d1518df07eda5ee0be09b47e2 to 42a0501ccacefbfc2f2eeca640714a19c50bfe58 (#8) (@dependabot[bot])

- chore(deps): update LogExpFunctions requirement from 0.3.29 to 0.3.29, 1.0 (#9) (@dependabot[bot])

- chore(deps): update DynamicPPL requirement from 0.41.8 to 0.41.8, 0.42 (#10) (@dependabot[bot])

- Real AD-backend scenarios + honest per-backend compatibility (#11) (@seabbs-bot)

- Real benchmark suite (model evaluation, sampling, AD gradients) (#12) (@seabbs-bot)

- fix(ci): get CI green (untrack Manifests, raise CensoredDistributions floor, complete docs, dependabot) (#15) (@seabbs-bot)

- chore(conformance): align metadata + .github with org standard (#16) (@seabbs-bot)

- docs: DocumenterVitepress migration + worked case studies (closes #13) (#17) (@seabbs-bot)

- ci(deps): bump EpiAware/.github/.github/workflows/coverage.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#19) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/downstream.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#20) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/ad.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#21) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tagbot.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#22) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/documentation.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#23) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/downgrade.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#24) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/format-check.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#25) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/docs-preview-cleanup.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#26) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tests.yml from 42a0501ccacefbfc2f2eeca640714a19c50bfe58 to 6d4e35e2515f947acbf7d2a683cbf02b341005c7 (#27) (@dependabot[bot])

- refactor: organise src into conceptual folders (closes #14) (#28) (@seabbs-bot)

- docs: adopt org-standard README form and rebias the bio (#29) (@seabbs-bot)

- docs: trim CLAUDE.md to durable, current guidance (#30) (@seabbs-bot)

- docs(case-studies): fit stochastic ascertainment + restore over-trimmed depth (#31) (@seabbs-bot)

- chore(packagetools): adopt upstream JET fix, drop local workaround, slim tracker (#32) (@seabbs-bot)

- docs: add AD workflow badge to README; reframe PackageTools #17/#18 tracker rows (#33) (@seabbs-bot)

- refactor: split aggregated src files into one file per model/concept (#34) (@seabbs-bot)

- refactor: add role type hierarchy under AbstractEpiAwareModel (#35) (@seabbs-bot)

- feat: add NormalError continuous observation-error model (#40) (@seabbs-bot)

- feat: add BinomialError observation-error model (NamedTuple data + define_y_t) (#42) (@seabbs-bot)

- Fold the latent into the infection model; decouple the generation interval (#44) (@seabbs-bot)

- docs: make Mooncake the recommended AD backend throughout the docs (#49) (@seabbs-bot)

- feat: nowcasting — RightTruncate (marginal) + ReportTriangle (joint) + real-time case study (#50) (#54) (@seabbs-bot)

- feat: opt-in Catalyst.jl-backed SEIR ODE via package extension (#46) (#56) (@seabbs-bot)

- refactor: regroup accumulation steps into src/steps/ (#48 Phase 1) (#57) (@seabbs-bot)

- fix(docs): set deploy_url so VitePress assets resolve on the custom domain (#59) (@seabbs-bot)

- docs: native FlexiChains access for remaining case-study pages (#61) (@seabbs-bot)

- ci: resync managed CI to latest EpiAwarePackageTools (headers + lean new workflows) (#62) (@seabbs-bot)

- docs: fit case studies to real surveillance data (follow the composable paper) (#63) (@seabbs-bot)

- fix(latent): correct equal_dimensions, MA(q≥2) and AR lag ordering (#65) (@seabbs-bot)

- fix(inference): compute generated quantities; honour nadapts and max_tries (#66) (@seabbs-bot)

- feat(priors): AbstractPriorModel role + BroadcastPrior wrapper (foundation for #37) (#67) (@seabbs-bot)

- docs: remove Prototype branding from front-facing docs (#68) (@seabbs-bot)

- docs: add package logo (#69) (@seabbs-bot)

- chore: sync managed infra with EpiAwarePackageTools template (#70) (@seabbs-bot)

- chore: resync managed infra with latest EpiAwarePackageTools (cfd3c78) (#71) (@seabbs-bot)

- docs: redesign package logo (hub-and-spoke composable modules) (#72) (@seabbs-bot)

- feat(benchmarks): wire KIT benchmark tooling + add Benchmarks docs page (#73) (@seabbs-bot)

- docs: add Overview page with composability diagram + restyle README (#74) (@seabbs-bot)

- feat(obs): unified Split observation composition (parallel + sequential + strata), remove StackObservationModels (#75) (@seabbs-bot)

- feat(priors): weave AbstractPriorModel through all component priors + drop _prior (#372, #416) (#76) (@seabbs-bot)

- feat(hierarchy): partial pooling on the prior interface (stacked on #372/#416) (#77) (@seabbs-bot)

- docs: add posterior plots + prior-vs-posterior pairplots to case studies (#78) (@seabbs-bot)

- test(ad): expand AD scenario coverage across the component library (stacked on #76) (#79) (@seabbs-bot)

- refactor!: rename to ComposableTuringIDModels (full Epi→ID sweep) (#81) (@seabbs-bot)

- ci(docs): raise Documenter timeout to 90m (#82) (@seabbs-bot)

- docs(overview): move diagram below the basics; drop 'owns its latent' framing (#84) (@seabbs-bot)

- chore: resync managed infra with latest EpiAwarePackageTools (73b4716) (#86) (@seabbs-bot)

- feat(show): render composed models as a component tree (#83) (#88) (@seabbs-bot)

- ci(deps): bump EpiAware/.github/.github/workflows/ad.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#100) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/coverage.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#101) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tagbot.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#102) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/docs-preview-cleanup.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#103) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tests.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#104) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/downgrade.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#105) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/downstream.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#106) (@dependabot[bot])

- ci(deps): bump actions/checkout from 4 to 7 (#107) (@dependabot[bot])

- ci(deps): bump julia-actions/cache from 2 to 3 (#108) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/cancel-on-close.yml from 6d4e35e2515f947acbf7d2a683cbf02b341005c7 to c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc (#109) (@dependabot[bot])

- docs: install instructions as if registered (#93) (#110) (@seabbs-bot)

- fix: multi-line Split show method (#90) (#112) (@seabbs-bot)

- style: format codebase to JuliaFormatter v2.10.1 (fix CI formatting drift) (#114) (@seabbs-bot)

- fix(docs): render the overview DAG under DocumenterVitepress (#95) (#117) (@seabbs-bot)

- docs(ode): cross-link hand-coded and Catalyst ODE paths (#91) (#118) (@seabbs-bot)

- docs(nowcast): compare right-truncation vs reporting-triangle, add AoG data viz + posterior/nowcast/Rt plots (#89) (#119) (@seabbs-bot)

- chore: sync managed infra with latest kit (#120) (@seabbs-bot)

- feat(gp): ExactGP latent model + standards-compliant GP case study (#96) (#121) (@seabbs-bot)

- docs: fix Ascertainment docstring to use log-scale effect (#123) (@seabbs-bot)

- feat(steps): composable renewal step contract (#48 Phase 2 PoC) (#125) (@seabbs-bot)

- feat: coerce bare-Distribution members in @kwdef latent modifiers (#126) (@seabbs-bot)

- feat: out-of-sample forecasting (#128) (@seabbs-bot)

- feat(renewal): compose susceptible depletion into Renewal (#48) (#130) (@seabbs-bot)

- chore: remove early-stage banners and warnings (#132) (@seabbs-bot)

- refactor: remove IDData, thread data directly (#99) (#133) (@seabbs-bot)

- docs: fix VitePress asset base path (https scheme on deploy_url) (#134) (@seabbs-bot)

- ci(docs): raise Documenter timeout to 150 minutes (#135) (@seabbs-bot)

- chore: update to Turing 0.46 and remove Pathfinder (#137) (@seabbs-bot)

- feat: composable grouped/panel IDModel (#45) (#138) (@seabbs-bot)

- feat: LatentDelay with uncertain (inferred) delay (#139) (@seabbs-bot)

- ci(deps): bump EpiAware/.github/.github/workflows/docs-preview-cleanup.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#142) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/cancel-on-close.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#143) (@dependabot[bot])

- ci(deps): bump actions/checkout from 6 to 7 (#144) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/downstream.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#145) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/downgrade.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#146) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tagbot.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#147) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/documentation.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#148) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/coverage.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#149) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/tests.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#150) (@dependabot[bot])

- ci(deps): bump EpiAware/.github/.github/workflows/ad.yml from c758269c3e60b7148e9f15d7f0d493aaa4fb8ffc to 6fcdcde033ec670ac3832b239427fd2ded591bbc (#151) (@dependabot[bot])

- chore(deps): update TestItems requirement to 1.0.0 (#161) (@dependabot[bot])

- fix(priors): build heterogeneous vector priors with product_distribution (Enzyme #97) (#162) (@seabbs-bot)

- Update Project.toml (#190) (@seabbs)

- fix(ci): pass julia_num_threads to docs workflow (#194) (@seabbs-bot)

- fix(tutorials): increase NUTS adapt_delta to reduce divergent transitions (#195) (@seabbs-bot)

- feat(plot): forecast plot on log scale with 30/60/90% CI and 100 trajectories (#196) (@seabbs-bot)

- Update NOTICE: add rearchitecture and renewal bullets, NEWS redirect (#197) (@seabbs-bot)

- Refactor README and docs — literate code blocks (#198) (@seabbs-bot)

**Closed issues:**
- Missing case studies (#13)

- Missing org (#14)

- Design: priors as length-n submodels with a default Distribution wrapper (port of upstream #372) (#37)

- Example: use an (approximate) Gaussian process from the ecosystem as a latent model (#39)

- Docs: use Mooncake as the AD backend of choice throughout (#43)

- Rename the package: shortlist of candidate names + recommendation (#47)

- Design: nowcasting support — CDF-scaling (EpiNow2) + 2D reporting triangle (epinowcast) + renewal real-time case study (#50)

- Sequential (ordered) observation stack: stream observed downstream of another stream (#51)

- Bare latent-model-as-prior (AR(damp = RandomWalk())) mis-threads under linked log-density (#80)

- Base.show for AbstractComposableModel dumps nested type signatures instead of a component tree (#83)

- Use the Catalyst-backed ODE in the SIR case study + a doc reusing one observation process across two Catalyst models (#85)

- Nowcasting vignette improvements (#89)

- Split show method needs to be improved to clearly show the split (each on a line) (#90)

- Remove all banners and warnings about early stage (#92)

- Make the install instructions as if registered (#93)

- DAG in overview doesn't load (#95)

- GP docs not up to standard (#96)

- Remove IDData (#99)

- Design: uniform ::AbstractPriorModel typing for prior slots; keep or collapse the AbstractLatentModel/AbstractPriorModel split? (#111)

- Ascertainment docstring example uses FixedIntercept(0.1), implying a rate rather than a log-scale effect (#122)

- Blocked from Turing 0.46 / DynamicPPL 0.42 (prefix-on speedup) by Pathfinder 0.46 support (#124)

- SafePoisson throws InexactError on Inf/NaN incidence under explosive priors (#141)

- Avoid writing a custom accumulation step in every submodel (#183)

- Should all AbstractLatentModel become AbstractPriorModel? (#187)

- Work out why tutorials in CI are building on just one thread (#191)

- Increase tutorials adapt delta or warmup (#192)

- For forecast plot on log scape and 30, 60, 90 credible intervals with 100 sample trajectories (#193)

Every release, including any older than those above, is listed on the [releases page](https://github.com/EpiAware/ComposableTuringIDModels.jl/releases).
