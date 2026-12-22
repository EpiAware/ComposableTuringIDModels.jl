# Performance over time

How `ComposableTuringIDModels`'s benchmark suites have moved across recent revisions: an overall summary across the package first, then one section per suite.

## Summary

Each benchmark suite's headline timing across recent revisions.

| Suite            | Median ratio | Trend | Status |
|:---------------- |:------------:|:-----:|:------:|
| AD gradients     |     2.3      |   ↗   | ⚠ reg  |
| Model evaluation |     1.01     |   →   |   ok   |
| Sampling         |     1.02     |   →   |   ok   |
| time_to_load     |     0.81     |   ↘   |   ok   |

_Ratio: latest vs oldest shown revision (1.00 = no change, higher = slower/larger). ⚠ reg = at/above the regression threshold._

![Overall benchmark trend](overall_trend.png)

_Tables below show the most recent 4 revisions, columns labelled by commit date._

## AD gradients

### Time

| Benchmark                                             |       v0.1.2       |       v0.1.1        |       v0.1.0        | 4ff3698aa1f6fc... |
|:----------------------------------------------------- |:------------------:|:-------------------:|:-------------------:|:-----------------:|
| AR latent logjoint/ForwardDiff                        |    26.8 ± 20 μs    |    26.4 ± 20 μs     |    26.8 ± 20 μs     |   27.4 ± 21 μs    |
| AR latent logjoint/Mooncake reverse                   |   5.2 ± 0.29 μs    |    5.08 ± 0.3 μs    |    5.42 ± 0.3 μs    |  5.36 ± 0.31 μs   |
| AR latent logjoint/ReverseDiff (tape)                 | 0.0562 ± 0.0097 ms |  0.0618 ± 0.012 ms  |  0.0608 ± 0.011 ms  | 0.0549 ± 0.01 ms  |
| DirectInfections+Poisson posterior/Enzyme reverse     |   2.33 ± 0.27 μs   | 0.0757 ± 0.00066 ms | 0.0762 ± 0.00068 ms |  1.99 ± 0.24 μs   |
| DirectInfections+Poisson posterior/ForwardDiff        | 0.0353 ± 0.023 ms  |  0.245 ± 0.026 ms   |  0.229 ± 0.009 ms   |   16 ± 0.89 μs    |
| DirectInfections+Poisson posterior/Mooncake reverse   |   7.39 ± 0.38 μs   | 0.083 ± 0.00092 ms  | 0.0848 ± 0.0012 ms  |   7.3 ± 0.39 μs   |
| DirectInfections+Poisson posterior/ReverseDiff (tape) |  0.126 ± 0.03 ms   |   0.181 ± 0.03 ms   |   0.183 ± 0.03 ms   | 0.124 ± 0.029 ms  |

### Memory

| Benchmark                                             |          v0.1.2           |          v0.1.1           |          v0.1.0           |     4ff3698aa1f6fc...     |
|:----------------------------------------------------- |:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|
| AR latent logjoint/ForwardDiff                        | 0.059 k allocs: 0.0512 MB | 0.056 k allocs: 0.0508 MB | 0.056 k allocs: 0.0508 MB | 0.059 k allocs: 0.0512 MB |
| AR latent logjoint/Mooncake reverse                   |  0.043 k allocs: 4.64 kB  |  0.036 k allocs: 4.42 kB  |  0.036 k allocs: 4.42 kB  |  0.043 k allocs: 4.64 kB  |
| AR latent logjoint/ReverseDiff (tape)                 |  0.73 k allocs: 30.4 kB   | 0.764 k allocs: 0.0315 MB | 0.764 k allocs: 0.0315 MB |  0.73 k allocs: 30.4 kB   |
| DirectInfections+Poisson posterior/Enzyme reverse     |  0.036 k allocs: 4.41 kB  |  0.244 k allocs: 12.4 kB  |  0.244 k allocs: 12.4 kB  |  0.037 k allocs: 4.44 kB  |
| DirectInfections+Poisson posterior/ForwardDiff        | 0.068 k allocs: 0.0591 MB | 0.68 k allocs: 0.0835 MB  | 0.68 k allocs: 0.0835 MB  | 0.068 k allocs: 0.0591 MB |
| DirectInfections+Poisson posterior/Mooncake reverse   |  0.038 k allocs: 4.83 kB  |  0.346 k allocs: 15.9 kB  |  0.346 k allocs: 15.9 kB  |  0.038 k allocs: 4.83 kB  |
| DirectInfections+Poisson posterior/ReverseDiff (tape) | 1.68 k allocs: 0.0637 MB  |  1.58 k allocs: 0.062 MB  |  1.58 k allocs: 0.062 MB  | 1.68 k allocs: 0.0637 MB  |

## Model evaluation

### Time

| Benchmark                        |     v0.1.2      |       v0.1.1       |       v0.1.0       | 4ff3698aa1f6fc... |
|:-------------------------------- |:---------------:|:------------------:|:------------------:|:-----------------:|
| AR latent/forward                | 0.511 ± 0.21 μs |  0.501 ± 0.19 μs   |   0.501 ± 0.2 μs   |  0.501 ± 0.18 μs  |
| AR latent/rand                   | 0.681 ± 0.24 μs |  0.691 ± 0.26 μs   |  0.701 ± 0.28 μs   |  0.711 ± 0.26 μs  |
| DirectInfections+Poisson/forward | 1.04 ± 0.23 μs  | 0.0559 ± 0.0015 ms | 0.0548 ± 0.0013 ms |  1.02 ± 0.23 μs   |
| DirectInfections+Poisson/rand    | 0.731 ± 0.27 μs | 0.0549 ± 0.0012 ms | 0.0541 ± 0.0012 ms |  0.711 ± 0.25 μs  |
| RandomWalk latent/forward        | 0.401 ± 0.16 μs |   0.42 ± 0.18 μs   |  0.411 ± 0.19 μs   |   0.4 ± 0.17 μs   |
| RandomWalk latent/rand           | 0.481 ± 0.21 μs |  0.481 ± 0.21 μs   |  0.501 ± 0.24 μs   |  0.521 ± 0.23 μs  |
| Renewal+NegativeBinomial/forward | 4.19 ± 0.43 μs  | 0.0603 ± 0.0035 ms | 0.0592 ± 0.0036 ms |  4.27 ± 0.46 μs   |
| Renewal+NegativeBinomial/rand    |  2.2 ± 0.47 μs  | 0.0576 ± 0.0014 ms | 0.0567 ± 0.0015 ms |  2.18 ± 0.43 μs   |

### Memory

| Benchmark                        |         v0.1.2          |         v0.1.1          |         v0.1.0          |    4ff3698aa1f6fc...    |
|:-------------------------------- |:-----------------------:|:-----------------------:|:-----------------------:|:-----------------------:|
| AR latent/forward                |   21  allocs: 2.44 kB   |   20  allocs: 2.41 kB   |   20  allocs: 2.41 kB   |   21  allocs: 2.44 kB   |
| AR latent/rand                   |   23  allocs: 2.86 kB   |   22  allocs: 2.83 kB   |   22  allocs: 2.83 kB   |   23  allocs: 2.86 kB   |
| DirectInfections+Poisson/forward |   23  allocs: 2.52 kB   | 0.35 k allocs: 15.8 kB  | 0.35 k allocs: 15.8 kB  |   23  allocs: 2.52 kB   |
| DirectInfections+Poisson/rand    |   20  allocs: 2.67 kB   | 0.349 k allocs: 15.1 kB | 0.349 k allocs: 15.1 kB |   20  allocs: 2.67 kB   |
| RandomWalk latent/forward        |   17  allocs: 1.86 kB   |   16  allocs: 1.83 kB   |   16  allocs: 1.83 kB   |   17  allocs: 1.86 kB   |
| RandomWalk latent/rand           |   16  allocs: 2.08 kB   |   15  allocs: 2.05 kB   |   15  allocs: 2.05 kB   |   16  allocs: 2.08 kB   |
| Renewal+NegativeBinomial/forward | 0.153 k allocs: 8.28 kB | 0.57 k allocs: 23.7 kB  | 0.57 k allocs: 23.7 kB  | 0.153 k allocs: 8.28 kB |
| Renewal+NegativeBinomial/rand    | 0.148 k allocs: 8.38 kB |  0.567 k allocs: 23 kB  |  0.567 k allocs: 23 kB  | 0.148 k allocs: 8.38 kB |

## Sampling

### Time

| Benchmark                                 |      v0.1.2      |     v0.1.1      |     v0.1.0      | 4ff3698aa1f6fc... |
|:----------------------------------------- |:----------------:|:---------------:|:---------------:|:-----------------:|
| NUTS (DirectInfections+Poisson, 50 draws) | 0.114 ± 0.0079 s | 0.797 ± 0.012 s | 0.796 ± 0.016 s | 0.116 ± 0.0053 s  |

### Memory

| Benchmark                                 |          v0.1.2          |         v0.1.1          |         v0.1.0          |    4ff3698aa1f6fc...     |
|:----------------------------------------- |:------------------------:|:-----------------------:|:-----------------------:|:------------------------:|
| NUTS (DirectInfections+Poisson, 50 draws) | 0.369 M allocs: 0.252 GB | 2.88 M allocs: 0.354 GB | 2.88 M allocs: 0.354 GB | 0.369 M allocs: 0.252 GB |

## time_to_load

### Time

| Benchmark    |     v0.1.2     |     v0.1.1     |     v0.1.0     | 4ff3698aa1f6fc... |
|:------------ |:--------------:|:--------------:|:--------------:|:-----------------:|
| time_to_load | 4.67 ± 0.045 s | 4.71 ± 0.081 s | 4.67 ± 0.023 s |  3.77 ± 0.065 s   |

### Memory

| Benchmark    |        v0.1.2         |        v0.1.1         |        v0.1.0         |   4ff3698aa1f6fc...   |
|:------------ |:---------------------:|:---------------------:|:---------------------:|:---------------------:|
| time_to_load | 0.2 k allocs: 11.8 kB | 0.2 k allocs: 11.8 kB | 0.2 k allocs: 11.8 kB | 0.2 k allocs: 11.8 kB |

## Per-benchmark timelines

&lt;details&gt; &lt;summary&gt;Show 1 plot&lt;/summary&gt;

&lt;/details&gt;

## About these benchmarks

`ComposableTuringIDModels` tracks the performance of representative modelling operations over time. The suite is a prototype: it covers a small set of representative models rather than exhaustively measuring every component, and the numbers are indicative rather than a guarantee.

Benchmarking reuses the shared tooling in `EpiAwarePackageTools.Benchmarks` rather than re-implementing a runner or a comparison report. The package owns the suite definition (`benchmark/benchmarks.jl`); the kit owns running it and turning results into a legible pull-request comment.

## What is measured

The suite is a `BenchmarkTools.BenchmarkGroup` named `SUITE`, defined in `benchmark/benchmarks.jl`, with three groups.
- **Model evaluation** — building and evaluating representative models. For each model the suite times a prior draw (`rand`, which samples every random variable) and the forward pass (`model()`, which returns the generated quantities). The models are two latent processes (`AR`, `RandomWalk`) and two composed `IDModel`s (`DirectInfections` with `PoissonError`, and `Renewal` with `NegativeBinomialError`), each turned into a Turing model via `as_turing_model`.

- **Sampling** — a short NUTS run (50 draws) on a composed `DirectInfections` + `PoissonError` model conditioned on data simulated from its own prior.

- **AD gradients** — the gradient of a representative log-density across automatic-differentiation backends (`ForwardDiff`, `ReverseDiff`, `Mooncake`, and `Enzyme` where supported). Results are keyed by scenario and backend so the comparison report folds them into a per-(scenario × backend) matrix.

## Running the suite locally

The `benchmark/` directory is its own Julia environment. Run the whole suite and save the results with the managed runner, which calls `EpiAwarePackageTools.Benchmarks.run_suite`:

```sh
julia --project=benchmark benchmark/run.jl results.json
```

`run_suite` uses a short per-benchmark time budget so a full run stays affordable while the minimum-time estimator used in the comparison stays stable. To compare two result files and write a Markdown report, use the managed comparison script, which calls `EpiAwarePackageTools.Benchmarks.compare_comment`:

```sh
julia --project=benchmark benchmark/compare.jl pr.json base.json comment.md
```

## Continuous integration

Two workflows drive benchmarking in CI, both building on the shared kit.
- `benchmark.yaml` runs on pull requests. It benchmarks the pull-request head and the base branch in separate jobs, then posts (and updates) a single comparison comment: a bucketed summary plus collapsed per-benchmark tables split into evaluation and AD-gradient groups.

- `benchmark-history.yaml` runs on pushes to `main` and on tags. It benchmarks the recent tagged releases plus the current commit with AirspeedVelocity and publishes a timeline to the repository's `benchmarks` branch. The kit's `asv_comment` / `flatten_asv` helpers read the same AirspeedVelocity result format when a report is needed.
