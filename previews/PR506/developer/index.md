# Developer overview

This page is for anyone working on `ComposableTuringIDModels` itself. It covers getting the code, running the tests, formatting and building the docs. Each step lists the [Task](https://taskfile.dev) target first and the plain Julia command after it.

## Get the code

```sh
git clone https://github.com/EpiAware/ComposableTuringIDModels.jl.git
cd ComposableTuringIDModels.jl
task setup
```

`task setup` instantiates the package, test, docs and other environments. Without Task, instantiate each one you need, for example `julia --project=test -e 'using Pkg; Pkg.instantiate()'`.

## Run the tests

Tests are `@testitem`s under `test/`, run by [TestItemRunner](https://github.com/julia-vscode/TestItemRunner.jl).

|                Task |                                         Without Task |                              Runs |
| -------------------:| ----------------------------------------------------:| ---------------------------------:|
|         `task test` |       `julia --project=. -e 'using Pkg; Pkg.test()'` |                        Every test |
|    `task test-fast` | `julia --project=test test/runtests.jl skip_quality` | Every test but the quality checks |
| `task test-quality` | `julia --project=test test/runtests.jl quality_only` |           Only the quality checks |

To run some items, filter them by file or name.

```sh
julia --project=test -e 'using TestItemRunner; @run_package_tests filter = ti -> occursin("my_feature", ti.filename)'
```

## Format and pre-commit

Code is formatted with [Runic](https://github.com/fredrikekre/Runic.jl), from its own environment in `test/formatter`. Run `task format`, or without Task:

```sh
julia --project=test/formatter -e 'using Pkg; Pkg.instantiate(); using Runic; exit(Runic.main(["-i", "src", "test"]))'
```

Run `pre-commit install` once so the hooks run on every commit. `task precommit` runs them on all files.

## Build the docs

Run `task docs-fast`, or `JULIA_NUM_THREADS=auto julia --project=docs docs/make.jl --skip-notebooks`. `task docs` also runs the tutorials.

## Before you open a pull request

`task dev` formats, runs pre-commit and the fast tests, and builds the docs. Then read [Contributing](contributing.md).
