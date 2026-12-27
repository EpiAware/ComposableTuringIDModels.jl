# [Contributing](@id developer-contributing)

This page is for anyone opening an issue or pull request on `ComposableTuringIDModels`.

`ComposableTuringIDModels` follows the EpiAware [contributing guide](https://github.com/EpiAware/.github/blob/main/CONTRIBUTING.md) and [ColPrac](https://github.com/SciML/ColPrac).
Open issues and pull requests on [GitHub](https://github.com/EpiAware/ComposableTuringIDModels.jl).
[Governance](https://github.com/EpiAware/.github/blob/main/GOVERNANCE.md) says who agrees a change.

## What a pull request needs

- One change per pull request.
- Open an issue first for anything bigger than a small fix.
- Tests for the change, as `@testitem`s under `test/`.
- Code formatted with Runic.
  Run `task format` before you push.
- Docs that follow the [package standards](https://epiawarepackagetools.epiaware.org/stable/reference/standards).
- A passing CI run.
  The [developer overview](index.md) has the commands to run it locally.

## Use of AI tools

We welcome contributions made with AI support.
A person must read and understand every issue, pull request, review and comment before it is posted.
That person is responsible for it.
Issues written with AI support are welcome.
Start each issue or pull request with a short summary for the people who will read it, written by you or with AI help and edited by you.
Put other AI-written text, such as a full description, logs or analysis, in a clearly labelled dropdown below it (`<details><summary>AI-supported detail</summary>`), and name the AI model used.
Before opening a pull request, agree the change with a maintainer on an issue.
If AI tools will write a substantial part of the change, say so on that issue.
Wait for the maintainer to agree to that use before you open the pull request.
Then name in the pull request description the AI tools and models used, and what they did.
Bot accounts say they are bots and name the person responsible.

A package sets its own policy by listing `contributing.md` in `DEVELOPMENT_OWNED_PAGES` in `docs/docs_config.jl` and editing this page.
See also the EpiAware [policy on AI tools](https://github.com/EpiAware/.github/blob/main/CONTRIBUTING.md#use-of-ai-tools).

## Managed files

Files with a `MANAGED by EpiAwarePackageTools` header are kept in sync by [EpiAwarePackageTools](https://epiawarepackagetools.epiaware.org).
Template sync reverts local edits to them.
Change them in EpiAwarePackageTools instead.
