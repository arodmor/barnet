# Contributing to barnet

Thank you for helping. This guide covers the setup, the standards a change must meet, how work is planned, and how a release is made. Everyone taking part follows the `CODE_OF_CONDUCT.md`.

## Setup

barnet is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Run everything through `uv run` (for example `uv run pytest`), never a bare `python` or `pytest`.

The tests and the documentation also need LaTeX with `pdflatex`, for PGF figures: TeX Live or MiKTeX (on Debian or Ubuntu, `texlive-latex-base`, `texlive-latex-recommended` and `texlive-pictures`).

## The checks

```bash
make check-fast
```

`make check-fast` runs format, lint and strict type checking. Run it after every edit.

```bash
make check
```

`make check` adds the tests (with the docstrings' examples, as doctests), coverage and the floor guard. Run it before calling a change done. CI runs the same checks on pull requests.

`make public-content` checks the tree is fit to publish: no private paths, no references to private material, no research conjecture IDs (outside `.public-content-allow`), no PDFs, no file over 1 MiB. CI runs it on every pull request, Markdown included.

```bash
make docs
```

`make docs` builds the documentation site into `docs/_build/html`, with warnings as errors. It validates every public docstring (numpydoc), runs the how-to guides' code, and generates the API, command-line and configuration references. CI builds it on every ready pull request and uploads it as the `docs-html` artifact.

## Definition of done

A change to public behavior (a public name, a configuration field, a command or an option) updates, in the same pull request:

- its docstrings, including their examples;
- every how-to guide or explanation page in `docs/` that describes it;
- `CHANGELOG.md`, under `[Unreleased]`.

The pull request template has this checklist. CI checks the last item: a ready pull request that changes `src/barnet` must change `CHANGELOG.md`, unless it is labeled `no-changelog` because nothing changes for users (a refactor, an internal fix, tests).

## Standards

- **`CONSTRAINTS.md`** holds the quality bar, with numbers: formatting, lint, types, tests, coverage, test time, and the floor (no silenced checker without a reason, no unfinished work, no test made easier). Never weaken it to make a change pass.
- **`CODING_STANDARDS.md`** is the review bar: naming, functions and modules, errors, tests, comments, scope.
- **Numerical, stochastic or statistical code** also follows `.claude/skills/scientific-code/SKILL.md`: tolerances, seeds, statistical tests, and claims that are evidence rather than proof.
- **Words and symbols:** domain words come from `GLOSSARY.md`, and mathematical symbols and the code names that match them from `docs/notation.md`. A new concept is added there before it is named in code.
- **Language:** US English everywhere.
- **Types and docstrings:** type hints on every public function, and docstrings (numpy convention) on every public function and class.
- **Commits:** conventional commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).

## The public API

The public API is the set of names listed in the `__all__` of barnet's public namespaces: `barnet` itself (markets, topologies and types, the example markets, run configurations, agents and their local models, the evaluator and the simulator, and the base classes for new components), `barnet.registries` (where a project registers its own components), `barnet.networks` (networks as objects of study: sides rules and network tools), `barnet.testing` (the contract checks for components), `barnet.talamas`, `barnet.metrics`, `barnet.symbolic`, `barnet.conjectures`, `barnet.experiments` (with `barnet.experiments.index`) and `barnet.analysis`. Every other module is internal and may change without notice, even when its names have no leading underscore. A test checks that every public name imports and has a docstring, and the docs build validates each public docstring with numpydoc (`make docs`).

A new public name goes in one of these `__all__` lists, with a numpydoc docstring: a summary line, Parameters (a class's constructor arguments, which for dataclasses and pydantic models are its fields), Returns, and Raises for the errors a caller should expect. Types live in the signature, not in the docstring.

A change to the public API follows the deprecation policy: the old form keeps working, with a `DeprecationWarning`, for at least one minor release.

## How work is planned

Larger work goes through a written spec and tickets, kept as GitHub issues: a spec is an issue labeled `spec`, and its tickets are sub-issues labeled `ticket`, with a status label each (`docs/agents/issue-tracker.md`):
1. **Spec:** what the change is for and how it is tested.
2. **Tickets:** thin slices, each with its acceptance criteria.
3. **Implementation:** test first.
4. **Review:** against the standards and against the spec.

Small fixes can go straight to a pull request. Bugs and feature requests are issues labeled `bug` or `enhancement`; a feature request says what the platform should do and the smallest version that would help.

## Releasing

1. **Changelog:** on `main` with CI green, move the `Unreleased` entries of `CHANGELOG.md` under the new version and date.
2. **Distribution check:** run `make dist-check`. It builds, installs the wheel in a clean environment, and checks the version and recorded commit.
3. **Tag:** tag the commit `vX.Y.Z` and push the tag. The version comes from the tag (hatch-vcs), and the build records the commit. The push starts the release workflow, whose PyPI job waits for approval in the protected `pypi` environment.
4. **Dry run:** meanwhile, run the release workflow by hand on the tag with target `testpypi`, approve it in the protected `testpypi` environment, then install from TestPyPI in a fresh environment and check the version, the recorded commit and the README's quickstart. (It must run from the tag: TestPyPI, like PyPI, refuses the local versions an untagged commit builds.)
5. **Publish:** approve the waiting PyPI job; it publishes through trusted publishing. Then `pip install barnet` in a fresh environment repeats the step 4 check.
6. **Docs:** check that Read the Docs built `main` and the tag, and that `stable` points to the tag.
