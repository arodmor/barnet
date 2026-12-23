# Constraints

The quality bar, with numbers. Canonical source for every gate; the `Makefile` mirrors it. Read before writing code; never weaken it to make a change pass (`constraint-driven-development` skill).

Last reviewed: 2026-11-26 (conjecture checks moved to their own target, agreed by the maintainer). 2026-11-29: tests run on four pytest-xdist workers; no threshold changed. 2026-12-02: rows added for the doctests, the docs build, the links and the changelog; none loosened. 2026-12-03: rows for the tutorials' budget and the contract checks; none loosened. 2026-12-23: nine rows reworded for the public repository (plan labels and private names removed); no rule, threshold or row changed. The floor guard reads the rewording as removals, so the pull request that carries it merges with that job red this once, agreed by the maintainer. 2026-12-23: a row for the public-content check; none loosened. 2026-12-23: the Links row's exception for this repository's own links removed after the launch; tightened.

## Floor (always enforced)

Checked on the diff against the merge base by `scripts/floor_guard.py` (`make floor-guard`, part of `make check`).

- No new suppression comment (`# noqa`, `# type: ignore`, `# pyright: ignore`, `# pragma: no cover`) without a `reason: …` on the same line
- No unfinished work in code: `raise NotImplementedError`, `TODO`/`FIXME`, `except …: pass`, stubs
- No test made easier: no added `skip`/`xfail`, no deleted test file, no net loss of assertions in a test file
- No rule removed or threshold loosened in this file, and no new exception row, without the maintainer's agreement
- No secrets in source: keys live in the cloud environment's network secrets. Checked at review, not by the guard; there is no secret scanner in this environment yet.

## Enforced with numbers

| Dimension | Rule | Checked by | Runs at | Why this number |
|---|---|---|---|---|
| Format | Zero files to reformat | `ruff format --check .` | every edit (`make check-fast`) | One style, no diff noise |
| Lint | Zero findings with the configured rule set | `ruff check .` | every edit | The rule set (pyproject) encodes our mechanical standards |
| Types | Zero errors in strict mode | `pyright` | every edit | Full typing is a project convention; strict mode makes it checkable |
| Tests | All pass, except tests marked `conjecture_check` | `pytest -m "not conjecture_check" -n 4` | task end (`make check`) | Anything less is not done. Conjecture checks are evidence about open conjectures, so a failure is a research finding, not a broken build (`scientific-code`; separate target agreed 2026-11-26) |
| Conjecture checks | Run and reported; a counterexample is recorded in the research project's conjecture register, never fixed by loosening the test | `make conjectures` in the research project that declares them | when evidence is gathered | Keeps conjecture evidence reproducible without letting it gate unrelated work |
| Coverage | Line and branch coverage of `src/barnet` >= 90%, measured on `make check`'s tests (conjecture checks excluded) | `pytest -m "not conjecture_check" -n 4 --cov --cov-fail-under=90` | task end | New codebase: high from the start is cheaper than a ratchet later; leaves room for defensive branches |
| Floor | Zero findings | `scripts/floor_guard.py` | task end | See Floor |
| Fast-check time | `make check-fast` at most 10 s | timed by hand at review | review | Slower and it stops being run after every edit |
| Full-check time | `make check` at most 120 s | timed by hand at review | review | Slower and it gets skipped before claiming done |
| Scale | Every `make bench` workload at most 3 s: one run of 1,000 agents with its fully rational reference run (random regular and two-sided small-world markets, d = 4; depths 1 to 4 and ∞; the usual metrics), best of 3 | `make bench BENCH_ARGS='--target 3'` | review (not in CI: timing is noisy there) | Network studies need markets of hundreds to thousands of agents; at a few seconds a run, a study runs in minutes. 1.22 s at the slowest when set, so about 2.5× headroom. Depths beyond 4 are not covered: their cost is open work (agreed 2026-12-03) |
| CI | Every job green on a pull request before it is merged: checks, tests on Python 3.12–3.14, minimum versions, floor guard, distribution | `.github/workflows/ci.yml` | every ready pull request, every push to `main` | A check that depends on an agent remembering to run it is not a check (2026-11-30) |
| Doctests | Every `Examples` section in `src/barnet` runs and matches its output | `pytest --doctest-modules` over `src/barnet` (part of `make check`'s tests) | task end; CI | An example that no longer works misleads every reader who copies it |
| Docs build | Zero warnings, with numpydoc validation of every public docstring, the how-to guides executed and the references generated | `make docs` (`sphinx-build -E -W --keep-going`) | before a pull request; CI job `docs` | Broken references, undocumented parameters and stale guides fail the build instead of reaching readers |
| Tutorials | Every tutorial in `docs/tutorials/` executes without error in at most 60 s | `make docs` (the budget check in `docs/conf.py`, `scripts/docs_tutorials.py`) | before a pull request; CI job `docs` | A tutorial a reader cannot rerun in a minute stops being rerun |
| Contract checks | Every built-in component of every extension point passes its `barnet.testing` check | `tests/test_contracts.py` (part of `make check`) | task end; CI | The checks projects run on their components are the ones barnet's own pass |
| Links | Zero broken links | `make docs-linkcheck` | CI job `docs` | Dead links rot silently |
| Changelog | A ready pull request that changes `src/barnet` also changes `CHANGELOG.md`, unless labeled `no-changelog` (nothing changes for users) | `.github/workflows/changelog.yml` | every ready pull request touching `src/barnet` | Makes part of the definition of done mechanical; the label keeps refactors and internal fixes cheap (2026-12-02) |
| Minimum versions | All tests pass with every direct dependency at its declared lower bound | CI job `minimum-versions` (`uv sync --resolution lowest-direct`) | CI | Declared bounds are claims; this makes them true (SPEC 0 window) |
| Distribution | The built wheel installs cleanly, runs the README quickstart and `barnet --help`, records its commit, and contains only the package | `make dist-check` (`scripts/dist_check.py`) | CI; before a release | Packaging mistakes surface only when installed as a user would |
| Public content | No private path, reference to private material, conjecture ID outside `.public-content-allow`, PDF or file over 1 MiB in the public tree; findings name the rule and the location, never the text | `make public-content` (`scripts/public_content.py`) | every pull request and push to `main` once public (`.github/workflows/public-content.yml`); until then on the exported tree, with every other check (`.github/workflows/export.yml`) | A public repository cannot take a published line back |

External anchors (not judged only by our own tests): numerical tests reproduce numbers published in the source papers (Talamàs 2019, Figs 3 and 5) and agree across independent methods (`scientific-code` skill).

## Measured, not yet enforced

| Metric | Today | Direction |
|---|---|---|
| Test suite time | 4.7 s (127 tests, 2026-11-25); about 50 s (326 tests, 2026-11-26); 115 s serial, 55 s on 4 pytest-xdist workers (600 tests, 2026-11-29) | must not grow beyond the Full-check time budget |
| Docs build time | about 75 s, of which about 45 s run the eight how-to guides (2026-12-02); 136 s from scratch, of which 71 s run the nine tutorials and 44 s the guides (2026-12-03, P3); 189 s from scratch, of which 87 s run the eleven tutorials (T10 9.7 s, T11 7.4 s) and 71 s the fourteen guides (2026-12-03, P3b) | keep the guides on small markets; the build runs on every ready pull request that touches its sources, and `make docs` rebuilds from scratch (`-E`) so the guides always run |
| Conjecture-check time | about 70 s (6 checks, 2026-11-26) | keep `make conjectures` short enough to run whenever evidence is gathered |

## Exceptions

| ID | Rule | Path | Reason | Owner | Expires |
|---|---|---|---|---|---|
