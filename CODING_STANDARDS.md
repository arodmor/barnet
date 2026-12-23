# Coding Standards

The judgment calls a reviewer checks (`two-axis-review`, Standards axis). Anything mechanical is enforced by a tool instead (`CONSTRAINTS.md`: ruff, pyright strict, coverage, the floor guard), so it is not repeated here. Numerical, stochastic and statistical code also follows `.claude/skills/scientific-code/SKILL.md`.

The platform is a deliverable: code a careful human expert would be glad to maintain, with nothing that only exists because an agent wrote it.

## Design

- **Deep modules at the extension points.** Behavior sits behind the interfaces of `design/05 §3.1`; each interface stays small, and callers and tests cross the same seam (`codebase-design` skill).
- **No speculative generality.** No parameter, hook, abstraction or config option without a current caller. One implementation means no seam yet; the second implementation creates it.
- **Pure core, effects at the edge.** Solvers, evaluators and agents' decision rules are pure functions of their inputs. File I/O, clocks and process pools live in `experiments/` and the CLI.
- **Explicit inputs.** Randomness (`numpy.random.Generator`), configuration and collaborators are passed in, never read from globals or the environment inside the core.
- **Data as types.** Domain concepts get their own small frozen types (a `Market`, an `Encounter`) rather than traveling as tuples, dicts or loose primitives.
- **Immutable by default.** Frozen dataclasses or Pydantic models; mutation only where a simulator's state demands it, and contained there.

## Naming and language

- Domain names come from `GLOSSARY.md`; mathematical names from `docs/notation.md`, exactly (`rho`, `chi`, `pp`). A concept missing from both is added there before it is named in code.
- A name says what a thing is or does, not how it is implemented (`cutoffs`, not `run_value_iteration_loop`).
- **US English** everywhere: code, configuration fields, docs, specs, reports and commit messages (`neighbor`, `behavior`, `analyze`, `modeling`). Titles of cited works and proper names keep their own spelling (decided 2026-11-28).

## Docstrings and comments

- Public modules, classes and functions have numpy-style docstrings that state **what and why**: the contract, units, invariants, error modes, and the source (paper, section, equation) for anything from the literature.
- Docstrings do not narrate the implementation, repeat the signature, or pad ("This function is used to…").
- Comments explain a non-obvious *reason* (a derivation, a cited result, a numerical trap). Code that needs a comment to say *what* it does gets rewritten instead.
- No commented-out code, no changelog comments, no "added by" notes. Git is the history.
- Docstrings follow numpydoc: a one-line summary, then Parameters, Returns (or Yields) and Raises; a class's constructor arguments (a dataclass's or model's fields) are its Parameters. Types are in the signature, not repeated. `make docs` validates every public docstring.

## Errors

- Fail loudly at the point of violation, with a message naming the violated condition and the offending value.
- No silent fallbacks, no broad `except`, no returning sentinel values for errors. Validate inputs at the boundary (configs, file loads); trust types inside.
- Non-generic inputs the theory excludes (ties under Talamàs's Assumption 1.1) are detected and reported, never silently resolved.

## Tests

- Tests verify behavior through public interfaces, one behavior per test, named as a specification (`test_mutually_preferred_pair_trades_at_rubinstein_cutoff`).
- Expected values come from an independent source (`scientific-code`); no tautological tests, no mocks of our own modules.
- A bug fix lands with a regression test at a seam that reproduces it, or a note saying why no such seam exists.

## Scope and change hygiene

- A change does one thing. Refactors, behavior changes and formatting go in separate commits.
- Delete dead code when you find it; don't leave it for later.
- **Documentation is part of the change.** A change to public behavior (a name in a public namespace's `__all__`, a configuration field, a command or an option) updates, in the same pull request: its docstrings (and their examples), every how-to or explanation page that describes it, and `CHANGELOG.md`. The review checks it. The docs build, the doctests and the executable how-to guides catch much of what is missed; prose that describes behavior is checked by reading.
- **Verification before completion**: `make check` has run and its output has been read before any claim that work is done, fixed or passing.
