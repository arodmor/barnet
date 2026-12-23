# barnet

## Project type
Python package, managed with uv.

## Commands
- Install package:  `uv add <package>`
- Add dev tool:     `uv add --dev <package>`
- Sync environment: `uv sync`
- Fast checks:      `make check-fast` (format, lint, pyright strict) after every edit
- Full checks:      `make check` (+ tests, coverage, floor guard) before claiming anything is done
- Docs:             `make docs` when a change touches `src/`, `docs/` or a Markdown file the site includes
- Public content:   `make public-content` (no private paths, references, conjecture IDs, PDFs or large files)
- Run tests:        `uv run pytest`
- Format code:      `uv run ruff format .`
- Run script:       `uv run python <script.py>`

## Conventions
- Always use the `uv run` prefix, never bare `python` or `pytest`
- Type hints on all public functions; numpydoc docstrings on all public functions and classes
- Use `pathlib.Path`, not `os.path`
- Variable names in code match `docs/notation.md` exactly
- Commit messages: conventional commits (feat/fix/docs/refactor/test/chore)
- A change to public behavior updates its docstrings, the docs that describe it and `CHANGELOG.md` in the same pull request (`CONTRIBUTING.md`)

## Engineering practice (design/06)
- Read `CONSTRAINTS.md` before writing code. Never weaken it to make a change pass.
- `CODING_STANDARDS.md` is the review bar; numerical, stochastic and statistical code also follows the `scientific-code` skill.
- Domain words come from `GLOSSARY.md`; symbols and code names from `docs/notation.md`; decisions from `design/README.md`.
- Build flow: `/to-spec` → `/to-tickets` → `/implement` (tdd) → `/two-axis-review`. Design: `/grill-with-docs`.
- Specs and tickets are GitHub issues (`docs/agents/issue-tracker.md`). Use `gh api` (REST), not `gh` porcelain.
- Project skills in `.claude/skills/` are vendored and adapted (`THIRD_PARTY_NOTICES.md` there).
- Decisions are the maintainer's: propose with a recommendation, record in `design/README.md` only after a decision.
