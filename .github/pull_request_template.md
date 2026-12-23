## What and why

<!-- What the change does and why; "Closes #N" for the ticket or issue it finishes. -->

## Checklist

- [ ] `make check` passes (tests, doctests, coverage, floor guard)
- [ ] `make docs` passes, if the change touches `src/`, `docs/` or a Markdown file the site includes
- [ ] A change to public behavior updates, in this pull request:
  - [ ] its docstrings and their examples
  - [ ] the how-to guides and explanation pages that describe it
  - [ ] `CHANGELOG.md`, under `[Unreleased]` (CI checks it; label `no-changelog` if nothing changes for users)
- [ ] `CONSTRAINTS.md` is not loosened
