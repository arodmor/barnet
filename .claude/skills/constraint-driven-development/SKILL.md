---
name: constraint-driven-development
description: Keeps the project's quality bar written down with numbers (CONSTRAINTS.md) and stops it being quietly lowered. Use before writing code, when a check fails and the cheap road to green is tempting (a suppression, a skipped test, a loosened threshold, a stub), when adding or changing a quality gate, or when a diff touches CONSTRAINTS.md, the Makefile checks or test assertions.
---

# Constraint-Driven Development

The other skills describe what good looks like. This one keeps **this project's** bar as a written contract with numbers, `CONSTRAINTS.md`, that outlives the session and is checked mechanically. An agent writes more in an afternoon than anyone reads that week, so the judgment has to live in checks that run around the loop and fire close enough to the work that the agent fixes its own output.

`CONSTRAINTS.md` is the canonical source. The `Makefile` targets mirror it; if they drift, the file wins.

## Before writing code

Read `CONSTRAINTS.md`. Know which checks run at which stage:

- `make check-fast` after every edit: format, lint, types.
- `make check` before claiming a task done: `check-fast`, tests with coverage, and the floor guard (`scripts/floor_guard.py`).

## When a check fails

Fix the code. A red check has a cheapest road to green, and every one of these lowers the bar:

1. **The threshold moved**: a number in `CONSTRAINTS.md` loosened, or a rule removed.
2. **A test got easier**: `pytest.mark.skip`/`xfail` added, a test file deleted, assertions removed from a test that stayed, a tolerance widened without a derivation.
3. **A checker got silenced**: `# noqa`, `# type: ignore`, `# pyright: ignore`, `# pragma: no cover`. Allowed only with a `reason: …` on the same line, and the reason must be true.
4. **Work is unfinished**: `raise NotImplementedError`, `TODO`, `except …: pass`, a stub standing in for the implementation.
5. **An exception appeared**: a new row in the Exceptions table nobody discussed.

The floor guard catches the mechanical forms of these in the diff. Tightening the bar is silent; loosening it is loud. If a constraint is genuinely wrong, say so to the user and propose the change; never change it in the same commit as the code that was failing it.

## When adding or changing a constraint

- **Every number has a stated reason**, in the same row. A threshold without a rationale gets deleted by the next person who hits it.
- **Every row names the command** that produces the verdict. A number with no command is an aspiration, not a constraint.
- **Prove the gate works**: run it against a deliberate violation and a clean control; the violation fails, the control passes, a tool error fails too.
- **Cost decides placement.** Anything over a few seconds stays out of `check-fast`.
- **No number in mind? Ratchet**: record today's value in "Measured, not yet enforced" with a direction (must not fall / must not grow), and compare against that instead of an aspiration.
- **Exceptions** carry an owner and an expiry date (default 90 days).
- **Keep an outside opinion.** Checks judged only by our own tests are circular; numbers reproduced from published papers and independent-method agreement (see the `scientific-code` skill) are the external anchors.

## Red flags

- A threshold relaxed instead of the code fixed
- `CONSTRAINTS.md` changed in the same commit as the feature that was failing it
- A suppression whose `reason:` restates the error instead of justifying it
- A slow check moved into `check-fast`, followed by people skipping it
- A constraint with a number but no command

<!-- Adapted from addyosmani/agent-skills@e997ac5 (MIT): Python tooling, barnet files, interview and web dimensions removed. See ../THIRD_PARTY_NOTICES.md -->
