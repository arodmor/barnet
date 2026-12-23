# Third-party notices

Most skills in this directory are copied from two MIT-licensed repositories and adapted to barnet (decision D-P2, `design/06_engineering_practice.md`). Upstream changes are synced deliberately, not automatically; record each sync here.

Skills written for barnet (no upstream): `scientific-code`.

## mattpocock/skills

Source: https://github.com/mattpocock/skills, commit `6f7f783` (2026-11-25).

| Here | Upstream | Status |
|---|---|---|
| `grilling` | `skills/productivity/grilling` | unmodified |
| `grill-with-docs` | `skills/engineering/grill-with-docs` | unmodified |
| `domain-modeling` | `skills/engineering/domain-modeling` | adapted |
| `codebase-design` | `skills/engineering/codebase-design` | adapted |
| `tdd` | `skills/engineering/tdd` | adapted |
| `two-axis-review` | `skills/engineering/code-review` | adapted |
| `diagnosing-bugs` | `skills/engineering/diagnosing-bugs` | adapted |
| `improve-codebase-architecture` | `skills/engineering/improve-codebase-architecture` | adapted |
| `to-spec` | `skills/engineering/to-spec` | adapted |
| `to-tickets` | `skills/engineering/to-tickets` | adapted |
| `implement` | `skills/engineering/implement` | adapted |
| `retro` | `skills/engineering/retro` | adapted |
| `writing-for-agents` | `skills/productivity/writing-for-agents` | unmodified |
| `handoff` | `skills/productivity/handoff` | adapted |

Common adaptations:
- TypeScript examples rewritten in Python with barnet cases.
- GitHub Issues through `gh api` (`docs/agents/issue-tracker.md`) instead of `/setup-matt-pocock-skills`.
- `design/README.md` as the decision log instead of `docs/adr/`.
- `make check-fast` / `make check` as the check commands.
- Cloud-session file locations (`handoff`, `improve-codebase-architecture`).
- `code-review` renamed `two-axis-review` to avoid the harness's built-in `/code-review`.
- Dropped: the Codex `agents/openai.yaml` files and the human-in-the-loop script of `diagnosing-bugs`.

```
MIT License

Copyright (c) 2026 Matt Pocock

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## addyosmani/agent-skills

Source: https://github.com/addyosmani/agent-skills, commit `e997ac5` (2026-11-23).

| Here | Upstream | Status |
|---|---|---|
| `constraint-driven-development` | `skills/constraint-driven-development` | adapted and condensed (Python tooling, our files; interview and web dimensions removed) |
| `doubt-driven-development` | `skills/doubt-driven-development` | adapted and condensed (barnet triggers; CLI cross-model step replaced by an optional manual review) |
| `scripts/floor_guard.py` (repo root) | `skills/constraint-driven-development/references/floor-guard.md` | reimplemented in Python |

```
MIT License

Copyright (c) 2025 Addy Osmani

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
