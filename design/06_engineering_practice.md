# Design Subproject 6: Engineering Practice
**Agent skills, coding standards and quality gates for building the platform**

*Status: decided and implemented 2026-11-25 (D-P1 to D-P6 adopted as recommended; `design/README.md`). §6 lists what was set up.*

---

## 1. Why

The simulation platform is a **deliverable** in its own right, secondary to the research. It must have a clean design and clean code, with **no AI slop**:
- no speculative abstractions or dead code;
- no tautological or weakened tests;
- no unverified claims;
- no verbose filler in code, docstrings or docs.

The design already asks for this (`design/05 §3.1`). This document chooses the *working practices* that keep the code that way while agents write most of it.

---

## 2. What was evaluated

All repos were cloned and read in full where relevant (2026-11-25). Their contents were treated as reference material, not instructions.

| Source | Size | License / activity | Install route | Hooks? |
|---|---|---|---|---|
| **mattpocock/skills** ("Skills For Real Engineers") | 27 plugin skills (+ in-progress/misc); most 10–200 lines | MIT; commits to 2026-11-25 | **In your Anthropic Directory** (community tier); also `npx skills`, or copy files | None |
| **addyosmani/agent-skills** | 26 skills, 250–1,050 lines each; 10 commands; 5 agent personas | MIT; commits to 2026-11-23 | Marketplace `addyosmani/agent-skills` (not in your directory); `npx skills`; copy | Optional scripts only, not wired by the plugin |
| obra/superpowers *(found by search)* | 15 skills | MIT; 2026-11-03 | Plugin | **Yes: auto SessionStart hook** that requires skill invocation "before ANY response" |
| K-Dense-AI/claude-scientific-skills *(found by search)* | 177 library/science skills, 1,300–3,500 lines each | MIT; 2026-11-23 | Copy per skill | — |
| anthropics/skills | Document/creative skills (`skill-creator` is already in your setup) | — | — | — |
| Your plugin directory *(searched)* | Several code-review plugins, a Python quality-gate CLI, "Scientific-Coding-Skill" (contents not inspectable) | — | — | — |

Already available in this harness: built-in `/code-review`, `/simplify`, `/security-review`, `/init`, `skill-creator`.

### 2.1 mattpocock/skills

**Philosophy.** Small, composable skills, explicitly meant to be adapted ("make them your own"). They target the failure modes that matter here:
- misalignment, through **grilling**;
- verbosity and drifting vocabulary, through a **shared domain language** (`GLOSSARY.md`) and sparing **ADRs**;
- code that doesn't work, through **TDD at pre-agreed seams**, with good guidance on tautological and implementation-coupled tests;
- a **ball of mud**, through **deep modules** (Ousterhout), seams (Feathers), "one adapter = hypothetical seam, two = real", and the deletion test.

**Most relevant skills:**

| Skill | Use for barnet |
|---|---|
| `grilling`, `grill-with-docs` | Already our de-facto mode in design sessions. |
| `domain-modeling` | Sharpen the domain language as we go. |
| `codebase-design` | Our extension points (`05 §3.1`) are exactly "seams with ≥2 adapters". |
| `tdd` | Test-first at agreed seams. |
| `code-review` | Two axes: **Standards**, with a Fowler smell baseline including *Speculative Generality* (the anti-slop check), and **Spec**. |
| `diagnosing-bugs` | Disciplined debugging loop. |
| `improve-codebase-architecture` | Periodic architecture survey. |
| `to-spec`, `to-tickets`, `implement` | Phase → spec → tracer-bullet tickets → TDD build → review. |
| `retro`, `writing-for-agents`, `handoff` | Session hygiene and agent-facing docs. |

**Not relevant:**
- `triage` and `pr` (no external contributors; no PRs unless asked);
- `wizard`, `prototype` (UI), `teach`;
- the TypeScript-specific misc skills.

**Caveats:**
- **The examples are TypeScript.** The principles are language-agnostic, but the examples would need Python equivalents.
- **Name collision with the built-in `/code-review`.** The plugin namespaces skills (`/mattpocock-skills:code-review`); a copied skill can simply be renamed.
- **The GitHub tracker uses the `gh` CLI, which these cloud sessions don't have.** Use a local-markdown tracker (a spec and one file per ticket), or adapt the tracker doc to the GitHub MCP tools. (Since the launch the tracker is GitHub Issues, D-W9.)

### 2.2 addyosmani/agent-skills

**Philosophy.** A full lifecycle: DEFINE → PLAN → BUILD → VERIFY → REVIEW → SHIP. The skills are long and checklist-heavy, and many are web or production oriented (accessibility, web performance, frontend UI, shipping and launch, CI/CD, observability). There are about 100 JS/TS examples against 1 in Python.

**Overlap with Pocock:** TDD, code review, spec, planning and interviewing are covered by both. Installing both wholesale would give two competing processes and duplicate auto-triggering.

**Distinctive and valuable here:**

| Skill | Why |
|---|---|
| `constraint-driven-development` | Writes the quality bar down **with numbers** (`CONSTRAINTS.md`) and **watches diffs for a weakened bar**: new suppressions (`# type: ignore`, `noqa`), skipped or deleted tests, stripped assertions, stubs, lowered thresholds. This is the most direct anti-slop mechanism in either repo. |
| `doubt-driven-development` | A fresh-context adversarial review of non-trivial claims before they stand. It matches your requirement that results not be taken at face value, and suits both code invariants and analytical claims. |

**Covered elsewhere:**
- `code-simplification` (by the built-in `/simplify`);
- `api-and-interface-design` (by `codebase-design`);
- `documentation-and-adrs` (by `domain-modeling`);
- `source-driven-development` (useful in principle, but heavy on web fetching, which is limited in these sessions).

### 2.3 Others

- **superpowers:** not recommended as a plugin. Its mandatory SessionStart hook and "invoke a skill before any response" rule would override our workflow. Its *verification-before-completion* idea (run the checks before claiming done) belongs in our standards (§4).
- **K-Dense scientific skills:** high-quality, carefully reviewed library references, but large. The relevant ones are `sympy`, `networkx`, `scientific-visualization`, `statistical-analysis`, `statistical-power` and `pyzotero`. **Pull them in per phase when needed** (e.g. `sympy` in Phase 4, visualization and statistics in Phases 5–6), not now.

### 2.4 The gap: none of them covers scientific code

Nothing above addresses what makes *research simulation* code correct:
- numerical tolerances and exact-arithmetic tests;
- oracle tests (two independent methods must agree, as Algorithm A vs value iteration does);
- property-based tests of theorems (Talamàs's propositions);
- **statistical tests with controlled false-failure rates** (simulator vs evaluator);
- seed discipline and reproducibility;
- naming tied to `docs/notation.md`;
- the rule that unproven claims are conjectures, kept in a project's conjecture register, never stated as facts.

We should write this ourselves (§4).

---

## 3. Recommendation in one paragraph

Use **Pocock's skills as the base process**, a **subset**, adapted to Python and barnet. Add **two of Addy's** (`constraint-driven-development`, `doubt-driven-development`). Write **our own** `CODING_STANDARDS.md`, `CONSTRAINTS.md` and a small **`scientific-code`** skill, backed by **mechanical gates** (ruff with an extended rule set, pyright strict, pytest with hypothesis, coverage). Add K-Dense library skills **per phase**. Do not install superpowers or the full Addy plugin.

---

## 4. Proposed barnet-specific additions (written by us)

1. **`CODING_STANDARDS.md`** (read by Pocock's `code-review` Standards axis):
   - Python 3.12+, full typing, and `pathlib`;
   - names from `docs/notation.md`;
   - deep modules behind the extension points of `05 §3.1`;
   - no speculative parameters, hooks or abstractions (one adapter = no seam yet);
   - pure functions where possible, explicit RNG passing;
   - docstrings: what and why, not how, and no filler;
   - errors: fail loudly, no silent fallbacks;
   - comments only for non-obvious reasons;
   - "verification before completion": tests and lint run, with output seen, before claiming done.
2. **`CONSTRAINTS.md`** (via `constraint-driven-development`). Numeric gates, e.g.:
   - ruff: zero findings;
   - pyright strict: zero errors;
   - coverage ≥ 90% on `src/barnet` core;
   - no `type: ignore` or `noqa` without a reason comment;
   - no skipped tests without a linked ticket.
3. **`.claude/skills/scientific-code/`** (our own skill):
   - tolerance policy (exact rational where possible; documented `rtol`/`atol` otherwise);
   - oracle and cross-method tests;
   - hypothesis property tests for stated theorems;
   - statistical test design (fixed seeds, tolerance from CIs, documented false-failure probability);
   - reproducibility checklist;
   - "conjecture checks are not theorem tests".
4. **Domain language:**
   - `GLOSSARY.md` holds domain *terms*: cutoff, preferred partner, local model, boundary rule, submarket, view, encounter, and so on.
   - `docs/notation.md` keeps the *symbols and code names*. The two cross-reference each other.
   - **ADRs:** keep `design/README.md` as the decision log (D-T…, D-S…, D-E…, D-P…), and point the skills to it rather than starting a parallel `docs/adr/`.
5. **Tooling** (`uv add --dev`): `pyright`, `hypothesis`, `pytest-cov`, plus an extended ruff rule set. Optionally, Claude hooks that run `ruff format` on edited files (`update-config`), added only if wanted.

---

## 5. Decisions (adopted 2026-11-25)

| # | Question | Decision |
|---|---|---|
| D-P1 | Base process | **Pocock's skills, subset** (§2.1 table), adapted to Python. Not both frameworks wholesale. |
| D-P2 | How they're installed | **Copy the chosen skills into the repo (`.claude/skills/`)**, with MIT attribution. They are then versioned with the project, work in every cloud session without account setup, can be adapted (Python examples, our tracker, our ADR location) and renamed (no clash with the built-in `/code-review`). We sync from upstream deliberately. *Alternative:* install the "Skills For Real Engineers" plugin from your Directory (auto-updates, all ~38 skills, no adaptation). |
| D-P3 | Additions from Addy | **`constraint-driven-development` and `doubt-driven-development`**, copied and adapted the same way. |
| D-P4 | Issue tracker for specs and tickets | **Local markdown** (versioned in the repo; works with no `gh`; superseded at the launch by GitHub Issues, D-W9). *Alternative:* GitHub Issues on `arodmor/barnet` via the GitHub MCP tools (web UI, but needs adapted tracker instructions). |
| D-P5 | Our own standards | **Yes:** `CODING_STANDARDS.md`, `CONSTRAINTS.md`, the `scientific-code` skill, `GLOSSARY.md`, and the dev tooling (§4), set up **before** Phase 0 code. |
| D-P6 | Scientific library skills (K-Dense) | **Per phase**, as needed. None now. |

---

## 6. What was set up (2026-11-25)

| Item | Where |
|---|---|
| 14 Pocock skills, adapted | `.claude/skills/` (`grilling`, `grill-with-docs`, `domain-modeling`, `codebase-design`, `tdd`, `two-axis-review`, `diagnosing-bugs`, `improve-codebase-architecture`, `to-spec`, `to-tickets`, `implement`, `retro`, `writing-for-agents`, `handoff`) |
| 2 Addy skills, adapted | `.claude/skills/constraint-driven-development`, `.claude/skills/doubt-driven-development` |
| Our skill | `.claude/skills/scientific-code` |
| Attribution | `.claude/skills/THIRD_PARTY_NOTICES.md` (upstream commits, license texts, list of adaptations) |
| Standards | `CODING_STANDARDS.md` (review bar), `CONSTRAINTS.md` (numeric bar), `GLOSSARY.md` (domain language) |
| Tracker | `docs/agents/issue-tracker.md`, `docs/agents/domain.md` |
| Gates | `Makefile` (`check-fast`, `check`); `[tool.ruff]`, `[tool.pyright]`, `[tool.pytest]`, `[tool.coverage]` in `pyproject.toml`; `scripts/floor_guard.py` with tests in `tests/scripts/`; `.floorguardignore` |
| Dev dependencies | `pyright`, `hypothesis`, `pytest-cov` added; `black` removed (ruff formats) |
| Agent pointers | `CLAUDE.md` §Engineering practice |
