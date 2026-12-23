# Issue tracker: GitHub Issues

Specs and tickets for barnet are GitHub issues in `arodmor/barnet` (decision D-W9). The `to-spec`, `to-tickets`, `implement` and `two-axis-review` skills read and write them.

Use `gh api` (REST) for every operation below: `gh issue`, `gh pr` and other `gh` porcelain need GraphQL, which some agent environments refuse.

## Conventions

- **A spec** is an issue labeled `spec`. Its body is the spec, in the `to-spec` template.
- **A ticket** is an issue labeled `ticket`, attached to its spec as a **sub-issue**. One issue per ticket, never one combined issue. Titles start with the ticket's number in dependency order: `01: <title>`.
- **Blocking edges** are written in the ticket's body as `**Blocked by:** #12, #13` (or "None"). That line is the source of truth. A native "blocked by" link may be added as well.
- **Status** is one label at a time:
  - `ready-for-agent`: specified, unblocked once its blockers are closed.
  - `in-progress`: claimed by a session; set before starting work.
  - `needs-info`: blocked on a question for the maintainer, asked in a comment.
  - **Closed as completed**: acceptance criteria ticked, `make check` green, merged. Closing removes the status label.
- **Discussion** goes in comments. A session's notes on what it did and found are a comment on the ticket.
- **Pull requests** say `Closes #N` for the ticket they finish.

## Operations

Set `R=arodmor/barnet`.

- **Publish a spec**: `gh api repos/$R/issues -f title='<title>' -f body=@spec.md -f 'labels[]=spec' -f 'labels[]=ready-for-agent'`.
- **Publish a ticket**: create it the same way with labels `ticket` and `ready-for-agent`, then attach it to the spec with `gh api repos/$R/issues/<spec>/sub_issues -F sub_issue_id=<id>`, where `<id>` is the ticket's numeric `id` from the create response, not its number.
- **Fetch an issue**: `gh api repos/$R/issues/<n>` (body, labels, state) and `gh api repos/$R/issues/<n>/comments`.
- **List a spec's tickets**: `gh api repos/$R/issues/<spec>/sub_issues`.
- **Change status**: `gh api -X DELETE repos/$R/issues/<n>/labels/<old>`, then `gh api repos/$R/issues/<n>/labels -f 'labels[]=<new>'`.
- **Comment**: `gh api repos/$R/issues/<n>/comments -f body=@comment.md`.
- **Close as done**: `gh api -X PATCH repos/$R/issues/<n> -f state=closed -f state_reason=completed` (a merged pull request that says `Closes #N` does this).
- **Frontier**: the spec's open tickets labeled `ready-for-agent` whose blockers are all closed; lowest number first.

Decisions are recorded in `design/README.md`, not in issues; an issue links the decision it relies on.

## Labels

| Label | Color | Description |
|---|---|---|
| `spec` | `5319e7` | A feature's spec; its tickets are sub-issues |
| `ticket` | `1d76db` | One slice of a spec, with acceptance criteria |
| `ready-for-agent` | `0e8a16` | Specified; can start once its blockers are closed |
| `in-progress` | `fbca04` | Claimed; work has started |
| `needs-info` | `d93f0b` | Blocked on a question for the maintainer |
| `bug` | `d73a4a` | Something is wrong |
| `enhancement` | `a2eeef` | A feature request |
| `no-changelog` | `cfd3d7` | Nothing changes for users; the changelog check skips it |
