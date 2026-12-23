---
name: implement
description: "Implement a piece of work based on a spec or set of tickets."
disable-model-invocation: true
---

Implement the work described by the user in the spec or tickets.

If the user passes a ticket reference, read the issue and its comments from the tracker (`docs/agents/issue-tracker.md`) and state its title before starting. Set its status to `in-progress`. If the reference is ambiguous, ask.

Call the Skill tool with "tdd" where possible, at pre-agreed seams.

Run `make check-fast` and the relevant test file regularly. Run `make check` once at the end and read its output before claiming the work is done.

Once done, call the Skill tool with "two-axis-review" to review the work.

Tick the ticket's acceptance criteria in its body, comment what was done and found, and commit your work to the current branch. The pull request says `Closes #N`, so merging closes the ticket.

<!-- Adapted from mattpocock/skills@6f7f783 skills/engineering/implement (MIT). See ../THIRD_PARTY_NOTICES.md -->
