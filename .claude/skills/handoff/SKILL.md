---
name: handoff
description: Compact the current conversation into a handoff document for another agent to pick up.
argument-hint: "What will the next session be used for?"
disable-model-invocation: true
---

Write a handoff document summarizing the current conversation so a fresh agent can continue the work. Cloud containers are ephemeral, so post it as a comment on the issue the work continues (`docs/agents/issue-tracker.md`, "Comment"); with no such issue, save it outside the repository and give the user its path. Durable state belongs in the tracker (status labels, comments) and in `design/README.md` (decisions); the handoff only bridges one session to the next.

Include a "suggested skills" section in the document, naming which skills the next agent should call the Skill tool for.

Do not duplicate content already captured in other artifacts (specs, tickets, `design/`, commits, diffs). Reference them by path or URL instead.

Redact any sensitive information, such as API keys, passwords, or personally identifiable information.

If the user passed arguments, treat them as a description of what the next session will focus on and tailor the doc accordingly.

<!-- Adapted from mattpocock/skills@6f7f783 skills/productivity/handoff (MIT). See ../THIRD_PARTY_NOTICES.md -->
