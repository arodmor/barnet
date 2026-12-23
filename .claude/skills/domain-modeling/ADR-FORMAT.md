# Decision Record Format

barnet's decision records (its ADRs) are rows in the decision tables of `design/README.md`, grouped by area and numbered `D-<area><n>` (D-T…, D-S…, D-E…, D-P…). The reasoning behind a row lives in the design document it points to.

## Template

```md
| D-X<n> | {Question, in a few words} | **{Decision in bold.}** {1-3 sentences: context and why. Point to the design document section.} |
```

That's it. The value is in recording *that* a decision was made and *why*, not in filling out sections. Superseded decisions stay in the table, marked with the date and the decision that replaced them.

## When to offer one

All three of these must be true:

1. **Hard to reverse**: the cost of changing your mind later is meaningful
2. **Surprising without context**: a future reader will look at the code and wonder "why on earth did they do it this way?"
3. **The result of a real trade-off**: there were genuine alternatives and you picked one for specific reasons

Decisions are the maintainer's. A session proposes, with a recommendation; it records a row only after the maintainer has decided.

### What qualifies

- **Architectural shape.** "Custom core with market and bilateral protocol layers" (D-E1, D-E5).
- **Modeling choices the code depends on.** "Talamàs's single-offer protocol is the baseline step" (D-T1).
- **Technology choices that carry lock-in.** "NegMAS only behind an optional adapter" (D-E2).
- **Boundary and scope decisions.** The explicit no-s are as valuable as the yes-s.
- **Deliberate deviations from the obvious path.** Anything where a reasonable reader would assume the opposite.
- **Rejected alternatives when the rejection is non-obvious**, so nobody re-proposes them in six months.
