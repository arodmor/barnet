---
name: doubt-driven-development
description: Subjects a non-trivial claim or decision to a fresh-context adversarial review before it stands. Use before asserting a property the type checker and tests cannot verify (an invariant, a convergence or equivalence claim, "this matches the paper"), before recording a result as evidence in conjectures.md, when choosing a design under uncertainty, or when the user asks to stress-test a plan, proof sketch or derivation.
---

# Doubt-Driven Development

A confident answer is not a correct one. Long sessions quietly turn assumptions into "facts". Doubt-driven development materializes a fresh-context reviewer, biased to **disprove**, before a non-trivial output stands. It is an in-flight posture, not the final review (`two-axis-review` is that).

## When it applies

A claim or decision is **non-trivial** when at least one holds:

- It asserts something the type checker and the tests cannot verify: an invariant, an equivalence (simulator ≡ evaluator), a bound, convergence, agreement with a paper
- It will be recorded as evidence or a result (a project's conjecture register or its results)
- It crosses an extension point (`design/05 §3.1`) or changes a contract
- Its correctness depends on context a future reader cannot see

It does not apply to mechanical edits, clear user instructions, summaries of existing code, or one-line changes with obvious correctness. When TDD applies, the failing test from the red step *is* the doubt step for behavioral claims.

## The cycle

1. **CLAIM.** Write the claim and why it matters in two or three lines. If you cannot, you have a vibe, not a decision.
2. **EXTRACT.** Isolate the smallest reviewable unit: the **artifact** (the diff or function; the derivation; the proposal in 3–5 sentences) and the **contract** it must satisfy (the spec, the theorem statement, the design rule). Strip your reasoning, keep the evidence, including anything that contradicts the claim. Too big to hold in one read? Decompose first.
3. **DOUBT.** Spawn a fresh-context sub-agent with ARTIFACT + CONTRACT only, never the CLAIM (handing over your conclusion biases it toward agreement), and this prompt verbatim:

   ```
   Adversarial review. Find what is wrong with this artifact.
   Assume the author is overconfident. Look for:
   - Unstated assumptions
   - Edge cases not handled (empty markets, ties, degenerate parameters, δ → 1)
   - Hidden coupling or shared state
   - Ways the contract could be violated
   - Conventions this might break (CODING_STANDARDS.md, docs/notation.md)
   - Failure modes under unexpected input
   Do NOT validate. Do NOT summarize. Find issues, or state explicitly
   that you cannot find any after thorough examination.

   ARTIFACT: <artifact>
   CONTRACT: <contract>
   ```

4. **RECONCILE.** The reviewer's output is data, not a verdict. Re-read the artifact against each finding and classify, first match wins:
   1. *Contract misread*: the contract was unclear. Fix the contract, re-run.
   2. *Valid and actionable*: change the artifact, re-loop.
   3. *Valid trade-off*: real but not worth fixing. Record the trade-off where the user will see it.
   4. *Noise*: correct under context the reviewer lacked. Ask whether that context belongs in the contract.
5. **STOP** when a cycle returns only trivial or known findings, after 3 cycles (escalate to the user rather than grinding a fourth), or when the user says to proceed. Substantive findings after 3 cycles are information about the artifact.

## Outside opinion

For high-stakes artifacts (a proof sketch, solver correctness, the statistical design of an experiment), offer the user a manual external review: you write the adversarial prompt with ARTIFACT + CONTRACT to a file, and they take it to another model or a colleague. Offer it; the user decides.

## Red flags

- Reviewer prompted with "is this good?" instead of "find issues"
- The CLAIM or your reasoning passed to the reviewer
- Findings rubber-stamped, or dismissed without re-reading the artifact
- Two or more cycles with substantive findings and none classified actionable: you are validating, not doubting
- Doubt run only after committing

<!-- Adapted from addyosmani/agent-skills@e997ac5 (MIT): barnet triggers, CLI cross-model step replaced by an optional manual review, persona references removed. See ../THIRD_PARTY_NOTICES.md -->
