---
name: scientific-code
description: Correctness rules for barnet's numerical, stochastic and statistical code. Use when writing or reviewing solvers, evaluators or simulators, choosing a tolerance or an expected value for a test, writing a test that involves randomness or a statistical comparison, adding a reproducibility-relevant feature (seeds, configs, provenance), or turning a numerical observation into a claim.
---

# Scientific Code

Research code serves truth, not convenience: a wrong number that looks plausible is the worst failure. These rules decide where expected values come from, how close is close enough, and how randomness stays reproducible. They apply on top of `CODING_STANDARDS.md`.

## Expected values: from an independent source

An expected value must be able to disagree with the code. In order of preference:

1. **A published number**: a figure or example from a paper (Talamàs's Markets W, M′, M″; `design/04 §2.9`). Cite it in the test name or docstring.
2. **A hand-worked example** on a market small enough to solve on paper ($K_{1,1}$, a star, a path), with the derivation in the docstring.
3. **A second, independent method**: Algorithm A against value iteration, the evaluator against the simulator, exact rationals against floats. The two must not share the code under test.
4. **A property that must hold**: a stated proposition (Talamàs Props 2.3–2.5, Cor. 3.2/3.6) as a hypothesis test over random markets.

Recomputing the expected value with the formula the code uses is tautological. That is never acceptable.

## Tolerances

- **Exact when possible.** Values that are rational in the inputs are tested in exact rational arithmetic (`fractions.Fraction`), including tie detection.
- **Otherwise, derive the tolerance and state it.** A fixed point solved to `tol` has error bounded by `tol / (1 - chi)` (contraction modulus `chi`); a number read off a paper's figure is good to its printed precision. Write the derivation next to `pytest.approx(..., abs=...)`. No unexplained `1e-6`.
- **Never widen a tolerance to make a test pass.** Find out why it fails.

## Randomness

- **No global RNG.** Every stochastic function takes a `numpy.random.Generator` argument. Nothing calls `default_rng()` without a seed, and nothing uses `random` or `np.random.*` module functions.
- **Draws come from named random streams** (`barnet.rng.stream(run_seed, name)`). The name is hashed into a `SeedSequence` spawn key, so a run is reproducible from its config alone, streams are independent, and neither the order of requests nor adding a stream changes existing draws. This is why it uses explicit keys rather than order-dependent `SeedSequence.spawn`.
- **Paired comparisons share randomness**: arms that differ in one factor ($k$, the boundary rule) use the same network, types and seeds (common random numbers).

## Statistical tests

Comparing a simulation to an exact value or to another simulation is a hypothesis test, and a test suite runs it thousands of times:

- **Fix the seed**, so the test is deterministic and a failure is reproducible.
- **Derive the tolerance from the sampling distribution** (for example, a binomial or CLT bound at a stated false-failure probability such as 1e-6), and write it down.
- **Size the sample to the tolerance**, not the other way round.
- **Check that the test can fail**: run it once against a deliberately wrong expectation.

## Claims are not tests

A numerical check of a conjecture (a convergence bound or a sign pattern) is evidence, not a theorem. Mark such tests `conjecture_check` and name the conjecture. Record what they show in the project's conjecture register (for example `analytical/conjectures.md` in a research project) as `numerical` or `simulation` evidence; never state the claim as fact in code comments or docs. If a conjecture check fails, that is a research finding: report it, don't "fix" the test.

## Reproducibility

Every result that leaves a session (a figure, a table, a number in a note) is regenerable from stored run IDs: the config, the seed, the git commit and the package versions are recorded with it (`design/05 §3.2`).

## Names

Code names match `docs/notation.md` exactly (`rho`, `chi`, `z`, `pp`, `bp`, `q`, `delta`). A new symbol goes into `notation.md` first, and its domain term into `GLOSSARY.md`.
