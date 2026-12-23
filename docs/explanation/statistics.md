# The statistical methodology

Most of barnet's numbers carry no sampling noise: an exact evaluation of one market is
exact. Noise enters in two places: across **market draws** (random topologies and
types, one per replication), and within **simulated runs**. This page says how barnet
handles each, so that a result can be reported with honest uncertainty.

## Replications are the units

An experiment's replications are its independent units. Each replication draws a run
seed from the experiment seed, and from it every random choice of the run: the network,
the types, the proposers (each from its own named stream, so adding a stream never
changes another's draws).

Under the default **common pairing**, all grid points of a replication share its run
seed, so they play the same market: common random numbers. Differences between arms are
then paired, and much less noisy than differences between independent markets. Under
**independent pairing**, each grid point draws its own seeds.

## Means and differences

{func}`barnet.analysis.summarize` reports, along a swept axis:

- each arm's **mean** over replications, with a Student $t$ interval;
- each arm's **difference** from a baseline arm, formed replication by replication
  and then averaged (a paired $t$ interval, clustered by replication) under common
  pairing, or with **Welch's** interval under independent pairing.

A replication in which a metric is undefined (a price moment without trades) is left
out and counted as missing; values are never imputed. Intervals are at 95%.

Several comparisons at once need a multiplicity adjustment before any one is read as a
finding. The collapse test ({func}`barnet.analysis.collapse_test`) applies Holm's
step-down procedure across its contrasts.

## Simulated runs

A run with a `simulation` block is played in several independent **chains** on the same
market, and:

1. a common **warm-up** is discarded (MSER-5 on a per-period series, the largest over
   the chains, or a fixed number of periods);
2. every metric is **estimated on the pooled** post-warm-up periods of all chains;
3. each chain's periods are cut into **batches**; the spread of the batch estimates
   gives the 95% interval's half-width, centered on the pooled estimate, and the
   chains give **split-$\hat R$**;
4. the run stops when the target metric's half-width and $\hat R$ meet the
   **precision target** ($\hat R \le 1.1$ by default); otherwise the periods double, up
   to a maximum, and a run that reaches it is flagged.

The point estimate is the pooled one, not the mean of the batch estimates, because a
nonlinear metric (a price variance) is biased in short batches, and the bias can
exceed the interval's half-width (as barnet's coverage validation found). The threshold 1.1 for $\hat R$ reflects that
$\hat R$ is computed from a fixed number of batch estimates, so its own noise does not
shrink with the run.

**Only smooth columns get intervals**: rates, means, variances, signed gaps, and
decompositions under a partition fixed by the market. For a distance or an absolute
value, the batch values are biased upward near a kink (a W1 of 0) and their spread is
not the estimate's standard error; such columns keep their estimate without an interval
and cannot be a precision target.

## Validating the intervals

A simulated experiment of stationary agents has an **exact twin**: the same design,
evaluated exactly. {func}`barnet.analysis.coverage` checks that about 95% of the
simulated intervals cover the exact values, reports the observed share with a
Clopper-Pearson interval, and flags a metric whose coverage falls short.

**Cross-checks** compare a share of exact runs with a simulation of them, statistic by
statistic, within a Bernstein bound that holds at any sample size. Each comparison fails
by chance with probability at most $10^{-6}$, so a failure points to a disagreement
between the evaluator and the simulator.

## Sensitivity analysis

In a sampled experiment, the sensitivity indices are those of the **replication mean**
at each sample point: the expected metric, not one market draw. Sobol indices (S1, ST)
and Morris's mu\* carry 95% bootstrap intervals. The **noise share**, estimated from
split halves of the replications, says how much of the indices' variance market draws
alone would produce; an arm above the threshold (0.1 by default) is flagged.

## What not to conclude

- An interval describes the experiment's own population of markets (its topology, size,
  type distribution and $\delta$), not markets in general.
- A pattern seen in some experiments is evidence for a conjecture, not a result. Its
  evidence line cites the experiment, so the claim can be traced and rerun.

## In the design record

- [The simulation engine](https://github.com/arodmor/barnet/blob/main/design/05_simulation_engine.md):
  the experiment layer, simulated runs and sensitivity analysis.
- [Engineering practice](https://github.com/arodmor/barnet/blob/main/design/06_engineering_practice.md)
  and the project's scientific-code rules for tolerances, seeds and statistical tests.
