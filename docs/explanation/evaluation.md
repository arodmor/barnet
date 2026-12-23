# Exact, symbolic and simulated evaluation

barnet computes what happens in a market in three ways. Which one applies depends on
whether the agents' strategies depend on history, and on what the answer is for.

## Why the baseline needs no simulation

With exact replicas and stationary strategies, nothing changes from one period to the
next: each period draws a proposer, whose choice of receiver and offer is fixed, and the
receiver's answer is fixed too. Periods are therefore independent and identically
distributed, and a period's outcome distribution is the mixture, weighted by proposer
probability, of each proposer's offer and its answer. For each agent $i$ with receiver
$r_i$, offer $p_i$ and answer $a_i \in \{0, 1\}$:

$$
\Pr(\text{trade at } p) = \sum_{i:\ a_i = 1,\ p_i = p} q_i,
\qquad
\Pr(\text{rejection}) = \sum_{i:\ a_i = 0} q_i,
$$

and the probability that no offer is made is the rest. The transaction price
distribution $P(G, k)$ is the trade part, renormalized. This holds for depth-$k$ agents
as long as their local models are fixed: the local models decide each agent's strategy,
and the evaluator takes those strategies as given.

## The exact evaluator

{func}`~barnet.evaluate` returns the **period outcome distribution**: each agent's offer
as proposer, the trade, rejection and idle masses (which sum to 1), and the transaction
price distribution with its mean and variance. It costs one solve per agent's local
model and a sum over agents; no sampling, no noise.

It runs in one of two arithmetics, chosen by the run's `arithmetic`:

- **`"float"`** (the default): floating point, with the solver's tie policy at the
  market's type scale;
- **`"exact"`**: fractions throughout. Every input is read as the simplest fraction
  that rounds to it, so the masses and prices are exact and ties are exact ties. Exact
  runs are slower, and serve to check the float ones
  ({func}`barnet.analysis.compare_arithmetic`).

## Symbolic mode

{func}`barnet.symbolic.symbolic_evaluate` returns the same evaluation as closed forms in
the types ($v_b$, $c_s$) and $\alpha$. At the configured market each cutoff system has a
structure, each agent's chosen partner or none; on a fixed structure the cutoff
equations are linear, and their solution is the equilibrium wherever the structure stays
optimal. That set of inequalities is the **region** the closed forms hold on, and it is
returned with them. Symbolic mode suits small markets: expressions and regions grow with
the market and the depth.

## The simulator

{func}`~barnet.simulate` plays the market period by period from the run's seed and
returns an event log: who proposed, to whom, at what price, and how each period ended.
In the baseline it estimates what the evaluator computes exactly, and barnet's tests
check that the two agree. It is needed as soon as anything depends on history, such as
agents that learn from observed prices or rejections.

In an experiment, a `simulation` block simulates every run (other than the reference
runs, which stay exact) in several chains to a precision target, and reports intervals;
see [The statistical methodology](statistics.md). A `cross_check` block simulates a
share of exact runs and compares the two, as a standing check on both.

## Metrics on any of them

Metrics are computed from an {class}`~barnet.metrics.Outcome`: the kinds of periods and
their weights. An outcome comes from an exact evaluation
({meth}`~barnet.metrics.Outcome.of_evaluation`) or from a simulated log
({meth}`~barnet.metrics.Outcome.of_log`), so the same metric code serves both.

## Which to use

| Question | Use |
|---|---|
| What happens with stationary agents? | the exact evaluator (`"float"`) |
| Is a float result an artifact of rounding or a near tie? | `"exact"` arithmetic |
| How does the outcome depend on the types and $\delta$, as a formula? | symbolic mode, on a small market |
| What happens with agents whose strategies depend on history? | the simulator |
| Do the evaluator and the simulator agree on these runs? | a `cross_check` block |

## In the design record

- [The simulation engine](https://github.com/arodmor/barnet/blob/main/design/05_simulation_engine.md),
  §1.2: why the baseline is exactly computable, and the two regimes around it (§3.4).
- Decisions D-E1 to D-E5 in the
  [design record's index](https://github.com/arodmor/barnet/blob/main/design/README.md).
