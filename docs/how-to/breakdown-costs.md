---
file_format: mystnb
kernelspec:
  name: python3
---

# Add breakdown costs

In Talamàs's market a rejected offer costs nothing but the period. A **breakdown cost**
makes it cost more: the proposer of a rejected offer pays $c^{\mathrm{pro}}$ and the
agent who rejects it pays $c^{\mathrm{app}}$. This guide sets the costs, reads the
equilibrium they select, sweeps them in an experiment, and lists what barnet decided
and what it does not support. The model behind it is in
[The model](../explanation/model.md#cutoff-prices).

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
```

## Set the costs on a market

A market configuration takes `breakdown_cost`, with `proposer` and `approached`. Both
default to 0, and a positive approached cost needs a positive proposer cost. Runs with
costs need exact arithmetic:

```{code-cell} python
from barnet import MarketConfig
from barnet.talamas import solve

market = MarketConfig.model_validate({
    "topology": {
        "kind": "explicit",
        "buyers": ["b"],
        "sellers": ["s0", "s1"],
        "links": [["b", "s0"], ["b", "s1"]],
    },
    "types": {"kind": "explicit", "v": {"b": 0.5}, "c": {"s0": 0.1, "s1": 0.11}},
    "delta": 0.9,
    "breakdown_cost": {"proposer": 0.01, "approached": 0.05},
}).build(run_seed=0)

equilibrium = solve(market, arithmetic="exact")
equilibrium.pp, equilibrium.rho, equilibrium.rounds
```

```{code-cell} python
:tags: [remove-cell]
assert equilibrium.rounds == 0 and equilibrium.pp["b"] == "s0"
```

With costs, equilibria need not be unique, and `solve` returns the **selected
equilibrium**. `pp` is each agent's target, `rho` the cutoffs, and `rounds` how many
rounds of best responses the selection took: 0 when Talamàs's profile is already an
equilibrium at the costs, as here. `ties` lists agents with more than one best option at
the selected profile.

## Sweep the costs

The costs are fields of the market configuration, so an axis sweeps them like any
other. The `breakdown_cost` metric is opt-in. It records the costs paid per period, and
`welfare` is net of them. Here the approached cost and the agents' depth are swept on
Talamàs's Market W:

```{code-cell} python
from pathlib import Path

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, run_experiment

market_w = talamas_w(delta=0.95).model_dump(mode="json")
market_w["breakdown_cost"] = {"proposer": 0.02, "approached": 0.0}

config = ExperimentConfig.model_validate({
    "name": "costs",
    "base": {
        "market": market_w,
        "population": {"kind": "local_talamas", "depth": 1},
        "arithmetic": "exact",
    },
    "axes": [
        {"path": "market.breakdown_cost.approached", "values": [0.0, 0.02]},
        {"path": "population.depth", "values": [1, 2, None]},
    ],
    "seed": 1,
    "metrics": [
        {"kind": "rates"},
        {"kind": "welfare"},
        {"kind": "breakdown_cost"},
        {"kind": "dispersion_gap"},
    ],
})
results = run_experiment(config, Path("experiments"))
columns = [
    "market.breakdown_cost.approached",
    "population.depth",
    "rejection_rate",
    "breakdown_cost",
    "welfare",
    "dispersion_gap",
]
results.table.loc[~results.table["reference"], columns]
```

```{code-cell} python
:tags: [remove-cell]
_rows = results.table[~results.table["reference"]]
_depth_2 = _rows[(_rows["population.depth"] == 2) & (_rows["market.breakdown_cost.approached"] > 0)]
assert (_depth_2["rejection_rate"] == 1.0).all()
assert (_rows[_rows["population.depth"].isna()]["rejection_rate"] == 0.0).all()
```

`breakdown_cost` is $(c^{\mathrm{pro}} + c^{\mathrm{app}})$ times the rejection rate,
and `welfare` is the gains from trade minus it. A depth of `None` is unbounded depth
(k = infinity), which the results table stores as a missing value and prints as `<NA>`:
those agents play the selected equilibrium, and so do the reference runs, so they make
no rejected offer. Depth-k agents each solve their own local model, with the market's
costs and its true $q$ and $\delta$. A proposer offers her estimate of the receiver's
cutoff, and the receiver judges it by her own model's cutoff, so where the two models
differ the offer can be rejected. With an approached cost here, every depth-2 offer is
rejected, and with no trades the dispersion gap is missing.

## What barnet decided

These choices were made on 2026-12-18, with the benchmark's derivation:

- **Bounded prices.** Prices stay within $[c_s, v_b]$: an agent may accept an offer that
  leaves her nothing, to avoid the cost, but not one below her type. So an agent's
  cutoff surplus is $\max(z_j - c^{\mathrm{app}}, 0)$, not $z_j - c^{\mathrm{app}}$.
- **The selection.** barnet starts from Algorithm A's preferred partners and lets
  every agent best-respond at once, round by round, until no one changes target. A tie
  keeps the current target, else goes to no offer, else to the first neighbor in id
  order. Each connected component is selected separately.
- **$c^{\mathrm{pro}} > 0$ whenever $c^{\mathrm{app}} > 0$.** A configuration with
  only an approached cost is refused.

The costs are common to every agent in a role, common knowledge, and anticipated by
everyone, including depth-k agents in their local models.

## Limits

- **Convergence is not proved.** The selection is a decision, not a theorem. If best
  responses cycle or take more than 200 rounds, barnet raises rather than report a
  profile that is not an equilibrium. No market found so far does (36,000 selections
  in the search that built barnet's test fixture).
- **Exact arithmetic only.** Float runs with a positive cost are refused at validation,
  and so are simulated and cross-checked experiments; symbolic evaluation refuses
  costs when it runs.
- **Truncation only.** With a positive approached cost, `local_talamas` accepts only the
  truncation boundary rule. What the pessimistic and prior rules do with costs, and in
  which direction they bias cutoffs, is open.
- **No pinned agents, no value iteration.** `solve_system` refuses a cutoff system with
  pinned agents or `method="value_iteration"` when the approached cost is positive.
- **A common $\delta$.** A positive approached cost needs every agent's discount factor
  to be the same; proposer probabilities may differ.
- **The cost of a solve.** Each round of best responses solves the surplus equations of
  a profile exactly, in linear time per solve, and repeats the solve up to $n + 2$ times
  to settle which cutoff surpluses are 0; if they have not settled by then, barnet
  raises (a known limit, as in the reference implementation). Fractions can grow
  long. Unbounded depth solves once per component; each finite-depth agent solves her
  own local model.

A float run with costs, for example, is refused before anything runs:

```{code-cell} python
from barnet import RunConfig

try:
    RunConfig.model_validate(
        {"market": market_w, "population": {"kind": "fully_rational"}, "arithmetic": "float"}
    )
except ValueError as error:
    print(error)
```

## Explicit strategies are not bounded

Bounded prices are a property of the benchmark and of the agents built from it. An
`explicit_strategy` population plays the offers and cutoffs it is given, so its prices
are not checked against $[c_s, v_b]$, and a rejection still costs both sides.
