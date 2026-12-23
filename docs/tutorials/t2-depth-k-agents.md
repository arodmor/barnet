---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T2. Depth-k agents

**You will learn** what a depth-k agent sees of a market, how the boundary rules change
what she assumes, how the exact evaluator turns her choices into outcomes, and how the
dispersion gap compares them with the benchmark. **You need** {doc}`t1-first-market`.

{download}`Download this tutorial as a notebook <notebooks/t2-depth-k-agents.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## A market with some depth

Market W is so small that an agent at depth 2 already sees all of it. This tutorial
uses a random regular market instead: six buyers and six sellers, every agent with
three links, types drawn uniformly from [0, 1], and $\delta = 0.9$. The run seed fixes
the draw.

```{code-cell} python
from barnet import MarketConfig
from barnet.analysis import network_figure

config = MarketConfig.model_validate({
    "topology": {"kind": "random_regular", "m": 6, "d": 3},
    "types": {"kind": "uniform"},
    "delta": 0.9,
})
market = config.build(run_seed=4)
network_figure(market, coloring="cutoff")
```

## What one agent sees

A depth-k agent models the market only to $k$ links from herself, solves Talamàs's
cutoff system on that local model as if it were the whole market, and plays her
**local cutoffs**. Here is buyer b0's estimate of her own cutoff at depths 1, 2 and 3,
next to the true one:

```{code-cell} python
import pandas as pd

from barnet import FLOAT, InducedSubgraph, Truncation, local_cutoffs
from barnet.talamas import solve

equilibrium = solve(market)
rows = []
for k in (1, 2, 3):
    local = local_cutoffs(market, "b0", k, InducedSubgraph(), Truncation(), FLOAT)
    rows.append({
        "depth": k,
        "own cutoff": local.own,
        "true cutoff": equilibrium.rho["b0"],
        "proposes to": local.receiver,
        "preferred partner": equilibrium.pp["b0"],
    })
pd.DataFrame(rows).round(4)
```

In equilibrium b0 has no profitable partner: she is a dummy and makes no offer (her
preferred partner is `None`; the table shows a missing receiver as `NaN` at depths 2
and 3). At depth 1 her local model shows a profitable partner, s0, and she proposes to
it. With more depth the local model holds more of the market, and here the estimate
moves toward the truth. How fast that happens in general is a research question, not a
property barnet assumes.

## Boundary rules

At depth $k$ the agents exactly $k$ links away are at the edge of the view: the agent
sees them but not their other partners. The **boundary rule** says what she assumes
about those partners. b0's own cutoff under each rule, at each depth:

```{code-cell} python
from barnet import Pessimistic, Prior

rules = {
    "truncation": Truncation(),
    "pessimistic": Pessimistic(),
    "prior": Prior(value_range=(0, 1), cost_range=(0, 1)),
}
rows = []
for name, rule in rules.items():
    row = {"rule": name}
    for k in (1, 2, 3):
        row[f"depth {k}"] = local_cutoffs(market, "b0", k, InducedSubgraph(), rule, FLOAT).own
    rows.append(row)
pd.DataFrame(rows).round(4)
```

- **Truncation** assumes the edge agents have no partners beyond the view.
- **Pessimistic** assumes they gain nothing from trade.
- **Prior** adds, for each edge agent with unseen links, one stand-in partner of
  typical quality under a uniform prior on types.

{doc}`../explanation/depth-k-agents` explains the rules in full.

## From choices to outcomes

A population says which agents play. {class}`~barnet.LocalTalamas` agents all have the
same depth here (``None`` is unbounded depth, the same as full rationality). Each period
one agent proposes, and since every agent's strategy is fixed, the **exact evaluator**
computes the outcome distribution of a period without simulation:

```{code-cell} python
from barnet import RunConfig, evaluate

rows = []
for k in (1, 2, 3, None):
    run = RunConfig.model_validate({
        "market": config.model_dump(mode="json"),
        "population": {"kind": "local_talamas", "depth": k},
    })
    period = evaluate(run, run_seed=4)
    rows.append({
        "depth": "∞" if k is None else k,
        "trade": period.trade_mass,
        "rejection": period.rejection_mass,
        "no offer": period.idle_mass,
        "mean price": period.transaction_prices.mean,
    })
pd.DataFrame(rows).round(4)
```

Rejections appear when a proposer's local model misjudges her receiver's cutoff: at
depth 1 here, many offers are rejected. Agents with no profitable partner make no
offer.

## The dispersion gap

The **dispersion gap** $\Delta(k)$ is the variance of transaction prices under depth-k
agents minus the variance under full rationality, on the same market. The metrics take
an {class}`~barnet.metrics.Outcome`, built from a run (full rationality is depth
`None`, the same as {class}`~barnet.FullyRational`):

```{code-cell} python
from barnet.metrics import Outcome, dispersion_gap, wasserstein_1


def run_at(depth):
    """The run of depth-``depth`` agents in this market (``None``: full rationality)."""
    return RunConfig.model_validate({
        "market": config.model_dump(mode="json"),
        "population": {"kind": "local_talamas", "depth": depth},
    })


benchmark = Outcome.of_run(run_at(None), run_seed=4)
rows = []
for k in (1, 2, 3):
    outcome = Outcome.of_run(run_at(k), run_seed=4)
    rows.append({
        "depth": k,
        "dispersion gap": dispersion_gap(outcome, benchmark),
        "W1 distance": wasserstein_1(outcome, benchmark),
    })
pd.DataFrame(rows).round(5)
```

The gap can be positive or negative, and the W1 distance says how far the whole price
distribution moved. On one market these are just numbers: whether they follow a
pattern across markets is what experiments are for (T5).

## Where the errors are

Colored by each agent's local cutoff minus her true cutoff, the drawing shows where
depth-1 agents misjudge the market:

```{code-cell} python
from barnet import LocalTalamas

network_figure(market, coloring="cutoff_error", population=LocalTalamas(depth=1))
```

## What you have seen

- A depth-k agent solves the cutoff system on her local model; boundary rules decide
  what she assumes at its edge.
- The exact evaluator turns every agent's fixed choices into a period's outcome:
  trades, rejections, no offers, and the transaction prices.
- The dispersion gap and the W1 distance compare outcomes with the benchmark.

**Next:** {doc}`t3-exact-symbolic-float`, a small market in exact fractions and in closed forms.

**Go further:** {doc}`../how-to/compare-boundary-rules`; {doc}`../explanation/depth-k-agents`; {func}`~barnet.local_cutoffs`, {class}`~barnet.LocalTalamas` and {func}`~barnet.evaluate` in the reference.
