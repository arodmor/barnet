---
file_format: mystnb
kernelspec:
  name: python3
---

# Depth-k agents and boundary rules

A fully rational agent's cutoff depends on the whole network: the cutoff equations run
from neighbor to neighbor across the market. barnet's boundedly rational agents see only
part of it. Each models the market to **depth** $k$, the agents within $k$ links of
herself, and plays as if that local model were the whole market. How far their prices
move from the benchmark, and why, is what barnet is built to measure.

## The local model

Agent $i$'s **local model** $L_k(i)$ contains:

- the agents within $k$ links, $N_k(i)$, with their types, and the links among them;
- the true $\chi$ (she knows $\delta$ and $n$, the rules of the game), and with a
  **breakdown cost** also the market's cost and its true $q$ and $\delta$, not
  renormalized over the agents she sees;
- a **boundary rule** for the **edge agents**, those at distance exactly $k$, whose
  links beyond her view she cannot see.

The local network is the **induced subgraph** $G[N_k(i)]$ by default
({class}`~barnet.InducedSubgraph`). The **tree unravelling**
({class}`~barnet.TreeUnravelling`, after Sadler) is an alternative: one node per
non-backtracking walk from $i$ of length at most $k$, so on a market with cycles an
agent can appear more than once. At unbounded depth both are the agent's whole
component.

## How a depth-k agent plays

She solves Talamàs's cutoff system on her local model, which gives her **local
cutoffs**: one for herself and an estimate for each neighbor
({func}`~barnet.local_cutoffs`). Then, as {class}`~barnet.LocalTalamas` agents:

- **as proposer**, she offers to the neighbor her model prefers (for a buyer, the
  lowest local cutoff), at that neighbor's local cutoff; if her model gives her no
  gain from any neighbor, she makes no offer;
- **as receiver**, she accepts an offer at least as good as her own local cutoff.

With a breakdown cost she solves her local model by the same **selected equilibrium** as
the benchmark, so at unbounded depth she plays it exactly. Only the truncation boundary
rule is allowed then: what the other rules do with costs is an open question.

Proposer and receiver each use their own model. A proposer who misjudges her partner's
cutoff makes an offer that is rejected, a channel of inefficiency that fully rational
agents never have. At $k = \infty$ (depth `None`) the local model is the whole
component, and the agent plays exactly as a fully rational one.

Depths can be one for everyone, one per side ({class}`~barnet.DepthBySide`) or one per
agent ({class}`~barnet.DepthByAgent`), so depth-$k$ and fully rational agents can be
mixed in one market. Strategies are stationary: an agent's local model is built once
and does not learn from what happens.

## Boundary rules

An edge agent's cutoff depends on partners the agent cannot see. The boundary rule is
what she assumes about them:

- **Truncation** ({class}`~barnet.Truncation`, the baseline): edge agents have no
  partners beyond the view. It is Talamàs's solver run on the local network as if it
  were the whole market: nothing is assumed beyond the horizon.
- **Pessimistic** ({class}`~barnet.Pessimistic`): edge agents gain nothing from trade;
  their surplus is pinned at 0, so their cutoff is their own type. A bounding case.
- **Prior** ({class}`~barnet.Prior`): edge agents have unseen partners of typical
  quality. The agent sees each edge agent's degree, so she knows how many of its links,
  $u$, lie beyond her view. For $u \ge 1$ the rule adds one **stand-in** for the edge
  agent's best unseen partner, whose type is the expected best of $u$ draws from a
  uniform type prior, and which is solved like every other node.

## A worked example

Market W at $\delta = 0.98$, buyer $b_3$ at depth 1. She sees sellers $s_1$ (cost 0)
and $s_2$ (cost 20), but not that $s_1$ can also sell to $b_1$ (value 100), nor that
$s_2$ can sell to $b_2$. Her estimates of her neighbors' cutoffs, and the seller she
approaches, under each rule (the prior here puts values on [40, 100] and costs on
[0, 40]):

```{code-cell} python
:tags: [hide-input]
import pandas as pd

from barnet import FLOAT, InducedSubgraph, Pessimistic, Prior, Truncation, local_cutoffs, talamas_w
from barnet.talamas import solve

market = talamas_w(delta=0.98).build(run_seed=0)
equilibrium = solve(market)
rows = [{
    "model": "fully rational",
    "cutoff of s1": equilibrium.rho["s1"],
    "cutoff of s2": equilibrium.rho["s2"],
    "approaches": equilibrium.pp["b3"],
}]
for name, rule in [
    ("truncation", Truncation()),
    ("pessimistic", Pessimistic()),
    ("prior", Prior(value_range=(40, 100), cost_range=(0, 40))),
]:
    local = local_cutoffs(market, "b3", 1, InducedSubgraph(), rule, FLOAT)
    rows.append({
        "model": f"depth 1, {name}",
        "cutoff of s1": local.neighbors["s1"],
        "cutoff of s2": local.neighbors["s2"],
        "approaches": local.receiver,
    })
pd.DataFrame(rows).round(1)
```

Under every depth-1 rule $b_3$ approaches $s_1$ rather than her preferred partner
$s_2$, at a price below $s_1$'s true cutoff: a fully rational $s_1$ would reject it, and
a depth-1 $s_1$ answers by her own local cutoff. The rules differ in how far $b_3$'s
estimates are from the truth. At depth 2 she sees the whole of Market W and plays as a
fully rational agent.

## What is conjectured, not assumed

How fast local cutoffs approach the benchmark as $k$ grows, how the dispersion gap
depends on $k$, $\delta$ and $n$, and in which direction each boundary rule biases
cutoffs are open research questions.
barnet measures them; it does not build them in.

## In the design record

- [Bounded rationality](https://github.com/arodmor/barnet/blob/main/design/03_bounded_rationality.md),
  §1.4: the formalization of depth-$k$ agents, the boundary problem and the worked
  example.
- Decisions D-S1 to D-S5 in the
  [design record's index](https://github.com/arodmor/barnet/blob/main/design/README.md).
