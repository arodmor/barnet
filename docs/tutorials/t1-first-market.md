---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T1. A first market

**You will learn** to build a market from a configuration, draw its network, solve its
fully rational benchmark, and read the benchmark's cutoffs, trades, prices and
submarkets. **You need** barnet installed ({doc}`../getting-started/install`); no
earlier tutorial.

{download}`Download this tutorial as a notebook <notebooks/t1-first-market.ipynb>`

```{code-cell} python
:tags: [remove-cell]
# Run in a temporary directory, so nothing is left behind.
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## A market from its configuration

A market is described by a {class}`~barnet.MarketConfig`: a topology (who can trade
with whom), a type assignment (buyers' values and sellers' costs) and the discount
factor $\delta$. barnet ships the examples of Talamàs (2019); Market W has three buyers
and two sellers:

```{code-cell} python
import json

from barnet import talamas_w

config = talamas_w(delta=0.95)
print(json.dumps(config.model_dump(mode="json"), indent=2))
```

The configuration is plain JSON: you could have written it by hand, and every
experiment stores it with its results. Building it gives the market itself. The run
seed matters only for random topologies and types; Market W has none:

```{code-cell} python
market = config.build(run_seed=0)
print("buyers: ", market.buyers, "values:", market.v)
print("sellers:", market.sellers, "costs: ", market.c)
print("links:  ", market.links)
```

## Draw it

{func}`~barnet.analysis.network_figure` draws the network: buyers as circles above,
sellers as squares below. By default the nodes are colored by submarket, which this
tutorial explains at the end.

```{code-cell} python
from barnet.analysis import network_figure

network_figure(market)
```

## The fully rational benchmark

When every agent is fully rational, the market has a unique equilibrium in **cutoff
prices** (Talamàs 2019): each agent accepts any offer at least as good as her cutoff.
A buyer proposes to her **preferred partner**, the neighbor with the lowest cutoff, at
that neighbor's cutoff; a seller to the neighbor with the highest. {func}`barnet.talamas.solve`
computes it exactly:

```{code-cell} python
import pandas as pd

from barnet.talamas import solve

equilibrium = solve(market)
pd.DataFrame({
    "type": {agent: market.type_of(agent) for agent in market.agents},
    "cutoff": equilibrium.rho,
    "surplus": equilibrium.z,
    "preferred partner": equilibrium.pp,
})
```

Each buyer's cutoff is below her value and each seller's above her cost: the
difference is the agent's equilibrium surplus. Buyer b3 is linked to both sellers but
prefers s2, although s1 has the lower cost: s1 can also sell to b1, who values the
good most, so s1's cutoff is high.

## Trades and prices

Each period one agent is drawn to propose (each with probability $1/n$), and in
equilibrium every proposal is accepted. The prices that result form the **transaction
price distribution**, weighted by how often each proposer is drawn. The evaluator
computes it exactly:

```{code-cell} python
from barnet import FullyRational, evaluate_market

outcome = evaluate_market(market, FullyRational())
prices = outcome.transaction_prices
pd.DataFrame([(atom.price, atom.weight) for atom in prices.atoms], columns=["price", "weight"])
```

```{code-cell} python
print(f"trade rate {outcome.trade_mass:.2f}, mean price {prices.mean:.2f}, variance {prices.variance:.2f}")
```

Prices differ within the market even under full rationality: at a finite $\delta$ a
price depends on who proposes. This variance is the benchmark that the later tutorials
compare boundedly rational agents with.

## Submarkets

As $\delta \to 1$, the market splits into **submarkets**: groups of agents that trade
among themselves at one price, the Nash price of their mutually preferred pair.
{func}`barnet.talamas.solve_limit` finds them:

```{code-cell} python
from barnet.talamas import solve_limit

for submarket in solve_limit(market).submarkets:
    print(submarket.agents, "price", submarket.price, "pair", submarket.pair)
```

These are the colors of the drawing above. Colored by cutoff instead, the drawing shows
each agent's cutoff under its node:

```{code-cell} python
network_figure(market, coloring="cutoff")
```

## What you have seen

- A market is a validated configuration; building it gives the network and the types.
- The benchmark is Talamàs's equilibrium: cutoffs, preferred partners, and a
  transaction price distribution with positive variance at finite $\delta$.
- Submarkets are the market's structure in the limit $\delta \to 1$.

**Next:** {doc}`t2-depth-k-agents`, agents who see only part of this market.

**Go further:** {doc}`../explanation/model` for the model; {class}`~barnet.MarketConfig`, {func}`barnet.talamas.solve`, {func}`barnet.talamas.solve_limit` and the {doc}`../reference/configuration` in the reference.
