---
file_format: mystnb
kernelspec:
  name: python3
---

# Add a component

Topologies, type assignments, populations of agents, local networks, boundary rules
and metrics are components: pydantic models with a `kind`, registered in their
extension point's registry (`barnet.registries`). A configuration names a component by
its `kind`, so a registered component works everywhere a built-in one does: in
configurations, axes, the results table, the JSON Schema and the
[configuration reference](../reference/configuration.md).

A project puts its components in a plugin module (see
[Set up a project](set-up-a-project.md)), so they are registered before every
command. This guide defines three in the notebook itself.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## A topology

Subclass {class}`barnet.Topology`, give `kind` a literal default, declare the fields,
and build a {class}`barnet.BipartiteNetwork`, drawing any randomness from the given
generator. This "crown" links every buyer to every seller but her own counterpart:

```{code-cell} python
from typing import Literal

import numpy as np
from pydantic import Field

from barnet import BipartiteNetwork, Topology
from barnet.registries import topologies


@topologies.register
class CrownTopology(Topology):
    """``m`` buyers and ``m`` sellers; buyer i is linked to every seller but seller i.

    Parameters
    ----------
    kind
        The component's registered name, ``"crown"``.
    m
        The number of buyers, and of sellers, at least 2.
    """

    kind: Literal["crown"] = "crown"
    m: int = Field(ge=2)

    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers = tuple(f"b{i}" for i in range(self.m))
        sellers = tuple(f"s{i}" for i in range(self.m))
        links = tuple((b, s) for i, b in enumerate(buyers) for j, s in enumerate(sellers) if i != j)
        return BipartiteNetwork(buyers, sellers, links)
```

## A population of agents

A population builds an agent for every agent of the market, in the run's arithmetic
(`numbers.read` turns a float into it). An agent says whom she proposes to, what she
offers, and whether she accepts an offer ({class}`barnet.Agent`);
{class}`barnet.StationaryAgent` plays a fixed strategy. These myopic agents propose to
the neighbor with the largest surplus at the midpoint of their types, and accept any
offer that leaves them no worse off:

```{code-cell} python
from collections.abc import Mapping

from barnet import Agent, BuyerSellerMarket, Numbers, Population, StationaryAgent
from barnet.registries import populations


@populations.register
class Myopic(Population):
    """Agents who split the largest surplus with a neighbor and accept any gain.

    Parameters
    ----------
    kind
        The component's registered name, ``"myopic"``.
    """

    kind: Literal["myopic"] = "myopic"

    def build[N](self, market: BuyerSellerMarket, numbers: Numbers[N]) -> Mapping[str, Agent[N]]:
        agents = {}
        for i in market.agents:
            gains = {j: market.surplus(i, j) for j in market.neighbors(i)}
            best = max(gains, key=gains.get, default=None)
            if best is None or gains[best] <= 0:
                receiver, price = None, None
            else:
                receiver = best
                price = numbers.read((market.type_of(i) + market.type_of(best)) / 2)
            cutoff = numbers.read(market.type_of(i))
            agents[i] = StationaryAgent(market.side(i), receiver, price, cutoff)
        return agents
```

## A metric

A metric names its columns and computes them from a run's outcome and its reference
run's outcome ({class}`barnet.Metric`). Its values are `None` where they are undefined.
This one records the range of transaction prices:

```{code-cell} python
from barnet import Metric
from barnet.metrics import Outcome
from barnet.registries import metrics


@metrics.register
class PriceRange(Metric):
    """The spread between the highest and the lowest transaction price.

    Parameters
    ----------
    kind
        The component's registered name, ``"price_range"``.
    """

    kind: Literal["price_range"] = "price_range"

    def columns(self) -> tuple[str, ...]:
        return ("price_range",)

    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, float | None]:
        prices = [r.price for r in outcome.records if r.accepted and r.price is not None]
        return {"price_range": max(prices) - min(prices) if prices else None}
```

A metric whose columns are smooth functions of the period frequencies (rates, means,
signed gaps) lists them in `smooth_columns()`, so simulated runs give them intervals.

## Use them

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "crowns",
    "base": {
        "market": {"topology": {"kind": "crown", "m": 4}, "types": {"kind": "uniform"}, "delta": 0.9},
        "population": {"kind": "myopic"},
    },
    "axes": [{
        "path": "population",
        "values": [{"kind": "myopic"}, {"kind": "local_talamas", "depth": 1}, {"kind": "fully_rational"}],
        "labels": ["myopic", "depth 1", "rational"],
    }],
    "replications": 20,
    "seed": 5,
    "metrics": [{"kind": "rates"}, {"kind": "price_range"}],
})
results = run_experiment(config, Path("experiments"))
arms = results.table[~results.table["reference"]]
arms.groupby("population")[["trade_rate", "rejection_rate", "price_range"]].mean()
```

## Check them

`barnet.testing` has a contract check for each extension point: the clauses barnet's
own components pass. Call them in your project's tests; each raises an
`AssertionError` that names the broken clause:

```{code-cell} python
from barnet.testing import check_metric, check_population, check_topology

check_topology(CrownTopology(m=4))
check_population(Myopic())
check_metric(PriceRange())
"all three meet their contracts"
```

## The other extension points

- **Type assignments** ({class}`barnet.TypeAssignment`, `barnet.registries.type_assignments`):
  `build(network, rng)` returns {class}`barnet.Types`.
- **Local networks** ({class}`barnet.LocalNetwork`) and **boundary rules**
  ({class}`barnet.BoundaryRule`): how a depth-k agent builds and completes her view.
- **Studies** are not components: register a {class}`barnet.analysis.Study` with
  {func}`barnet.analysis.register_study`.
- **Submarket partitions**, for the decomposition metric: register a function with
  {func}`barnet.metrics.register_partition`.

A component's docstring is its documentation: its Parameters section describes its
fields in the configuration reference.
