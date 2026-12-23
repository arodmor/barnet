---
file_format: mystnb
kernelspec:
  name: python3
---

# Convert a non-bipartite network

A buyer-seller market needs every link to join a buyer and a seller. A network with an
odd cycle (a triangle of firms, a small world, a random geometric network) has no such
split. The market configuration's **sides rule** says how to make one, and each rule
changes the network that is played in its own way. Why, and what that does to network
measures, is in [Networks and their measures](../explanation/networks.md).

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## The default refuses, naming a cycle

The default rule, `as_built`, never changes a network. On a network with an odd cycle
it fails, and names one:

```{code-cell} python
from typing import Any

from barnet import MarketConfig

TOPOLOGY = {"kind": "watts_strogatz", "n": 12, "d": 4, "rewiring_probability": 0.2}


def market_config(sides: dict[str, Any] | None = None) -> MarketConfig:
    data: dict[str, Any] = {"topology": TOPOLOGY, "types": {"kind": "uniform"}, "delta": 0.95}
    if sides is not None:
        data["sides"] = sides
    return MarketConfig.model_validate(data)


try:
    market_config().build(1)
except ValueError as error:
    print(error)
```

## The opt-in rules

Each opt-in rule turns the network into a buyer-seller market:

- `random`: each agent a buyer with probability `buyer_share`; links within a side are
  dropped;
- `max_cut`: sides that keep many links (a local search, approximate; it keeps at least
  half of them);
- `by_measure`: the agents ranked highest by an agent-level measure are sellers (or
  buyers, with `high = "buyer"`); links within a side are dropped;
- `double_cover`: every agent is both a buyer and a seller, and each link is played
  twice, once in each direction of trade; nothing is dropped, and the market has twice
  the agents. On a network that is already bipartite it gives two disconnected copies,
  so use `as_built` there.

```{code-cell} python
import pandas as pd

RULES = {
    "random": {"kind": "random"},
    "max_cut": {"kind": "max_cut"},
    "by_measure": {"kind": "by_measure", "measure": {"kind": "degree"}},
    "double_cover": {"kind": "double_cover"},
}
rows = []
for name, rule in RULES.items():
    market = market_config(rule).build(1)
    rows.append({
        "rule": name,
        "buyers": len(market.buyers),
        "sellers": len(market.sellers),
        "links played": len(market.links),
        "links dropped": market.dropped_links,
    })
pd.DataFrame(rows)
```

The network has 24 links. `max_cut` keeps most of them; `random` and `by_measure` drop
more; `double_cover` plays all 24 twice.

## The rule changes the network: measure what is played

Network measures in the `network` metric are taken on the market's network, the one
played after the sides rule, and the metric records the share of links dropped
(`network.dropped_link_share`). Compare the rules in an experiment with an axis over
them:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "sides-rules",
    "seed": 2,
    "base": {
        "market": market_config({"kind": "max_cut"}).model_dump(mode="json"),
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{
        "path": "market.sides",
        "values": list(RULES.values()),
        "labels": list(RULES),
    }],
    "replications": 5,
    "metrics": [
        {"kind": "rates"},
        {"kind": "network", "measures": [{"kind": "size"}, {"kind": "distances"}]},
    ],
})
results = run_experiment(config, Path("experiments"))
played = results.table[~results.table["reference"]]
played.groupby("market.sides")[
    ["network.dropped_link_share", "network.n", "network.diameter", "trade_rate"]
].mean()
```

A question about the original network (its diameter, its clustering) is a question
about the network before the sides rule: measure it with
{func}`barnet.networks.measure_network` on the topology's own network, and say which
one a result is about.

## See also

- {class}`barnet.networks.RandomSides`, {class}`barnet.networks.MaxCut`,
  {class}`barnet.networks.ByMeasure`, {class}`barnet.networks.DoubleCover` and
  {class}`barnet.networks.AsBuilt`.
- [Use a networkx generator](use-a-networkx-generator.md),
  [Import a network from a file](network-from-a-file.md).
