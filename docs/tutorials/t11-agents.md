---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T11. Agents and their place in the network

**You will learn** to record one row per agent, relate an agent's outcome to her place
in the network (her centrality) per market and across markets, and give agents depths
that depend on their place. **You need** {doc}`t5-experiments`; {doc}`t10-network-study`
helps.

{download}`Download this tutorial as a notebook <notebooks/t11-agents.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

The question: in a market of fully rational agents, do central sellers get better
prices?

## Centrality in one market

A configuration model with Poisson degrees on each side gives markets with hubs and
leaves. Draw one, colored by eigenvector centrality (an agent is central when her
partners are):

```{code-cell} python
from barnet import MarketConfig
from barnet.analysis import network_figure
from barnet.networks import Eigenvector

MARKET = {
    "topology": {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "poisson", "n": 15, "mean": 3},
        "seller_degrees": {"law": "poisson", "n": 15, "mean": 3},
    },
    "types": {"kind": "uniform"},
    "delta": 0.9,
}
market = MarketConfig.model_validate(MARKET).build(1)
network_figure(market, coloring=Eigenvector());
```

## The agent table

An experiment records one row per run and agent when its configuration has an `agents`
block: the agent-level measures to compute, and the agent outcomes (by default all of
them: cutoffs, activity, prices, surplus):

```{code-cell} python
%%writefile centrality.json
{
  "name": "centrality",
  "seed": 11,
  "base": {
    "market": {
      "topology": {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "poisson", "n": 15, "mean": 3},
        "seller_degrees": {"law": "poisson", "n": 15, "mean": 3}
      },
      "types": {"kind": "uniform"},
      "delta": 0.9
    },
    "population": {"kind": "fully_rational"}
  },
  "replications": 20,
  "metrics": [{"kind": "rates"}],
  "agents": {"measures": [{"kind": "degree"}, {"kind": "eigenvector"}, {"kind": "betweenness"}]}
}
```

```{code-cell} python
!barnet run centrality.json | tail -n 1
```

```{code-cell} python
from pathlib import Path

from barnet.experiments import load_results

experiment = load_results(Path("experiments"), "centrality")
agents = experiment.agents[~experiment.agents["reference"]]
agents[["run_id", "agent", "group", "type", "degree", "eigenvector", "mean_price", "surplus"]].head()
```

## Centrality against price

A price is one number for both sides of a trade: a high price is good for the seller
and bad for the buyer. So relate it to centrality one side at a time, with `group`.
{func}`~barnet.analysis.agent_summary` computes the rank (Spearman) correlation within
each market and summarizes it over markets with a t interval, so each market counts
once however many agents it has:

```{code-cell} python
import pandas as pd

from barnet.analysis import agent_summary

rows = []
for measure in ("degree", "eigenvector", "betweenness"):
    for group in ("buyer", "seller"):
        arm = agent_summary(
            experiment, "mean_price", measure, group=group,
            allow_mixed=True,  # this page may be built from a working copy of barnet (T5)
        ).arms[0]
        c = arm.correlation
        rows.append({"measure": measure, "group": group, "correlation": c.estimate,
                     "95% low": c.low, "95% high": c.high, "markets": c.units})
pd.DataFrame(rows)
```

Compare the two sides' intervals, and the three measures: they are correlated with
each other, so agreeing measures are not independent evidence. The figure pools the
agents of all markets: faint points, and each quantile bin's mean with its 95%
interval:

```{code-cell} python
from barnet.analysis import agent_figure

agent_figure(experiment, "mean_price", "eigenvector", group="seller", allow_mixed=True);
```

The summary also has a pooled OLS slope with intervals clustered by market (`slope`),
and takes `controls`, other agent columns to hold fixed in the regression, such as the
agent's `type`: a seller's cost bounds her price from below, whatever her place.
Whether, and through which measure, network position shapes prices in Talamàs's model
is a research question; 20 markets of 30 agents are a first look, not an answer.

## Depth by place in the network

Depth-$k$ agents can also differ by place: with {class}`barnet.DepthByMeasure`, an
agent's depth is set by her quantile of an agent measure. Here agents with a degree at
or above the median think three steps deep and the others one, against the reverse and
against depth 1 for all:

```{code-cell} python
%%writefile deep-hubs.json
{
  "name": "deep-hubs",
  "seed": 12,
  "base": {
    "market": {
      "topology": {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "poisson", "n": 15, "mean": 3},
        "seller_degrees": {"law": "poisson", "n": 15, "mean": 3}
      },
      "types": {"kind": "uniform"},
      "delta": 0.9
    },
    "population": {
      "kind": "local_talamas",
      "depth": {"measure": {"kind": "degree"}, "bins": {"cuts": [0.5], "depths": [1, 3]}}
    }
  },
  "axes": [{
    "path": "population.depth.bins.depths",
    "values": [[1, 3], [3, 1], [1, 1]],
    "labels": ["hubs deep", "leaves deep", "all depth 1"]
  }],
  "replications": 20,
  "metrics": [{"kind": "rates"}, {"kind": "dispersion_gap"}],
  "agents": {"measures": [{"kind": "degree"}]}
}
```

```{code-cell} python
!barnet run deep-hubs.json | tail -n 1
```

The agent table records each agent's depth, and her cutoff error against the fully
rational cutoff:

```{code-cell} python
deep = load_results(Path("experiments"), "deep-hubs")
arms = deep.table[["run_id", "population.depth.bins.depths"]]
agents = deep.agents[~deep.agents["reference"]].merge(arms, on="run_id")
agents.groupby(["population.depth.bins.depths", "depth"])["cutoff_error"].agg(
    lambda error: error.abs().mean()
)
```

At the market level the arms are paired: every arm plays the same markets. Compare each
with depth 1 for all ({func}`~barnet.analysis.summarize`):

```{code-cell} python
from barnet.analysis import summarize

paired = summarize(
    deep, "trade_rate", swept="population.depth.bins.depths", baseline="all depth 1",
    allow_mixed=True,
)
pd.DataFrame([
    {"arm": c.arm, "minus depth 1": c.difference.estimate,
     "95% low": c.difference.low, "95% high": c.difference.high}
    for c in paired.contrasts
])
```

Types can depend on place too: `by_measure` types draw each agent's value or cost
uniformly, coupled to an agent measure with a correlation per side, so a study can ask
whether central sellers have low costs, or whether that matters (see the
[configuration reference](../reference/configuration.md)). To scale up, raise `n` and
`replications`; at 1,000 agents a run takes about a second, and `barnet run --jobs N`
uses N processes.

## What you have seen

- The agent table: one row per run and agent, its measures and outcomes, and how to
  join it to the runs.
- {func}`~barnet.analysis.agent_summary` and {func}`~barnet.analysis.agent_figure`:
  an agent outcome against an agent measure, per market and pooled, one group at a
  time.
- Depths set by an agent's place in the network, compared as paired arms.

This is the end of the tutorials. From here, the {doc}`../how-to/index` answer
specific tasks, the {doc}`../explanation/index` give the reasons, and the
{doc}`../reference/index` lists everything barnet offers.
