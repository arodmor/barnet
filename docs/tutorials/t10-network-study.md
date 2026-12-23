---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T10. A network study

**You will learn** to ask a question about network structure: run markets across a
family of networks and record their measures, relate an outcome to a measure with a
binned summary and a clustered slope, read what such an association does and does not
say, and then vary one measure while holding the degrees fixed. **You need**
{doc}`t5-experiments`.

{download}`Download this tutorial as a notebook <notebooks/t10-network-study.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

The question: depth-1 agents misjudge the market beyond their partners' partners. Is
their price dispersion, relative to fully rational agents (the **dispersion gap**),
larger in markets where agents are farther apart?

## Small worlds, from a lattice to a random network

`bipartite_small_world` starts from a buyer-seller ring lattice (`m` buyers and `m`
sellers, each with `d` partners) and rewires each seller end of a link with probability
`rewiring_probability`. Without rewiring the market is a long ring with a large
diameter; as the probability grows, shortcuts shrink the distances. The `network` metric records the measures of each market played:

```{code-cell} python
%%writefile small-worlds.json
{
  "name": "small-worlds",
  "seed": 10,
  "base": {
    "market": {
      "topology": {"kind": "bipartite_small_world", "m": 30, "d": 4, "rewiring_probability": 0.1},
      "types": {"kind": "uniform"},
      "delta": 0.9
    },
    "population": {"kind": "local_talamas", "depth": 1}
  },
  "axes": [{"path": "market.topology.rewiring_probability", "values": [0, 0.05, 0.1, 0.2, 0.5, 1]}],
  "replications": 20,
  "metrics": [
    {"kind": "rates"},
    {"kind": "dispersion_gap"},
    {"kind": "network", "measures": [{"kind": "distances"}, {"kind": "spectral_radius"}]}
  ]
}
```

```{code-cell} python
!barnet run small-worlds.json | tail -n 1
```

That is 120 markets (6 rewiring probabilities, 20 replications), each played twice: by depth-1
agents and, as the reference, by fully rational agents. The diameter falls as the
rewiring probability grows, and is missing where a market came out disconnected:

```{code-cell} python
from pathlib import Path

from barnet.experiments import load_results

experiment = load_results(Path("experiments"), "small-worlds")
played = experiment.table[~experiment.table["reference"]]
played.groupby("market.topology.rewiring_probability").agg(
    diameter=("network.diameter", "mean"),
    disconnected=("network.diameter", lambda column: column.isna().sum()),
    dispersion_gap=("dispersion_gap", "mean"),
)
```

## The outcome against a measure

The rewiring probability is only the knob; the question is about distances. Pool the runs and relate the
dispersion gap to the diameter itself
({func}`~barnet.analysis.covariate_summary`): means in quantile bins of the diameter,
and an OLS slope of the gap on the diameter, with an interval clustered by market
instance (here the replication), so runs that share their random draws are not counted
as independent evidence:

```{code-cell} python
from barnet.analysis import covariate_summary

summary = covariate_summary(
    experiment, "dispersion_gap", "network.diameter", swept="population.depth",
    allow_mixed=True,  # this page may be built from a working copy of barnet (T5)
)
arm = summary.arms[0]
arm.slope, arm.observations, arm.missing
```

`missing` counts the runs without a diameter: the disconnected markets, counted, not
silently dropped. The figure shows every run as a faint point and each bin's mean with
its 95% interval:

```{code-cell} python
from barnet.analysis import covariate_figure

covariate_figure(
    experiment, "dispersion_gap", "network.diameter", swept="population.depth",
    allow_mixed=True,
);
```

The interval covers zero: these runs show no association between the gap and the
diameter, and cannot rule out a small one. To ask more sharply, raise `replications`
(the interval narrows with its square root) and `m` (larger diameters, more agents per
market); `barnet run --jobs N` spreads the runs over N processes. Larger `m` also
leaves fewer markets disconnected.

## Association is not effect

Across small worlds, measures move together: rewiring shortens distances, but it also
removes the lattice's short cycles and changes the spread of degrees. A slope on the
diameter here could be a slope on any of them. To vary one property while holding the
degrees fixed, start from a base network and move it with degree-preserving swaps
toward a target value: the `targeted` transform. Every target then starts from the same
base network in a replication, so the comparison between targets is **paired**.

Here the target is the spectral radius $\lambda_1$, at a fixed degree sequence on each
side:

```{code-cell} python
%%writefile spectral-radius.json
{
  "name": "spectral-radius",
  "seed": 8,
  "base": {
    "market": {
      "topology": {
        "kind": "targeted",
        "base": {
          "kind": "bipartite_configuration",
          "buyer_degrees": {"law": "sequence", "values": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6]},
          "seller_degrees": {"law": "sequence", "values": [2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5]}
        },
        "measure": {"kind": "spectral_radius"},
        "target": 3.6,
        "tolerance": 0.05,
        "max_swaps": 500
      },
      "types": {"kind": "uniform"},
      "delta": 0.9
    },
    "population": {"kind": "local_talamas", "depth": 1}
  },
  "axes": [{"path": "market.topology.target", "values": [3.4, 3.6, 3.8]}],
  "replications": 8,
  "metrics": [
    {"kind": "rates"},
    {"kind": "dispersion_gap"},
    {"kind": "network", "measures": [{"kind": "spectral_radius"}, {"kind": "degrees"}]}
  ]
}
```

```{code-cell} python
!barnet run spectral-radius.json | tail -n 1
```

The spectral radius follows the target; the degrees do not move:

```{code-cell} python
controlled = load_results(Path("experiments"), "spectral-radius")
played = controlled.table[~controlled.table["reference"]]
played.groupby("market.topology.target")[
    ["network.spectral_radius", "network.degree_mean", "network.degree_variance"]
].mean()
```

The targets are an axis of the market, so compare them as arms with a paired summary
({func}`~barnet.analysis.summarize`), each against the lowest target:

```{code-cell} python
import pandas as pd

from barnet.analysis import summarize

paired = summarize(
    controlled, "dispersion_gap", swept="market.topology.target", baseline=3.4,
    allow_mixed=True,
)
pd.DataFrame([
    {"target": c.arm, "minus 3.4": c.difference.estimate,
     "95% low": c.difference.low, "95% high": c.difference.high}
    for c in paired.contrasts
])
```

With 8 replications, read the intervals rather than the estimates. The swaps hold the
degrees, not everything else: measure the properties you mean to
hold fixed (add them to the `network` metric) before reading a difference as the effect
of $\lambda_1$. And the result is about these markets: 24 buyers and 24 sellers, this
degree sequence, depth 1. Which network measures, if any, drive the dispersion gap is a
research question; barnet gives you the designs to ask it.

## What you have seen

- A family of networks as an experiment axis, and the `network` metric's measures in
  the results table, missing where a measure does not exist.
- {func}`~barnet.analysis.covariate_summary` and
  {func}`~barnet.analysis.covariate_figure`: an outcome against a network measure,
  with intervals clustered by market.
- The `targeted` transform: a controlled, paired design that moves one measure at a
  fixed degree sequence.

Next, {doc}`t11-agents` looks inside the markets: one row per agent, and an agent's
place in the network against her outcomes. The [Networks and their
measures](../explanation/networks.md) page explains what the measures mean on
buyer-seller networks.
