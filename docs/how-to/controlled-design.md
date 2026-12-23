---
file_format: mystnb
kernelspec:
  name: python3
---

# Run a controlled design with `targeted`

Network properties move together: across small worlds, the diameter falls as the
clustering does. To vary one property while holding others fixed, start from a base
network and move it with **degree-preserving swaps** toward a target value of the
property: the `targeted` transform. Every value of the target then starts from the same
base network in a replication, so the comparison between targets is paired.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## A fixed degree sequence, three spectral radii

The base is a two-sided configuration model with given degree sequences; `targeted`
swaps link ends (keeping every agent's degree and side) until the spectral radius is
within `tolerance` of `target`:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

BASE = {
    "kind": "bipartite_configuration",
    "buyer_degrees": {"law": "sequence", "values": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 6] * 2},
    "seller_degrees": {"law": "sequence", "values": [2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 5] * 2},
}
config = ExperimentConfig.model_validate({
    "name": "spectral-radius",
    "seed": 8,
    "base": {
        "market": {
            "topology": {
                "kind": "targeted",
                "base": BASE,
                "measure": {"kind": "spectral_radius"},
                "target": 3.6,
                "tolerance": 0.05,
                "max_swaps": 500,
            },
            "types": {"kind": "uniform"},
            "delta": 0.95,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{"path": "market.topology.target", "values": [3.4, 3.6, 3.8]}],
    "replications": 8,
    "metrics": [
        {"kind": "rates"},
        {"kind": "network", "measures": [{"kind": "spectral_radius"}, {"kind": "degrees"}]},
    ],
})
results = run_experiment(config, Path("experiments"))
played = results.table[~results.table["reference"]]
played.groupby("market.topology.target")[
    ["network.spectral_radius", "network.degree_mean", "network.degree_variance"]
].agg(["mean", "std"])
```

The spectral radius follows the target, and the degrees do not move: the degree mean
and variance are the same in every arm.

## Compare the arms, paired

Each replication plays the three targets on networks moved from one base network, so
the arm differences are paired ({func}`barnet.analysis.summarize`):

```{code-cell} python
import pandas as pd

from barnet.analysis import summarize
from barnet.experiments import load_results

summary = summarize(
    load_results(Path("experiments"), "spectral-radius"),
    "trade_rate",
    swept="market.topology.target",
    baseline=3.4,
    allow_mixed=True,  # this page may be built from a working copy of barnet (T5)
)
pd.DataFrame([
    {"target": c.arm, "minus 3.4": c.difference.estimate,
     "95% low": c.difference.low, "95% high": c.difference.high}
    for c in summary.contrasts
])
```

## When a target is not reached

The search is greedy: it can stop at a network where no single swap moves the value
closer. Then building fails and the run fails, saying which value was reached:

```{code-cell} python
import numpy as np

from barnet.registries import topologies

unreachable = topologies.validate({
    "kind": "targeted", "base": BASE, "measure": {"kind": "spectral_radius"},
    "target": 6.0, "tolerance": 0.05, "max_swaps": 200,
})
try:
    unreachable.build(np.random.default_rng(0))
except ValueError as error:
    print(error)
```

Choose targets inside the range the base networks reach (measure a few base networks
first: {func}`barnet.networks.measure_network`), widen the tolerance, or raise
`max_swaps`. `keep_connected` rejects swaps that split the network. Each proposal
measures the network once, so cheap measures (`degrees`, `assortativity`, triangle
`clustering`) target fast and spectral ones cost an eigenvalue problem per swap.

Another transform, `rewired`, makes a given number of random degree-preserving swaps:
a null model that keeps the degrees and randomizes everything else.

## See also

- {class}`barnet.TargetedTransform`, {class}`barnet.RewiredTransform`, {class}`barnet.ConnectedTransform` and the
  [configuration reference](../reference/configuration.md).
- Tutorial {doc}`../tutorials/t10-network-study`, which runs this design end to end.
