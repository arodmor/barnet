---
file_format: mystnb
kernelspec:
  name: python3
---

# Compare boundary rules

A depth-k agent models the market only to k links from herself. A boundary rule says
what she assumes about the agents at the edge of that view: truncation (they have no
other partners), pessimistic (they gain nothing from trade) or prior (each has an
unseen partner of typical quality). This guide compares the rules on the same random
markets, paired by replication. Which rule fits which question is explained in
[Depth-k agents and boundary rules](../explanation/depth-k-agents.md).

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## An axis over the rules

An axis can take whole components as its values. `labels` name them in the results
table:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "boundary-rules",
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 5, "n_s": 5, "link_probability": 0.4},
            "types": {"kind": "uniform"},
            "delta": 0.95,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [
        {
            "path": "population.boundary",
            "values": [{"kind": "truncation"}, {"kind": "pessimistic"}, {"kind": "prior"}],
            "labels": ["truncation", "pessimistic", "prior"],
        },
        {"path": "population.depth", "values": [1, 2]},
    ],
    "replications": 30,
    "seed": 3,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
})
results = run_experiment(config, Path("experiments"))
results.computed
```

Under common pairing every rule plays the same 30 markets in a replication, so the
differences between rules are paired.

## Summarize along the rule

{func}`barnet.analysis.summarize` gives each arm's mean with its interval, and each
arm's paired difference from a baseline, here truncation, grouped by the other axes
(the depth):

```{code-cell} python
import pandas as pd

from barnet.analysis import summarize
from barnet.experiments import load_results

summary = summarize(
    load_results(Path("experiments"), "boundary-rules"),
    "dispersion_gap",
    swept="population.boundary",
    baseline="truncation",
    allow_mixed=True,  # this page may be built from a working copy of barnet (T5)
)
pd.DataFrame([
    {
        "depth": c.fixed["population.depth"],
        "rule": c.arm,
        "minus truncation": c.difference.estimate,
        "95% low": c.difference.low,
        "95% high": c.difference.high,
        "R": c.difference.units,
    }
    for c in summary.contrasts
])
```

The interval is a paired t interval over replications. A metric that is undefined in a
replication (a dispersion gap without trades) is left out of that replication's
difference and counted in `missing`. With many contrasts, adjust for multiplicity
before reading any one as a finding; for an evidence line to cite, put the summary in
a study and run `barnet analyze` (see [Set up a project](set-up-a-project.md)).

## Other comparisons

The same pattern compares local networks (`population.local_network`: `induced` or
`tree`), depths by side (`population.depth` with `{"buyers": 1, "sellers": 2}`), or
any other component of the run.

## See also

- {class}`barnet.Truncation`, {class}`barnet.Pessimistic`, {class}`barnet.Prior` and
  {class}`barnet.LocalTalamas`.
- {func}`barnet.analysis.summarize`.
