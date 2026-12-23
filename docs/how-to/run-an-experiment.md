---
file_format: mystnb
kernelspec:
  name: python3
---

# Run an experiment

An experiment is a JSON configuration: a base run (a market and a population of
agents), the axes that vary it, the number of replications, a seed and the metrics to
record. `barnet run` runs every run it describes and stores the results.

```{code-cell} python
:tags: [remove-cell]
# The guide runs in a temporary directory, so the docs build leaves nothing behind.
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## Write the configuration

This one plays Talamàs's Market W at δ = 0.95 with depth-k agents at k = 1, 2 and
infinity (`null`), three replications each, and records the trade rates, the price
moments and the dispersion gap:

```{code-cell} python
%%writefile w-depth.json
{
  "name": "w-depth",
  "base": {
    "market": {
      "topology": {
        "kind": "explicit",
        "buyers": ["b1", "b2", "b3"],
        "sellers": ["s1", "s2"],
        "links": [["b1", "s1"], ["b3", "s1"], ["b3", "s2"], ["b2", "s2"]]
      },
      "types": {
        "kind": "explicit",
        "v": {"b1": 100, "b2": 60, "b3": 50},
        "c": {"s1": 0, "s2": 20}
      },
      "delta": 0.95
    },
    "population": {"kind": "local_talamas", "depth": 1}
  },
  "axes": [{"path": "population.depth", "values": [1, 2, null]}],
  "replications": 3,
  "seed": 1,
  "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}]
}
```

Every field, its type and its default are in the
[configuration reference](../reference/configuration.md). The axis path
`population.depth` names a field of the base run; each value makes one grid point.

## Run it

```{code-cell} python
!barnet run w-depth.json
```

The results are in `experiments/w-depth/`: the configuration, the results table
(`results.parquet`, one row per run) and a run cache. Every grid point also has a
reference run (fully rational agents on the same market and seed), the benchmark of
the dispersion gap. Add `--jobs N` to run in N processes.

## Read the results

```{code-cell} python
from pathlib import Path

from barnet.experiments import load_results

stored = load_results(Path("experiments"), "w-depth")
arms = stored.table[~stored.table["reference"]]
arms[["population.depth", "replication", "trade_rate", "price_variance", "dispersion_gap"]]
```

The results table stores depth infinity as a missing value, so it prints as `<NA>`
(select those rows with `arms["population.depth"].isna()`); the reports of
`barnet analyze` print it as `infinity`. Market W is deterministic (its network and
types are given), so the replications agree; on a random topology each replication draws a new market.

## From Python

The same experiment without a file:

```{code-cell} python
import json

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate(json.loads(Path("w-depth.json").read_text()))
results = run_experiment(config, Path("experiments"))
results.computed, results.reused
```

Nothing is recomputed: every run's id is in the run cache, so the second run reuses
them all. An interrupted run resumes the same way.

## See also

- [Make it reproducible](reproducible.md): commits, provenance and citing results.
- [Query the store](query-the-store.md): the catalog and SQL over every experiment.
- {func}`barnet.experiments.run_experiment` and {class}`barnet.experiments.ExperimentConfig`.
