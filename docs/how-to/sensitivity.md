---
file_format: mystnb
kernelspec:
  name: python3
---

# Run a sensitivity analysis

A sampled experiment runs every arm (grid point) at every point of a sample of
continuous parameters. Its sensitivity analysis says how much each parameter moves a
metric: Morris screening (mu\* and sigma) or Sobol indices (S1 and ST).

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## Sample the parameters

The `sample` block names scalar fields of the run configuration by dotted path, as
axes do, with their ranges. Here a Morris sample of the discount factor and the link
probability of a random market, with depth-1 agents:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "screening",
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 4, "n_s": 4, "link_probability": 0.5},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "replications": 10,
    "seed": 2,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
    "sample": {
        "method": "morris",
        "size": 8,
        "levels": 4,
        "parameters": [
            {"path": "market.delta", "low": 0.8, "high": 0.98},
            {"path": "market.topology.link_probability", "low": 0.3, "high": 0.9},
        ],
    },
})
config.sample.points()
```

Morris draws `size` trajectories of D + 1 points (D parameters) on a grid of `levels`
levels: 8 × 3 = 24 points here, each run in every replication, with common seeds
across points. For Sobol indices use `"method": "saltelli"`, whose `size` is a power
of 2, N, giving N (D + 2) points; `"random"` draws independent points for
exploration. A parameter can be `integer` or `log`.

```{code-cell} python
results = run_experiment(config, Path("experiments"))
results.computed
```

## Compute the indices

```{code-cell} python
import pandas as pd

from barnet.analysis import sensitivity
from barnet.experiments import load_results

report = sensitivity(load_results(Path("experiments"), "screening"), "trade_rate", allow_mixed=True)
arm = report.arms[0]
pd.DataFrame(
    [(i.parameter, i.index, i.estimate, i.low, i.high) for i in arm.indices],
    columns=["parameter", "index", "estimate", "95% low", "95% high"],
)
```

The quantity analyzed is the replication mean at each sample point, so the indices are
those of the expected metric, not of one market draw. mu\* is the mean absolute
elementary effect per unit of the parameter's range, with a bootstrap interval; sigma
their spread, a sign of nonlinearity or interaction.

```{code-cell} python
arm.noise_share, arm.flagged
```

The replication means are noisy. The noise share is the variance the noise adds to the
means across points, as a share of their variance; an arm whose share exceeds the
threshold (0.1 by default), or is unknown, is flagged: its indices may reflect market
draws rather than the parameters. More replications lower it.

## In a study

A study with `sensitivity=True` reports every metric's indices when
`barnet analyze` runs it, and the study's figures (Sobol bars, main effects,
signal and noise) are drawn with `barnet analyze --figures DIR`. See
[Set up a project](set-up-a-project.md) for registering a study.

## See also

- {func}`barnet.analysis.sensitivity`, {class}`barnet.experiments.SampleSettings`.
- The methods: Morris (1991) and Campolongo, Cariboni and Saltelli (2007) for
  screening; Saltelli et al. (2010) for the Sobol estimator.
