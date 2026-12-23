---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T6. Sensitivity analysis

**You will learn** to sample a market's continuous parameters, screen them with Morris's
method, measure them with Sobol indices, read the noise shares that say when the indices
can be trusted, and draw the main effects. **You need** {doc}`t5-experiments`.

{download}`Download this tutorial as a notebook <notebooks/t6-sensitivity.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

```{code-cell} python
:tags: [hide-input]
# The project of T5, rebuilt so that this tutorial runs on its own.
import json
from pathlib import Path

Path("pyproject.toml").write_text(
    '[project]\nname = "toy-project"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n\n'
    '[tool.barnet]\nplugins = ["toy_studies"]\nconfigs = "configs"\n'
)
Path("toy_studies.py").write_text(
    "from barnet.analysis import Study, SummarySpec, register_study\n\n"
    "register_study(Study(\n"
    '    "depth-sweep",\n'
    '    "Depth-k agents in random markets",\n'
    "    summaries=(\n"
    '        SummarySpec("Trade rate by depth", "trade_rate", baseline=None),\n'
    '        SummarySpec("Dispersion gap by depth", "dispersion_gap", baseline=None),\n'
    "    ),\n"
    "))\n"
)
Path("configs").mkdir(exist_ok=True)
MARKET = {
    "topology": {"kind": "random_bipartite", "n_b": 5, "n_s": 5, "link_probability": 0.5},
    "types": {"kind": "uniform"},
    "delta": 0.9,
}
Path("configs/depth-sweep.json").write_text(json.dumps({
    "name": "depth-sweep",
    "base": {"market": MARKET, "population": {"kind": "local_talamas", "depth": 1}},
    "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
    "replications": 20,
    "seed": 11,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
    "study": "depth-sweep",
}, indent=2))
```

## Which parameters matter?

T5 fixed the market's discount factor $\delta = 0.9$ and link probability 0.5. A
**sampled experiment** varies them instead: it runs every arm (here, depths 1 and 2) at
every point of a sample of the two parameters, ten markets per point, with common seeds
across points. A `sample` block names the parameters by their path in the run
configuration, with their ranges:

```{code-cell} python
SAMPLED = {
    "base": {"market": MARKET, "population": {"kind": "local_talamas", "depth": 1}},
    "axes": [{"path": "population.depth", "values": [1, 2]}],
    "replications": 10,
    "seed": 5,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
}
PARAMETERS = [
    {"path": "market.delta", "low": 0.8, "high": 0.98},
    {"path": "market.topology.link_probability", "low": 0.3, "high": 0.9},
]
screening = {**SAMPLED, "name": "screening",
             "sample": {"method": "morris", "size": 10, "parameters": PARAMETERS}}
Path("configs/screening.json").write_text(json.dumps(screening, indent=2))
```

## A Morris screen

Morris's method moves one parameter at a time along `size` trajectories (here 10, of
three points each) and records each move's effect on a metric. `mu_star` is the mean
absolute effect: how much a parameter moves the metric over its range; `sigma` is their
spread, a sign of nonlinearity or interaction with the other parameter.

```{code-cell} python
!barnet run configs/screening.json
```

```{code-cell} python
import pandas as pd

from barnet.analysis import sensitivity
from barnet.experiments import load_results

store = Path("experiments")


def indices_table(report):
    """One row per arm, parameter and index: the estimate and its 95% interval."""
    rows = []
    for arm in report.arms:
        for index in arm.indices:
            rows.append({
                "depth": arm.cells["population.depth"],
                "noise share": arm.noise_share,
                "flagged": arm.flagged,
                "parameter": index.parameter.split(".")[-1],
                "index": index.index,
                "estimate": index.estimate,
                "95% low": index.low,
                "95% high": index.high,
            })
    return pd.DataFrame(rows).round(3)


morris = sensitivity(load_results(store, "screening"), "trade_rate", allow_mixed=True)
indices_table(morris)
```

(`allow_mixed=True` accepts rows from a dirty tree of barnet's own, as explained in T5.)

## Noise shares

Each point's metric is a mean over ten random markets, so it is noisy, and some of the
indices' variation is market draws, not the parameters. The **noise share** estimates
that part, from two halves of the replications; above 0.1 an arm is **flagged**: its
indices may reflect noise. With ten replications several arms are flagged here. More
replications, at the same points, lower the noise share.

## Sobol indices

A Saltelli sample, of $N (D + 2)$ points for $D$ parameters and a base size $N$ (a
power of 2), gives Sobol indices: **S1**, the share of the metric's variance due to a
parameter alone, and **ST**, its total share including interactions, each with a 95%
bootstrap interval.

```{code-cell} python
from barnet.experiments import ExperimentConfig, run_experiment

sobol = ExperimentConfig.model_validate({
    **SAMPLED,
    "name": "sobol",
    "sample": {"method": "saltelli", "size": 32, "parameters": PARAMETERS},
})
Path("configs/sobol.json").write_text(sobol.model_dump_json(indent=2))
results = run_experiment(sobol, store)
print(f"{sobol.sample.points()} sample points, {results.computed} runs")
indices_table(sensitivity(load_results(store, "sobol"), "price_variance", allow_mixed=True))
```

(From Python, {func}`~barnet.experiments.run_experiment` does what `barnet run` does.)

An estimate a little below 0 is estimation error around 0; its bootstrap interval shows
how wide that error is. Morris's sigma has no interval.

## Figures

{func}`~barnet.analysis.sobol_figure` draws the indices with their intervals, one panel
per arm:

```{code-cell} python
from barnet.analysis import main_effects_figure, sobol_figure

sobol_figure(load_results(store, "sobol"), "price_variance", allow_mixed=True)
```

{func}`~barnet.analysis.main_effects_figure` shows how the metric's mean moves along each
parameter: arms by rows, parameters by columns.

```{code-cell} python
main_effects_figure(load_results(store, "sobol"), "price_variance", allow_mixed=True)
```

In a study, `sensitivity=True` reports every metric's indices with `barnet analyze`,
and figure specifications draw these figures with `barnet analyze --figures`.

## What you have seen

- Sampled experiments: a `sample` block over paths of the run configuration.
- Morris's mu* and sigma for screening, Sobol's S1 and ST for measuring.
- Noise shares and flags, and the figures.

**Next:** {doc}`t7-across-experiments`, managing the experiments the project now has.

**Go further:** {doc}`../how-to/sensitivity`; {doc}`../explanation/statistics`; {func}`barnet.analysis.sensitivity` and {class}`barnet.experiments.SampleSettings` in the reference.
