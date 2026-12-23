---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T5. Experiments

**You will learn** to set up a small research project, write an experiment
configuration, run it with `barnet run`, find its results in the store, analyze it
with a study, read its provenance, and rerun it safely. **You need** {doc}`t2-depth-k-agents`.
Tutorials T6–T9 continue this project.

{download}`Download this tutorial as a notebook <notebooks/t5-experiments.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## A project

A project is a directory with a `pyproject.toml` whose `[tool.barnet]` table tells
barnet's commands where things are: plugin modules to import (the project's own
studies and components), and the directory of its committed configurations. The
commands read the settings of the project they run in: the current directory, or
`--repo`. The project needs no git repository or virtual environment of its own for
this tutorial; a real project is a git repository, so that its configurations and
notes are committed and the evidence trace (T7) can check them.

```{code-cell} python
%%writefile pyproject.toml
[project]
name = "toy-project"
version = "0.1.0"
requires-python = ">=3.12"

[tool.barnet]
plugins = ["toy_studies"]
configs = "configs"
```

A **study** names what `barnet analyze` reports for an experiment. This one summarizes
the trade rate and the dispersion gap along the depth, each against full rationality:

```{code-cell} python
%%writefile toy_studies.py
"""The toy project's studies, registered when barnet imports this plugin."""

from barnet.analysis import Study, SummarySpec, register_study

register_study(Study(
    "depth-sweep",
    "Depth-k agents in random markets",
    summaries=(
        SummarySpec("Trade rate by depth", "trade_rate", baseline=None),
        SummarySpec("Dispersion gap by depth", "dispersion_gap", baseline=None),
    ),
))
```

## An experiment configuration

An experiment is a base run (a market and a population), the axes that vary it, the
number of replications, a seed and the metrics. Here: random markets of five buyers and
five sellers, each pair linked with probability 0.5, uniform types, $\delta = 0.9$;
depth-k agents at $k = 1, 2, 3$ and full rationality (`null`); twenty markets.

```{code-cell} python
import os

os.makedirs("configs", exist_ok=True)
```

```{code-cell} python
%%writefile configs/depth-sweep.json
{
  "name": "depth-sweep",
  "base": {
    "market": {
      "topology": {"kind": "random_bipartite", "n_b": 5, "n_s": 5, "link_probability": 0.5},
      "types": {"kind": "uniform"},
      "delta": 0.9
    },
    "population": {"kind": "local_talamas", "depth": 1}
  },
  "axes": [{"path": "population.depth", "values": [1, 2, 3, null]}],
  "replications": 20,
  "seed": 11,
  "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
  "study": "depth-sweep"
}
```

The market configuration leaves out `kind` and `schema_version`, which T1's printout
showed: they have defaults. `null` depth is unbounded depth, the same as full
rationality, and `baseline=None` in the study's summaries compares each depth with
that arm. Each replication draws one market, and under the default common pairing every depth
plays the same twenty markets, so differences between depths are paired. Every field
is in the {doc}`../reference/configuration`.

## Run it

```{code-cell} python
!barnet run configs/depth-sweep.json
```

Besides the 80 runs, barnet computed a **reference run** for each market: fully
rational agents on the same market and seed, the benchmark of the dispersion gap.

## The store

Results go to `experiments/<name>/`:

```{code-cell} python
from pathlib import Path

for path in sorted(Path("experiments/depth-sweep").iterdir()):
    print(path.name, "(directory)" if path.is_dir() else "")
```

- `config.json`, the configuration that ran;
- `results.parquet`, one row per run;
- `runs/`, the run cache: one record per run, keyed by its run id;
- tables for cross-checks, simulated runs' intervals and time paths, and samples, empty
  here: T4 and T6 fill them.

```{code-cell} python
from barnet.experiments import load_results

stored = load_results(Path("experiments"), "depth-sweep")
arms = stored.table[~stored.table["reference"]]
arms[["replication", "population.depth", "trade_rate", "rejection_rate", "dispersion_gap"]].head(8)
```

## Analyze it

`barnet analyze` runs the study the configuration names and prints a report: each
arm's mean with a 95% interval, paired differences, and an **evidence line** for each
summary, ready to cite in a note.

```{code-cell} python
!barnet analyze configs/depth-sweep.json --allow-mixed
```

(`--allow-mixed` accepts rows from several code versions or from a dirty tree, and the
report then says so. The tree is barnet's own, not your project's: the checkout barnet
runs from, or the commit an installed barnet was built from. This page may be built
from a working copy of barnet, hence the flag. With a released barnet, or a clean
checkout of it, leave it out; `barnet run --require-clean` refuses to run from a dirty
one.)

## Provenance

Every row records what produced it:

```{code-cell} python
arms[["run_id", "code_fingerprint", "commit", "dirty", "version.barnet"]].head(3)
```

The **run id** hashes everything that determines the run's numbers: its configuration,
its seed, the reference, the metrics, and the code fingerprint of barnet's source. The
commit and the dirty flag say which code it was; the versions which dependencies.

## Rerun it

Running the same configuration again computes nothing: every run id is in the cache.

```{code-cell} python
!barnet run configs/depth-sweep.json
```

Change the configuration under the same name, say to forty replications, and the
stored table would change. barnet refuses rather than overwrite results that may back
a claim:

```{code-cell} python
import json

config = json.loads(Path("configs/depth-sweep.json").read_text())
config["replications"] = 40
Path("configs/depth-sweep.json").write_text(json.dumps(config, indent=2))
!barnet run configs/depth-sweep.json; echo "exit code: $?"
```

To replace it deliberately, add `--replace`; to keep both, give the new configuration
another name. Here we put the original back:

```{code-cell} python
config["replications"] = 20
Path("configs/depth-sweep.json").write_text(json.dumps(config, indent=2))
!barnet run configs/depth-sweep.json
```

## What you have seen

- A project: `[tool.barnet]`, a plugin with a study, committed configurations.
- `barnet run`, the store, `barnet analyze` and its evidence lines.
- Provenance per row, the run cache, and the rerun guard.

**Next:** {doc}`t6-sensitivity`, which samples the market's parameters to see which matter.

**Go further:** {doc}`../how-to/run-an-experiment`, {doc}`../how-to/reproducible` and {doc}`../how-to/replace-and-restore`; {doc}`../explanation/reproducibility`; the {doc}`../reference/cli` and the {doc}`../reference/configuration`.
