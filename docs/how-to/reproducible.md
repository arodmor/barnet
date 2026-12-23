---
file_format: mystnb
kernelspec:
  name: python3
---

# Make an experiment reproducible

A stored result is reproducible when its configuration is committed, the code that
computed it is known, and the run can be repeated to the same numbers. barnet records
what it needs for each; this guide shows where, and what to do so that a result can be
cited.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## Seeds

One experiment seed determines every random draw. Each run's seed is drawn from it by
replication (and, under independent pairing, by grid point), so adding replications,
axes or values leaves the existing runs' seeds unchanged:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "random-markets",
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 4, "n_s": 4, "link_probability": 0.5},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "replications": 3,
    "seed": 7,
    "metrics": [{"kind": "rates"}],
})
results = run_experiment(config, Path("experiments"))
results.table[["replication", "reference", "run_seed", "trade_rate"]]
```

Under the default `"common"` pairing, every grid point of a replication plays the same
market (common random numbers), so differences between arms are paired.

## What each row records

Every row carries its run id and its provenance:

```{code-cell} python
results.table[["run_id", "code_fingerprint", "commit", "dirty", "version.barnet"]].head(2)
```

- **`run_id`:** a SHA-256 of everything that determines the run's numbers: its run
  configuration, run seed, reference population, metrics, the code fingerprint and the
  results schema. The run cache is keyed by it, so a run is computed once.
- **`code_fingerprint`:** a SHA-256 of barnet's source files. Any change to the code
  changes it, and so every run id.
- **`commit`** and **`dirty`:** the commit barnet's code came from and whether it had
  uncommitted changes. An editable checkout reports its own state, an install from git
  the commit it was installed from, and a release the commit it was built from.
- **`python`** and **`version.*`:** the versions of Python and the main dependencies.

```{code-cell} python
from barnet.experiments import code_fingerprint

(results.table["code_fingerprint"] == code_fingerprint()).all()
```

## Run from a committed state

Commit the configuration, then run it with `--require-clean`, which refuses to run if
barnet's own source has uncommitted changes, before anything is written:

```bash
git add configs/random-markets.json && git commit -m "feat: random-markets experiment"
barnet run configs/random-markets.json --require-clean
```

A research project that installs barnet as a pinned dependency records the commit of
that pin. Its own commit is not recorded, so commit the configuration in the project
before running it.

## Repeat a run

Running the same configuration again under the same code reuses every run from the
cache, and a fresh store recomputes the same numbers:

```{code-cell} python
again = run_experiment(config, Path("elsewhere"))
again.computed, (again.table["trade_rate"].values == results.table["trade_rate"].values).all()
```

Under other code (a new fingerprint) every run id changes. `barnet run` then refuses to
replace the stored table unless given `--replace`; see
[Replace and restore a stored experiment](replace-and-restore.md).

## Cite a result

`barnet analyze` prints evidence lines that end in a citation of the experiment:
its configuration file, R, seed, commit, tree state and versions. `barnet evidence`
traces each cited line back to the store and says whether it still matches; see
[Query the store](query-the-store.md#trace-the-evidence).

## See also

- {func}`barnet.experiments.run_id`, {func}`barnet.experiments.run_seed` and
  {func}`barnet.experiments.code_fingerprint`.
