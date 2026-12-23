---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T7. Across experiments

**You will learn** to keep track of a project's experiments: the store's catalog, SQL
queries across every stored table, the evidence trace that ties a note's claims to the
experiments behind them, and pruning the run cache. **You need** {doc}`t5-experiments`;
{doc}`t6-sensitivity` helps.

{download}`Download this tutorial as a notebook <notebooks/t7-across-experiments.ipynb>`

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
# The project of T5 and T6, rebuilt so that this tutorial runs on its own.
import json
from pathlib import Path

from barnet.experiments import ExperimentConfig, load_plugins, run_experiment

Path("pyproject.toml").write_text(
    '[project]\nname = "toy-project"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n\n'
    '[tool.barnet]\nplugins = ["toy_studies"]\nconfigs = "configs"\nevidence = ["notes/*.md"]\n'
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
CONFIGS = {
    "depth-sweep": {
        "name": "depth-sweep",
        "base": {"market": MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
        "replications": 20,
        "seed": 11,
        "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
        "study": "depth-sweep",
    },
    "screening": {
        "name": "screening",
        "base": {"market": MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2]}],
        "replications": 10,
        "seed": 5,
        "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
        "sample": {"method": "morris", "size": 10, "parameters": [
            {"path": "market.delta", "low": 0.8, "high": 0.98},
            {"path": "market.topology.link_probability", "low": 0.3, "high": 0.9},
        ]},
    },
}
load_plugins(Path("."))
for name, config in CONFIGS.items():
    Path(f"configs/{name}.json").write_text(json.dumps(config, indent=2))
    run_experiment(ExperimentConfig.model_validate(config), Path("experiments"))
```

The project now has two stored experiments, `depth-sweep` (T5) and `screening` (T6),
and its `[tool.barnet]` table also names its notes, `notes/*.md`, as evidence files.

## The catalog

```{code-cell} python
!barnet index
```

One row per stored experiment: its study, the committed configuration that defines it
and whether the stored one still matches it, its design and size, its disk use, and its
provenance: the commits and code fingerprints of its rows, whether any row comes from
an uncommitted tree, and whether today's code would recompute it.

## SQL across experiments

`barnet query` runs a SELECT over views of every stored table, in place (DuckDB). The
`runs` view holds the population rows of every experiment, with an `experiment`
column; column names with dots go in double quotes.

```{code-cell} python
!barnet query 'select experiment, count(*) as runs, round(avg(trade_rate), 3) as trade_rate from runs group by all order by all'
```

```{code-cell} python
!barnet query "select \"population.depth\" as depth, round(avg(trade_rate), 3) as trade_rate, round(avg(rejection_rate), 3) as rejection_rate from runs where experiment = 'depth-sweep' group by all order by all"
```

From Python, {func}`~barnet.experiments.index.query` returns a DataFrame:

```{code-cell} python
from barnet.experiments.index import query

query(Path("experiments"), Path("."), "select * from experiments").T.head(12)
```

## Evidence

A research note makes a claim and cites the experiment behind it, with the evidence
line `barnet analyze` prints (T5). Here is a note with one:

```{code-cell} python
from datetime import date

from barnet.analysis import analyze
from barnet.experiments import load_results

report = analyze(
    load_results(Path("experiments"), "depth-sweep"),
    day=date.today(),
    config_path="configs/depth-sweep.json",
    allow_mixed=True,  # this page may be built from a working copy of barnet (T5)
)
Path("notes").mkdir(exist_ok=True)
Path("notes/depth.md").write_text(
    "# Depth and trade\n\nWhat the depth sweep shows about the trade rate:\n\n"
    + report.evidence[0]
    + "\n"
)
print(Path("notes/depth.md").read_text())
```

`barnet evidence` traces every evidence line in the project's evidence files back to
the store, and grades it:

```{code-cell} python
!barnet evidence
```

A line is `current` when its experiment matches the committed configuration, the
cited commit, a clean tree and today's code. Here the statuses depend on how this page
was built: from an uncommitted working copy the rows are `dirty`. Later, when barnet's
code changes, the line becomes `code changed`: still valid as recorded, but a rerun
would recompute it. `--write FILE` saves the report, to commit as a checklist.

## Pruning

A rerun under other code, or with `--replace`, leaves the old runs in the cache. Here
the depth sweep is rerun with ten replications instead of twenty, replacing its table:

```{code-cell} python
smaller = {**CONFIGS["depth-sweep"], "replications": 10}
Path("configs/depth-sweep.json").write_text(json.dumps(smaller, indent=2))
!barnet run configs/depth-sweep.json --replace
```

The runs of the ten markets it dropped (fifty, with their reference runs) are still in
the run cache. `barnet prune` reports what no
results table references, and deletes it only with `--apply`:

```{code-cell} python
!barnet prune
```

```{code-cell} python
!barnet prune --apply
```

The evidence line in the note now cites a table that no longer exists in that form:

```{code-cell} python
!barnet evidence
```

Its experiment no longer has the R it states, so the line is a `mismatch`: the note's
claim must be re-cited, or the old experiment restored
({doc}`../how-to/replace-and-restore`).

## What you have seen

- `barnet index`: the catalog of the store.
- `barnet query`: SQL over every stored table.
- `barnet evidence`: claims traced to their experiments, and graded.
- `barnet prune`: the cache records no table references.

**Next:** {doc}`t8-extending`, extending barnet with a topology and a metric of your own.

**Go further:** {doc}`../how-to/query-the-store`; {doc}`../explanation/reproducibility`; the {doc}`../reference/cli` and {func}`barnet.experiments.index.query` in the reference.
