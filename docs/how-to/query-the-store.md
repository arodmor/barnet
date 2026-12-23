---
file_format: mystnb
kernelspec:
  name: python3
---

# Query the store

`barnet run` writes each experiment to `experiments/<name>/`, a local directory that is
not committed:

- the configuration (`config.json`);
- the results table (`results.parquet`, one row per run);
- optional tables: `cross_checks.parquet`, `simulation_intervals.parquet`,
  `time_paths.parquet` and `sample.parquet`;
- the run cache (`runs/<run id>.json`).

The committed configurations and `barnet run` recreate any experiment. Four commands
read the whole store: `barnet index`, `barnet query`, `barnet evidence` and
`barnet prune`. They read the settings of the project they run in (`--repo`, by
default the current directory); see [Set up a project](set-up-a-project.md).

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

This guide's project has two committed configurations, a study, and notes with
evidence lines:

```{code-cell} python
%%writefile pyproject.toml
[tool.barnet]
plugins = ["studies"]
configs = "configs"
evidence = ["notes.md"]
```

```{code-cell} python
%%writefile studies.py
from barnet.analysis import Study, SummarySpec, register_study

register_study(Study(
    "by-depth",
    "The trade rate by depth",
    summaries=(SummarySpec("Trade rate by depth", "trade_rate", baseline=None),),
))
```

```{code-cell} python
import json
from pathlib import Path

from barnet import talamas_m_prime, talamas_w

Path("configs").mkdir()
for name, market in [("w-depth", talamas_w(delta=0.95)), ("m-depth", talamas_m_prime(delta=0.95))]:
    config = {
        "name": name,
        "base": {
            "market": market.model_dump(mode="json"),
            "population": {"kind": "local_talamas", "depth": 1},
        },
        "axes": [{"path": "population.depth", "values": [1, 2, None]}],
        "replications": 2,
        "seed": 1,
        "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
        "study": "by-depth",
    }
    Path(f"configs/{name}.json").write_text(json.dumps(config, indent=2))
```

```{code-cell} python
!barnet run configs/w-depth.json
!barnet run configs/m-depth.json
```

## The catalog

```{code-cell} python
!barnet index
```

One row per stored experiment: its study, the committed configuration that defines it
and whether it still matches, the design, the sizes and disk use, and the provenance
(commits, code fingerprints, dirty rows, and whether today's code would recompute it).
Disk use counts the blocks files occupy, as `du` does, not their lengths. An invalid
committed configuration, or two files defining one experiment, is an error.

## SQL over the stored tables

```{code-cell} python
!barnet query 'select experiment, "population.depth", avg(trade_rate) as trade_rate from runs group by all order by all'
```

`barnet query` runs SQL (DuckDB) over the stored tables in place, through these views:

- `experiments`: the catalog;
- `runs`: the population rows of every experiment, columns unioned by name, with
  `experiment`;
- `reference_runs`;
- `unique_runs`: one row per run id;
- `intervals`, `paths`, `samples` and `cross_checks`;
- `agents` and `agent_intervals`, the agent table and a simulated agent table's intervals.

Quote column names with dots (`"population.depth"`). Missing values print as `—`; in
the depth column, a missing depth is depth infinity (`None` in the configuration). Only single SELECT statements
run, so a query cannot write files; it can still read any file DuckDB opens
(`read_csv('...')`). `--csv PATH` and `--parquet PATH` write the full result;
otherwise up to `--limit` rows are printed. From Python,
{func}`barnet.experiments.index.query` returns a pandas DataFrame.

## Trace the evidence

A note's claim cites the experiment behind it with the evidence line that
`barnet analyze` prints:

```{code-cell} python
!barnet analyze configs/w-depth.json --allow-mixed
```

(`--allow-mixed` accepts rows from several code versions or from a dirty tree, and the
report then says so. The tree is barnet's own, not your project's: the checkout barnet
runs from, or the commit an installed barnet was built from. This page may be built
from a working copy of barnet, hence the flag. With a released barnet, or a clean
checkout of it, leave it out; `barnet run --require-clean` refuses to run from a dirty
one.) The last line
is the evidence line. Put it in a note:

```{code-cell} python
from datetime import date

from barnet.analysis import analyze
from barnet.experiments import load_plugins, load_results

load_plugins(Path("."))
report = analyze(
    load_results(Path("experiments"), "w-depth"),
    day=date.today(),
    config_path="configs/w-depth.json",
    allow_mixed=True,
)
Path("notes.md").write_text(report.evidence[0] + "\n")
```

```{code-cell} python
!barnet evidence --write evidence-trace.md
```

Every evidence line of the project's `evidence` files that cites `barnet run <config>`
is linked to its stored experiment, with a status:

| Status | Meaning |
|---|---|
| `current` | Matches the committed configuration, the cited commit, a clean tree and today's code. |
| `code changed` | Computed by older code: valid as recorded, but a rerun recomputes it. |
| `config changed` | The committed file no longer equals what ran. |
| `dirty` | Some rows come from an uncommitted tree. |
| `mismatch` | The stored commits, seed, R, tree (a stated dirty tree) or number of code fingerprints differ from the line, or the line cites no commit. |
| `missing` | The configuration file or the stored experiment does not exist. |
| `unreadable` | The line cites an experiment in a form the trace cannot read. |

Lines citing no experiment are listed apart. `--write` also writes the report to a
file, to commit as a checklist.

## Reclaim disk space

```{code-cell} python
!barnet prune
```

`barnet prune` reports the disk use of each experiment and the run-cache records that
no results table references (left by reruns under other code), plus leftover partial
writes. It is a dry run unless given `--apply`, which deletes only those files.
Experiments without a committed configuration are reported, never deleted. A run cache
that is a symbolic link is not followed. Do not prune while an experiment is running:
its results table is written at the end, so its fresh records are unreferenced until
then.

## See also

- {func}`barnet.experiments.index.catalog`, {func}`barnet.experiments.index.query`,
  {func}`barnet.experiments.index.trace_evidence` and
  {func}`barnet.experiments.index.prune`.
- The [command-line reference](../reference/cli.md).
