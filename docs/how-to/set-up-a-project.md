---
file_format: mystnb
kernelspec:
  name: python3
---

# Set up a research project

A research project keeps its own experiment configurations, studies and components in
its own repository, and uses barnet as a dependency. barnet's commands find them
through the `[tool.barnet]` table of the project's `pyproject.toml`.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## Depend on barnet

Pin barnet to a release, or while it is unreleased to a commit, so that every result
records the code it came from:

```bash
uv init my-project && cd my-project
uv add "barnet @ git+https://github.com/arodmor/barnet@<commit>"
```

## Settings

```{code-cell} python
%%writefile pyproject.toml
[project]
name = "my-project"
version = "0.1.0"
requires-python = ">=3.12"

[tool.barnet]
plugins = ["my_project.studies"]
configs = "experiments/configs"
evidence = ["notes/*.md"]
```

- **`plugins`:** modules imported before every command (`run`, `analyze`, `index`,
  `query`, `evidence`, `prune`), with the project directory on the import path. The
  project registers its own studies and components there. A plugin that cannot be
  imported is an error that names it.
- **`configs`** (default `configs`): the directory of the committed experiment
  configurations, searched recursively for `*.json`. The catalog matches each one to
  its stored experiment.
- **`evidence`** (default: none): glob patterns of the files the evidence trace reads,
  each matching file once, patterns in order.

A project without the table gets the defaults. The commands read the settings of the
project in `--repo`, by default the current directory.

```{code-cell} python
from pathlib import Path

from barnet.experiments import project_settings

project_settings(Path("."))
```

## A plugin with a study

A study names what `barnet analyze` reports for an experiment: per-market claims,
paired summaries, sign counts, collapse tests, coverage, sensitivity and figures.

```{code-cell} python
Path("my_project").mkdir()
Path("my_project/__init__.py").write_text("")
```

```{code-cell} python
%%writefile my_project/studies.py
"""The project's studies, registered when barnet imports this plugin."""

from barnet.analysis import Study, SummarySpec, register_study

register_study(Study(
    "price-by-depth",
    "Transaction prices of depth-k agents in Market W",
    summaries=(
        SummarySpec("Mean price by depth", "price_mean", baseline=None),
        SummarySpec("Dispersion gap by depth", "dispersion_gap"),
    ),
))
```

## A committed configuration that names it

```{code-cell} python
import json

from barnet import talamas_w

Path("experiments/configs").mkdir(parents=True)
Path("experiments/configs/price-by-depth.json").write_text(json.dumps({
    "name": "price-by-depth",
    "base": {
        "market": talamas_w(delta=0.95).model_dump(mode="json"),
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
    "replications": 2,
    "seed": 1,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
    "study": "price-by-depth",
}, indent=2))
```

## Run and analyze

```{code-cell} python
!barnet run experiments/configs/price-by-depth.json
```

```{code-cell} python
!barnet analyze experiments/configs/price-by-depth.json --allow-mixed
```

(`--allow-mixed` accepts rows from several code versions or from a dirty tree, and the
report then says so. The tree is barnet's own, not your project's: the checkout barnet
runs from, or the commit an installed barnet was built from. This page may be built
from a working copy of barnet, hence the flag. With a released barnet, or a clean
checkout of it, leave it out; `barnet run --require-clean` refuses to run from a dirty
one.) The report ends with the evidence lines to paste into the project's
notes; [Query the store](query-the-store.md#trace-the-evidence) shows how they are
traced.

## See also

- [Add a component](add-a-component.md): topologies, metrics and agents of your own.
- {func}`barnet.experiments.project_settings`, {func}`barnet.experiments.load_plugins`,
  {func}`barnet.analysis.register_study` and {class}`barnet.analysis.Study`.
