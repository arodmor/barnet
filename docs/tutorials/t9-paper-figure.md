---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T9. A paper figure

**You will learn** to turn stored results into a figure for a paper: drawn in barnet's
figure style, written as PDF, PNG and PGF with the experiment's provenance, and set in
a LaTeX document; and to have a study write its figures for you. **You need**
{doc}`t5-experiments`, and LaTeX with `pdflatex` for the PGF steps.

{download}`Download this tutorial as a notebook <notebooks/t9-paper-figure.ipynb>`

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
# The project of T5, rebuilt and run so that this tutorial runs on its own.
import json
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

Path("pyproject.toml").write_text(
    '[project]\nname = "toy-project"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n\n'
    '[tool.barnet]\nplugins = ["toy_studies"]\nconfigs = "configs"\n'
)
Path("configs").mkdir(exist_ok=True)
DEPTH_SWEEP = {
    "name": "depth-sweep",
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 5, "n_s": 5, "link_probability": 0.5},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
    "replications": 20,
    "seed": 11,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
    "study": "depth-sweep",
}
Path("configs/depth-sweep.json").write_text(json.dumps(DEPTH_SWEEP, indent=2))
run_experiment(ExperimentConfig.model_validate(DEPTH_SWEEP), Path("experiments"))
```

## A figure from stored results

{func}`~barnet.analysis.sweep_figure` draws a metric along a swept axis: one line per
group of the other axes, each point an arm's mean over the markets with its 95%
interval, and unbounded depth drawn one step beyond the largest.

```{code-cell} python
from barnet.analysis import sweep_figure
from barnet.experiments import load_results

stored = load_results(Path("experiments"), "depth-sweep")
figure = sweep_figure(stored, "trade_rate", allow_mixed=True)
figure
```

(`allow_mixed=True` accepts rows from a dirty tree of barnet's own, as explained in T5.) The figure uses
barnet's style: sizes for a single journal column (`width="double"` spans two), a
palette that stays distinguishable under color-vision deficiencies, and a marker per
line as well as a color.

## Write it, with its provenance

A figure in a paper should say where it came from. {func}`~barnet.analysis.save_figure`
writes it with a title and a provenance string, here the experiment's citation, built
from the rows' recorded commits and versions:

```{code-cell} python
from barnet.analysis import save_figure, table_provenance

config = stored.config
provenance = (
    f"barnet run configs/{config.name}.json; R = {config.replications}; seed {config.seed}; "
    + table_provenance(stored.table, allow_mixed=True).describe()
)
files = save_figure(
    figure,
    Path("figures/trade-by-depth"),
    title="Trade rate by depth",
    provenance=provenance,
    formats=("pdf", "png", "pgf"),
)
for path in files:
    print(path, path.stat().st_size, "bytes")
```

The PDF records the provenance in its Subject, the PNG in its Description, and the PGF
in its first lines:

```{code-cell} python
print("\n".join(Path("figures/trade-by-depth.pgf").read_text().splitlines()[:2]))
```

Written again from the same results, each file is byte-identical, so a figure in a
paper's repository changes only when its data or barnet's code does.

## Set it in a paper

A PGF figure is drawn by LaTeX itself, so its text is set in the paper's fonts and
sizes. Include it with `\input`, after loading `pgf`:

```{code-cell} python
Path("figures/paper.tex").write_text(r"""\documentclass{article}
\usepackage{pgf}
\begin{document}
Depth-$k$ agents trade less at $k = 1$ in these toy markets (Figure~\ref{fig:trade}).

\begin{figure}[h]
  \centering
  \input{trade-by-depth.pgf}
  \caption{Trade rate by depth, with 95\% intervals.}
  \label{fig:trade}
\end{figure}
\end{document}
""")
```

```{code-cell} python
import subprocess

result = subprocess.run(
    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
    cwd="figures",
    capture_output=True,
    text=True,
)
print("compiled" if result.returncode == 0 else result.stdout[-1500:])
print("paper.pdf:", Path("figures/paper.pdf").stat().st_size, "bytes")
```

In the PGF, barnet writes its own symbols (∞ for unbounded depth) as LaTeX math and
escapes `_`, `&` and `#` outside math (metric names such as `trade_rate` have
underscores), so barnet's figures compile in a plain document (barnet tests this with
pdflatex). Other LaTeX special characters (`%`, `{`, `^`, ...) in labels of your own
must be escaped by you.

## Let a study write its figures

A study can declare its figures; `barnet analyze --figures DIR` then draws and writes
them, with the citation as provenance, and `--pgf` adds PGF files:

```{code-cell} python
%%writefile toy_studies.py
"""The toy project's studies, registered when barnet imports this plugin."""

from barnet.analysis import Study, SummarySpec, SweepFigure, register_study

register_study(Study(
    "depth-sweep",
    "Depth-k agents in random markets",
    summaries=(
        SummarySpec("Trade rate by depth", "trade_rate", baseline=None),
        SummarySpec("Dispersion gap by depth", "dispersion_gap", baseline=None),
    ),
    figures=(SweepFigure("trade_rate"), SweepFigure("dispersion_gap")),
))
```

```{code-cell} python
!barnet analyze configs/depth-sweep.json --allow-mixed --figures study-figures --pgf | tail -n 4
```

```{code-cell} python
sorted(path.name for path in Path("study-figures").iterdir())
```

## What you have seen

- {func}`~barnet.analysis.sweep_figure` and barnet's figure style.
- {func}`~barnet.analysis.save_figure`: PDF, PNG and PGF, each with its provenance, and
  byte-identical when regenerated.
- A PGF figure in a LaTeX document, and a study that writes its own figures.

Next, {doc}`t10-network-study` makes the network itself the object of study. Or, from
here, the {doc}`../how-to/index` answer specific tasks, the {doc}`../explanation/index`
give the reasons, and the {doc}`../reference/index` lists everything barnet offers.
