---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T4. The simulator

**You will learn** to play a market period by period, read its event log, estimate a
run's metrics with batch-means intervals in a simulated experiment, and check those
intervals against exact values. **You need** {doc}`t2-depth-k-agents`.

{download}`Download this tutorial as a notebook <notebooks/t4-simulator.ipynb>`

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## Why simulate?

With fixed strategies, every period is drawn the same way, so the exact evaluator
computes the outcome without simulation (T2). The simulator plays the market period by
period instead. It is needed for anything that depends on history, such as agents that
learn, and it checks the evaluator: in barnet's baseline both must agree.

## An event log

Market W with depth-1 agents, simulated for 2,000 periods:

```{code-cell} python
from itertools import islice

from barnet import RunConfig, simulate, talamas_w

run = RunConfig.model_validate({
    "market": talamas_w(delta=0.95).model_dump(mode="json"),
    "population": {"kind": "local_talamas", "depth": 1},
})
log = simulate(run, run_seed=0, periods=2000)
for event in islice(log, 6):
    print(event)
```

Each period has an offer (accepted or rejected) or no offer; a trade replaces the two
traders by exact copies. The proposers are drawn from the run seed's `"proposers"`
stream, so the same seed gives the same history.

## Against the exact value

The share of periods with a trade approaches the evaluator's exact trade mass:

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from barnet import PeriodEnd, evaluate

exact = evaluate(run, run_seed=0).trade_mass
traded = log.outcome == PeriodEnd.TRADED
running = np.cumsum(traded) / np.arange(1, log.periods + 1)

figure, axes = plt.subplots(figsize=(5, 2.5))
axes.plot(running, label="share of periods with a trade so far")
axes.axhline(exact, color="black", linestyle="--", label=f"exact trade mass ({exact:g})")
axes.set_xlabel("period")
axes.set_ylim(0.5, 1)
axes.legend(loc="lower right")
plt.show()
```

The early periods wander; that is why a simulated estimate needs an interval, and why
the first periods of a chain may be discarded as warm-up.

## A simulated experiment

An experiment with a `simulation` block simulates every run (other than the exact
reference runs) in several independent **chains**. For each run barnet:

1. discards a warm-up (MSER-5 by default);
2. estimates every metric on the pooled periods of all chains;
3. cuts each chain into batches and takes the 95% interval's half-width from the
   batch estimates, with split-$\hat R$ across chains as a convergence check;
4. doubles the periods until the target metric is precise enough.

Here, random markets of four buyers and four sellers, depths 1 and 2, twenty
replications, with a target half-width of 0.03 on the trade rate:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

design = {
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 4, "n_s": 4, "link_probability": 0.6},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{"path": "population.depth", "values": [1, 2]}],
    "replications": 20,
    "seed": 3,
    "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
}
simulated = ExperimentConfig.model_validate({
    **design,
    "name": "simulated",
    "simulation": {
        "chains": 4,
        "initial_periods": 1000,
        "target": {"metric": "trade_rate", "half_width": 0.03},
    },
})
results = run_experiment(simulated, Path("experiments"))
results.intervals[["metric", "estimate", "low", "high", "rhat"]].head(6).round(4)
```

Every simulated run has an interval for each smooth metric (rates, price moments);
{doc}`../explanation/statistics` explains why distances and absolute values get none.

## Do the intervals cover the truth?

Because these agents have fixed strategies, the same design evaluated exactly gives
each run's true values: the experiment's **exact twin**. About 95% of the 95% intervals
should cover them:

```{code-cell} python
import pandas as pd

from barnet.analysis import coverage
from barnet.experiments import load_results

twin = ExperimentConfig.model_validate({**design, "name": "simulated-exact"})
run_experiment(twin, Path("experiments"))
report = coverage(
    load_results(Path("experiments"), "simulated"),
    load_results(Path("experiments"), "simulated-exact"),
    allow_mixed=True,  # this page may be built from a working copy of barnet (T5)
)
pd.DataFrame(
    [(m.metric, m.compared, m.covered, m.low, m.high) for m in report.metrics],
    columns=["metric", "runs", "covered", "95% low", "95% high"],
).round(3)
```

The last two columns are a Clopper-Pearson interval for the share of runs covered. With
forty runs it is wide: checking coverage closely takes many more runs. In a study,
`coverage=True` runs this check with `barnet analyze`.

## What you have seen

- The event log of a simulated run, and its convergence to the exact value.
- Simulated experiments: chains, warm-up, batch-means intervals and $\hat R$.
- The exact twin as a check of the intervals.

**Next:** {doc}`t5-experiments`, your first experiment from a configuration file.

**Go further:** {doc}`../explanation/statistics`; {func}`~barnet.simulate`, {class}`barnet.experiments.SimulationSettings` and {func}`barnet.analysis.coverage` in the reference.
