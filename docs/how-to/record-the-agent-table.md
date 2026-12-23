---
file_format: mystnb
kernelspec:
  name: python3
---

# Record the agent table

The results table has one row per run. Questions about agents (does a central seller
get a better price? does a deeper agent err less?) need one row per run **and agent**:
the agent table. It is opt-in per experiment, because it is as long as the runs times
the agents.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## Ask for it

Give the configuration an `agents` block: the agent-level measures of each agent's
place in the network, and the agent outcomes (by default every built-in one):

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "agents",
    "seed": 3,
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 6, "n_s": 6, "link_probability": 0.4},
            "types": {"kind": "uniform"},
            "delta": 0.95,
        },
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "replications": 4,
    "metrics": [{"kind": "rates"}],
    "agents": {"measures": [{"kind": "degree"}, {"kind": "betweenness"}]},
})
results = run_experiment(config, Path("experiments"))
results.agents.head()
```

Each row is one agent in one run: the run's id, whether it is the reference run, the
agent, her group (`buyer` or `seller`), her type and depth, the measures, then the
outcomes:

- `cutoffs`: her own `cutoff`, the fully rational `true_cutoff`, and `cutoff_error`
  (the true cutoff exists only when the reference is fully rational);
- `activity`: whether she `proposes`, and her `acceptance_probability`,
  `proposer_trade_probability` and `trade_probability`;
- `prices`: her `mean_price` given a trade, missing without trades;
- `surplus`: her gain from trade per period, net of the breakdown costs she paid; the
  agents' surpluses sum to the run's welfare.

The agent table is computed from the same evaluation as the run's metrics, so it costs
no second evaluation, and it is cached with its runs. A run without an agent table
keeps its run id, so adding the block later reruns only to add the table.

## Load and query it

The store keeps it as `agents.parquet` beside the results table:

```{code-cell} python
from barnet.experiments import load_results

experiment = load_results(Path("experiments"), "agents")
played = experiment.agents[~experiment.agents["reference"]]
first_run = played[played["run_id"] == played["run_id"].iloc[0]]
first_run[["agent", "group", "degree", "betweenness", "trade_probability", "surplus"]]
```

`barnet query` sees it as the `agents` view; join it to the `runs` view on `run_id` for each run's settings:

```{code-cell} python
!barnet query "SELECT degree, avg(trade_probability) AS trade, count(*) AS agents FROM agents WHERE NOT reference GROUP BY degree ORDER BY degree" --store experiments
```

## Analyze it

{func}`barnet.analysis.agent_summary` relates an agent outcome to an agent measure per
arm: the correlation within each market, averaged over markets with a t interval, and a
pooled slope with intervals clustered by market. Prices are one number for both sides
of a trade, so relate them to one side at a time with `group`:

```{code-cell} python
from barnet.analysis import agent_summary

summary = agent_summary(experiment, "mean_price", "degree", group="seller", allow_mixed=True)
arm = summary.arms[0]
arm.correlation, arm.undefined, arm.slope
```

`undefined` counts the markets where the correlation does not exist: their sellers'
prices or degrees do not vary, as when fewer than two sellers trade. With so few markets
the interval is wide, and it can even pass 1: it is a t interval for the mean of values
bounded by ±1, and needs more replications to mean much.

## From a simulation

With a `simulation` block, the agent table holds each simulated run's pooled estimates,
from the same chains as its metrics, and the store keeps each agent's 95% batch-means
interval beside it, as `agent_intervals.parquet` (the `agent_intervals` view of `barnet
query`). Only an outcome's **smooth columns** get one: probabilities, prices and
surplus. `cutoff`, `true_cutoff` and `cutoff_error` do not depend on the simulation and
have zero width, as has `acceptance_probability` (a stationary receiver accepts a
given offer always or never); `proposes` is a yes or no: its pooled estimate is in the
agent table, without an interval row. An agent without a value (a mean price without
trades) has no interval row either.
The reference runs are exact, so their rows are as before.

```{code-cell} python
simulated = ExperimentConfig.model_validate(
    config.model_dump(mode="json")
    | {
        "name": "agents-simulated",
        "simulation": {
            "initial_periods": 4000,
            "max_periods": 16000,
            "target": {"metric": "trade_rate", "half_width": 0.02, "relative": True},
        },
    }
)
run_experiment(simulated, Path("experiments"))
noisy = load_results(Path("experiments"), "agents-simulated")
noisy.agent_intervals[noisy.agent_intervals["column"] == "trade_probability"].head()
```

Each run doubles its periods until the trade rate's interval is within 2% of it (the
`target`), as for any simulated run; `batches` counts the batches of all four chains.
Agents who never trade have zero-width intervals at 0.

To check the intervals, run the exact twin of the experiment (the same design and seeds
without `simulation`) and count how often they cover its values, column by column:

```{code-cell} python
from barnet.analysis import agent_coverage

twin = load_results(Path("experiments"), "agents")
report = agent_coverage(noisy, twin, allow_mixed=True)
[(column.metric, column.compared, column.covered, column.flagged) for column in report.metrics]
```

A column is flagged when its coverage is credibly below 95% (its Clopper–Pearson bound
at 99.9% stays under 0.95); four runs are far too few to tell. The non-smooth columns are
listed apart, in `report.without_intervals`.

`agent_summary` on a simulated experiment keeps the pooled slope: the noise is
independent across markets, so it only widens the slope's interval. The correlations
within markets are pulled toward 0 by the noise, so each arm reports its **noise
share**: the agents' mean squared standard error over the outcome's mean variance across
a market's agents. Near 0 the correlations are hardly attenuated; near 1 an outcome's
spread within a market is mostly noise.

```{code-cell} python
arm = agent_summary(noisy, "trade_probability", "degree", allow_mixed=True).arms[0]
arm.noise_share
```

A column estimated with noise cannot be the measure or a control: noise in a regressor
biases the slope toward 0 (errors in variables), and `agent_summary` raises
{class}`~barnet.analysis.AnalysisError`. Relate it as the outcome, or use an exact
column, such as a network measure or a cutoff.

Tutorial {doc}`../tutorials/t11-agents` takes this further, with figures and depths
that depend on an agent's place in the network.

## See also

- {class}`barnet.experiments.AgentTableConfig`, {class}`barnet.AgentOutcome`,
  {func}`barnet.analysis.agent_summary` and {func}`barnet.analysis.agent_coverage`.
- [Statistics](../explanation/statistics.md), for batch means and interval coverage.
- [Add a network measure or an agent outcome](add-a-measure.md).
