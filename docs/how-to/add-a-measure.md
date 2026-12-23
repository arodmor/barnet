---
file_format: mystnb
kernelspec:
  name: python3
---

# Add a network measure or an agent outcome

Network measures and agent outcomes are components, like topologies and metrics (see
[Add a component](add-a-component.md)): subclass the base, give `kind` a literal
default, register the class, and check it against its contract. A project puts them in
its plugin module ([Set up a project](set-up-a-project.md)); this guide defines them in
the notebook.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## A network-level measure

A {class}`barnet.NetworkMeasure` names its columns and returns a value for each, from
the role-free {class}`barnet.Network` (so it serves any market kind). A value that does
not exist for a network is `None`, stored as missing. This one is the share of agents
with a single partner:

```{code-cell} python
from collections.abc import Mapping
from typing import Literal, override

from barnet import Network, NetworkMeasure
from barnet.registries import network_measures


@network_measures.register
class LeafShare(NetworkMeasure):
    """The share of agents with exactly one partner."""

    kind: Literal["leaf_share"] = "leaf_share"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("leaf_share",)

    @override
    def values(self, network: Network) -> Mapping[str, float | int | None]:
        leaves = sum(1 for agent in network.agents if len(network.neighbors(agent)) == 1)
        return {"leaf_share": leaves / network.n}
```

{func}`barnet.testing.check_network_measure` checks the contract on a few networks
(its columns, one finite value or `None` per column, the same value for the same
network) and names the clause that fails:

```{code-cell} python
from barnet.testing import check_network_measure

check_network_measure(LeafShare())
```

Registered, the measure works in the `network` metric (as the column
`network.leaf_share`), in `targeted` and in `covariate_summary`. An agent-level measure
({class}`barnet.AgentMeasure`: one `column()`, and a value per agent) is written the
same way and checked with {func}`barnet.testing.check_agent_measure`.

## An agent outcome

An {class}`barnet.AgentOutcome` gives the agent table its columns: for each column, a
value per agent, from the run as played ({class}`barnet.PlayedRun`: its market, the
agents built and the exact outcome) and its reference run. This one counts each agent's
trading partners:

```{code-cell} python
from barnet import AgentOutcome, PlayedRun
from barnet.registries import agent_outcomes


@agent_outcomes.register
class Partners(AgentOutcome):
    """How many partners an agent trades with."""

    kind: Literal["partners"] = "partners"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("partners",)

    @override
    def values(
        self, run: PlayedRun, reference: PlayedRun
    ) -> Mapping[str, Mapping[str, float | int | bool | None]]:
        partners: dict[str, set[str]] = {agent: set() for agent in run.market.agents}
        for record in run.outcome.trades:
            buyer, seller = run.outcome.pair(record)
            partners[buyer].add(seller)
            partners[seller].add(buyer)
        return {"partners": {agent: len(found) for agent, found in partners.items()}}
```

```{code-cell} python
from barnet.testing import check_agent_outcome

check_agent_outcome(Partners())
```

## Use them

Both now work in a configuration by their `kind`:

```{code-cell} python
from pathlib import Path

from barnet.experiments import ExperimentConfig, run_experiment

config = ExperimentConfig.model_validate({
    "name": "new-measures",
    "seed": 1,
    "base": {
        "market": {
            "topology": {"kind": "random_bipartite", "n_b": 6, "n_s": 6, "link_probability": 0.3},
            "types": {"kind": "uniform"},
            "delta": 0.95,
        },
        "population": {"kind": "fully_rational"},
    },
    "replications": 3,
    "metrics": [{"kind": "rates"}, {"kind": "network", "measures": [{"kind": "leaf_share"}]}],
    "agents": {"measures": [{"kind": "degree"}], "outcomes": [{"kind": "partners"}]},
})
results = run_experiment(config, Path("experiments"))
results.table[["replication", "network.leaf_share", "trade_rate"]].drop_duplicates()
```

```{code-cell} python
results.agents.groupby("degree")["partners"].mean()
```

The `outcomes` list replaces the default outcomes; list the built-ins too
(`cutoffs`, `activity`, `prices`, `surplus`) to keep them.

## See also

- {class}`barnet.NetworkMeasure`, {class}`barnet.AgentMeasure`,
  {class}`barnet.AgentOutcome` and {mod}`barnet.testing`.
- [Networks and their measures](../explanation/networks.md): what the built-in measures
  mean on buyer-seller networks.
