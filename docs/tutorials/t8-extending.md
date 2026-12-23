---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# T8. Extending barnet

**You will learn** to add a topology and a metric of your own, in your project's code,
register them so configurations can name them, check them against barnet's contracts,
and use them in an experiment. **You need** {doc}`t5-experiments`.

{download}`Download this tutorial as a notebook <notebooks/t8-extending.ipynb>`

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
Path("configs/depth-sweep.json").write_text(json.dumps({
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
}, indent=2))
```

## Components and registries

Topologies, type assignments, populations, local networks, boundary rules and metrics
are **components**: small pydantic models with a `kind`. Each kind of component has a
**registry** (`barnet.registries`); a configuration names a component by its `kind`,
and the registry finds its class. A project adds its own by subclassing the right base
class and registering the subclass, in a module its `[tool.barnet]` table names as a
plugin, so every `barnet` command imports it first. The project of T5 gains a second
plugin, `toy_components`:

```{code-cell} python
%%writefile pyproject.toml
[project]
name = "toy-project"
version = "0.1.0"
requires-python = ">=3.12"

[tool.barnet]
plugins = ["toy_studies", "toy_components"]
configs = "configs"
```

## A topology

Two groups of buyers and sellers, each group complete, joined by a single link: a
bridge between two otherwise separate markets. `build` receives a random generator;
this topology needs none, so the same configuration always gives the same network.

```{code-cell} python
%%writefile toy_components.py
"""The toy project's components, registered when barnet imports this plugin."""

from collections.abc import Mapping
from typing import Literal

import numpy as np
from pydantic import Field

from barnet import BipartiteNetwork, Metric, Topology
from barnet.metrics import Outcome
from barnet.registries import metrics, topologies


@topologies.register
class TwoGroups(Topology):
    """Two complete groups of buyers and sellers, joined by one link.

    Buyers ``b0``..., sellers ``s0``...; the first ``size`` of each side form the first
    group, the rest the second. The bridge links the first group's first buyer to the
    second group's last seller.

    Parameters
    ----------
    kind
        The component's registered name, ``"two_groups"``.
    size
        Buyers, and sellers, in each group; at least 1.
    """

    kind: Literal["two_groups"] = "two_groups"
    size: int = Field(ge=1)

    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        n = 2 * self.size
        buyers = tuple(f"b{i}" for i in range(n))
        sellers = tuple(f"s{i}" for i in range(n))
        groups = (range(self.size), range(self.size, n))
        links = [(f"b{i}", f"s{j}") for group in groups for i in group for j in group]
        links.append(("b0", f"s{n - 1}"))
        return BipartiteNetwork(buyers, sellers, tuple(links))


@metrics.register
class PriceRange(Metric):
    """The spread between the highest and the lowest transaction price.

    Parameters
    ----------
    kind
        The component's registered name, ``"price_range"``.
    """

    kind: Literal["price_range"] = "price_range"

    def columns(self) -> tuple[str, ...]:
        return ("price_range",)

    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, float | None]:
        prices = [r.price for r in outcome.records if r.accepted and r.price is not None]
        return {"price_range": max(prices) - min(prices) if prices else None}
```

The metric below it is the second component: a metric names its columns and computes
them from a run's outcome and its reference run's outcome, `None` where undefined
(here, without trades).

## Check them

`barnet.testing` has one contract check per kind of component: the clauses every
built-in component passes. Loading the project's plugins registers the two classes:

```{code-cell} python
from pathlib import Path

from barnet.experiments import load_plugins
from barnet.registries import metrics, topologies
from barnet.testing import check_metric, check_topology

load_plugins(Path("."))
two_groups = topologies.validate({"kind": "two_groups", "size": 3})
check_topology(two_groups)
check_metric(metrics.validate({"kind": "price_range"}))
print("both meet their contracts")
```

A check that fails raises an `AssertionError` naming the broken clause, for example:

```{code-cell} python
import itertools
from typing import Literal

import numpy as np

from barnet import BipartiteNetwork, Topology

builds = itertools.count(1)


@topologies.register
class Growing(Topology):
    """Keeps state of its own: every build adds a seller, whatever the generator."""

    kind: Literal["growing"] = "growing"

    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        sellers = tuple(f"s{i}" for i in range(next(builds)))
        return BipartiteNetwork(("b0",), sellers, tuple(("b0", s) for s in sellers))


try:
    check_topology(Growing())
except AssertionError as error:
    print(error)
```

A topology must build the same network from the same seed, so that a run can be
repeated; this one does not.

In a project, call the checks in its tests, for example in `tests/test_components.py`:

```python
from barnet.registries import metrics, topologies
from barnet.testing import check_metric, check_topology

import toy_components  # noqa: F401  (registers the components)


def test_two_groups_meets_the_topology_contract():
    check_topology(topologies.validate({"kind": "two_groups", "size": 3}))


def test_price_range_meets_the_metric_contract():
    check_metric(metrics.validate({"kind": "price_range"}))
```

## Use them

Configurations now name them like any built-in component, and the generated
configuration reference would list them:

```{code-cell} python
from barnet import MarketConfig
from barnet.analysis import network_figure

market = MarketConfig.model_validate({
    "topology": {"kind": "two_groups", "size": 3},
    "types": {"kind": "uniform"},
    "delta": 0.9,
}).build(run_seed=1)
network_figure(market)
```

```{code-cell} python
%%writefile configs/two-groups.json
{
  "name": "two-groups",
  "base": {
    "market": {
      "topology": {"kind": "two_groups", "size": 3},
      "types": {"kind": "uniform"},
      "delta": 0.9
    },
    "population": {"kind": "local_talamas", "depth": 1}
  },
  "axes": [{"path": "population.depth", "values": [1, 2, 3, null]}],
  "replications": 20,
  "seed": 8,
  "metrics": [{"kind": "rates"}, {"kind": "price_range"}]
}
```

```{code-cell} python
!barnet run configs/two-groups.json
```

```{code-cell} python
!barnet query "select \"population.depth\" as depth, round(avg(trade_rate), 3) as trade_rate, round(avg(price_range), 3) as price_range from runs group by all order by all"
```

`barnet run` imported `toy_components` itself, from the project's settings, so the
configuration file is all it needed. In these twenty markets the trade rate moves with
the depth and the price range does not: a new metric is cheap to add, and it shows
quickly whether it measures something the question needs.

## What you have seen

- Components and their registries; a plugin module that registers a topology and a
  metric.
- `barnet.testing`'s contract checks, passing and failing.
- An experiment that uses the new components.

**Next:** {doc}`t9-paper-figure`, from stored results to a figure in a paper.

**Go further:** {doc}`../how-to/add-a-component` (which also adds a population of agents) and {doc}`../how-to/set-up-a-project`; {doc}`../explanation/architecture`; {mod}`barnet.testing` and {mod}`barnet.registries` in the reference.
