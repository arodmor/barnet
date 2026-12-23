# Architecture and extension points

barnet is a small core with fixed extension points. A research project adds its own
topologies, agents, metrics and studies without changing barnet, and every run is
described completely by a configuration.

## The layers

| Layer | What it does | Public namespace |
|---|---|---|
| Markets | networks, types and $\delta$ from validated configurations | `barnet` |
| Networks | networks as objects of study: sides rules and network tools | `barnet.networks` |
| The benchmark | Talamàs's cutoff system, equilibrium and limit decomposition | `barnet.talamas` |
| Agents | populations of agents; depth-$k$ local models and boundary rules | `barnet` |
| Evaluation | the exact evaluator, the simulator, symbolic mode | `barnet`, `barnet.symbolic` |
| Metrics | outcomes and the measures computed from them | `barnet.metrics` |
| Experiments | configurations, run ids, the run cache, the store, the store's index | `barnet.experiments` |
| Analysis | claims, summaries, studies, sensitivity, figures | `barnet.analysis` |
| Checks | numerical checks of claims over seeded samples | `barnet.conjectures` |

The core layers (markets to metrics) do not depend on experiments or analysis. The
analysis layer works from the experiments' stored results; to draw a market's network
it rebuilds the market from the stored configuration and seed. The `barnet` command,
in `barnet.experiments`, runs both. The public API is the `__all__` of these namespaces and
of `barnet.registries` and `barnet.testing`; every other module is internal.

## Configurations are trees of components

A run configuration ({class}`~barnet.RunConfig`) is a market configuration plus a
population; a market configuration is a topology, a type assignment and $\delta$; an
experiment configuration ({class}`~barnet.experiments.ExperimentConfig`) is a base run
plus axes, a sample, replications, a seed and metrics. The leaves are **components**:
pydantic models with a `kind`. A configuration is JSON, validated before anything runs,
stored with every result, and describes its run completely: the same configuration and
seed give the same numbers.

## Extension points

Each extension point is an abstract base class with a registry. A subclass with a
literal `kind` registered there can be named in any configuration:

| Extension point | Base class | Registry | Built in |
|---|---|---|---|
| Topology | {class}`~barnet.Topology` | `topologies` | complete bipartite, random bipartite, scale-free, cycle, random regular, star, path, explicit |
| Type assignment | {class}`~barnet.TypeAssignment` | `type_assignments` | uniform, explicit |
| Population | {class}`~barnet.Population` | `populations` | fully rational, depth-$k$ (local Talamàs), explicit strategies |
| Local network | {class}`~barnet.LocalNetwork` | `local_networks` | induced subgraph, tree unravelling |
| Boundary rule | {class}`~barnet.BoundaryRule` | `boundary_rules` | truncation, pessimistic, prior |
| Metric | {class}`~barnet.Metric` | `metrics` | rates, price moments, welfare, breakdown cost, dispersion gap, distance, decomposition, recovery, market descriptors |

The registries are in `barnet.registries`, and `barnet.testing` has a contract check for each extension point, which barnet's own components pass and a project runs on its own. Two more extension points are named
functions rather than components: **studies** ({func}`barnet.analysis.register_study`)
and **submarket partitions** for the decomposition metric
({func}`barnet.metrics.register_partition`).

An agent is anything with the three methods of {class}`~barnet.Agent`: whom to
propose to, what to offer, and whether to accept. Populations build them.

## Projects and plugins

A research project depends on barnet and keeps its components and studies in its own
repository. Its `pyproject.toml` names plugin modules under `[tool.barnet]`; every
`barnet` command imports them first, so their registrations are in place before any
configuration is read. The same table says where the project's committed
configurations and evidence files are.

## Shared by evaluator and simulator

The evaluator and the simulator take the same market and the same agents. The
evaluator sums over proposers; the simulator draws them. barnet's tests check that the
simulator converges to the evaluator, and that fully rational agents reproduce the
solver, so a new population is checked by the same machinery.

## Not yet extension points

The market protocol (who meets whom) and the bilateral protocol (what happens in an
encounter) are fixed: Talamàs's random proposer and one take-it-or-leave-it offer. The
design record plans them as extension points, along with information regimes, beliefs
and market dynamics.

## In the design record

- [The simulation engine](https://github.com/arodmor/barnet/blob/main/design/05_simulation_engine.md),
  §3: the architecture, the extensibility contract and the planned extension points.
- [Engineering practice](https://github.com/arodmor/barnet/blob/main/design/06_engineering_practice.md).
