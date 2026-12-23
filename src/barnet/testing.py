"""Contract checks for components: what every topology, agent or metric must satisfy.

A project that adds a component (``barnet.registries``) calls the check for its
extension point in its own tests, so the component behaves like barnet's built-in ones:

>>> from barnet.registries import topologies
>>> from barnet.testing import check_topology
>>> check_topology(topologies.validate({"kind": "cycle", "m": 3}))

Every check verifies the clauses common to all components, then the extension point's
own (``design/05 §3.1``):

- **registered:** the class is registered under its ``kind`` in its registry;
- **round trip:** the component survives JSON and validation by its registry unchanged;
- **immutable:** neither its fields nor the mappings among them can be modified.

A check raises :class:`AssertionError` naming the component, the clause and the input
on which it failed. barnet's own contract tests run these checks on every built-in kind.
"""

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import Any, NoReturn, cast

import numpy as np
from pydantic import ValidationError

from barnet.agent_table import AgentOutcome, PlayedRun, agent_outcomes, play
from barnet.agents import Agent, FullyRational, Population, populations
from barnet.arithmetic import EXACT, FLOAT, Numbers
from barnet.components import Component, Registry
from barnet.examples import talamas_w
from barnet.local_models import (
    BoundaryRule,
    InducedSubgraph,
    LocalModel,
    LocalNetwork,
    boundary_rules,
    local_networks,
)
from barnet.market import BipartiteNetwork, BuyerSellerMarket, Network
from barnet.metric_columns import Metric, metrics
from barnet.metrics import Outcome, Record
from barnet.network_measures import (
    AgentMeasure,
    NetworkMeasure,
    agent_measures,
    network_measures,
)
from barnet.run_config import RunConfig
from barnet.sides import Sides, SidesRule, sides_rules
from barnet.talamas import market_system
from barnet.topologies import Topology, topologies
from barnet.type_assignments import TypeAssignment, type_assignments

__all__ = [
    "check_agent_measure",
    "check_agent_outcome",
    "check_boundary_rule",
    "check_local_network",
    "check_metric",
    "check_network_measure",
    "check_population",
    "check_sides_rule",
    "check_topology",
    "check_type_assignment",
]

#: Seeds on which builds must be reproducible.
SEEDS = (0, 1, 7)
#: Prices at which an agent's answers must be deterministic, as shares of the market's
#: type range.
PRICE_SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)


def _fail(component: Component, clause: str, detail: str) -> NoReturn:
    kind: object = getattr(component, "kind", None)
    raise AssertionError(f"{type(component).__name__} ({kind!r}): {clause}: {detail}")


def _require(condition: bool, component: Component, clause: str, detail: str) -> None:
    if not condition:
        _fail(component, clause, detail)


def _modifiable(component: Component) -> bool:
    """Return whether any field of ``component`` accepts an assignment.

    Each field is assigned its own value, so a component that allows assignment is
    found without being changed.
    """
    for name in type(component).model_fields:
        try:
            setattr(component, name, getattr(component, name))
        except ValidationError:
            continue
        return True
    return False


def _check_component(component: Component, registry: Registry[Any]) -> None:
    kind = getattr(component, "kind", None)
    _require(
        registry.classes().get(str(kind)) is type(component),
        component,
        "registration",
        f"{type(component).__name__} is not registered under {kind!r}",
    )
    data = json.loads(component.model_dump_json())
    _require(
        registry.validate(data) == component,
        component,
        "round trip",
        f"validating its JSON {data} gives a different component",
    )
    _require(not _modifiable(component), component, "immutability", "its fields can be modified")
    for name in type(component).model_fields:
        value: object = getattr(component, name)
        if isinstance(value, Mapping):
            try:
                value["new"] = 0.0  # type: ignore[index]  reason: asserting immutability
            except TypeError:
                continue
            _fail(component, "immutability", f"its mapping {name!r} can be modified")


def check_topology(topology: Topology) -> None:
    """Check that ``topology`` meets the topology contract.

    Besides the common clauses, it builds the same network from the same generator seed,
    every time, and the network is a :class:`~barnet.Network` (a two-sided family's, a
    :class:`~barnet.BipartiteNetwork`, whose links join its buyers to its sellers).

    Parameters
    ----------
    topology
        The topology to check.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause and the seed.
    """
    _check_component(topology, topologies)
    for seed in SEEDS:
        # Typed as object: the check is for implementations that may break their types.
        built = cast("object", topology.build(np.random.default_rng(seed)))
        second = topology.build(np.random.default_rng(seed))
        _require(
            built == second,
            topology,
            "reproducibility",
            f"builds from seed {seed} differ: the build is not reproducible",
        )
        if not isinstance(built, Network):
            _fail(topology, "network", f"seed {seed}: build returned {built!r}, not a network")
        if isinstance(built, BipartiteNetwork):
            buyers, sellers = set(built.buyers), set(built.sellers)
            for b, s in built.links:
                _require(
                    b in buyers and s in sellers,
                    topology,
                    "links",
                    f"seed {seed}: link ({b!r}, {s!r}) does not join a buyer to a seller",
                )


def _default_sides_network() -> Network:
    agents = tuple(f"a{k}" for k in range(6))
    return Network(agents, [*itertools.pairwise(agents), ("a0", "a5")])


def check_sides_rule(rule: SidesRule, network: Network | None = None) -> None:
    """Check that ``rule`` meets the sides-rule contract.

    Besides the common clauses, it gives the same sides from the same generator seed,
    every time, and returns a :class:`~barnet.networks.Sides`: a
    :class:`~barnet.BipartiteNetwork` and a number of dropped links between 0 and the
    network's links.

    Parameters
    ----------
    rule
        The sides rule to check.
    network
        The network to give sides; by default a ring of six agents ``a0``..``a5``, which
        is bipartite.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause and the seed.
    """
    _check_component(rule, sides_rules)
    network = network if network is not None else _default_sides_network()
    for seed in SEEDS:
        sides = cast("object", rule.build(network, np.random.default_rng(seed)))
        second = rule.build(network, np.random.default_rng(seed))
        _require(
            sides == second,
            rule,
            "reproducibility",
            f"sides from seed {seed} differ: the rule is not reproducible",
        )
        if not isinstance(sides, Sides):
            _fail(rule, "sides", f"seed {seed}: build returned {sides!r}, not sides")
        if not isinstance(cast("object", sides.network), BipartiteNetwork):
            _fail(rule, "sides", f"seed {seed}: {sides.network!r} is not a buyer-seller network")
        _require(
            0 <= sides.dropped <= len(network.links),
            rule,
            "dropped",
            f"seed {seed}: {sides.dropped} links dropped of {len(network.links)}",
        )


def _default_network() -> BipartiteNetwork:
    buyers, sellers = ("b0", "b1"), ("s0", "s1")
    return BipartiteNetwork(buyers, sellers, tuple((b, s) for b in buyers for s in sellers))


def check_type_assignment(types: TypeAssignment, network: BipartiteNetwork | None = None) -> None:
    """Check that ``types`` meets the type-assignment contract.

    Besides the common clauses, it assigns the same types from the same generator seed,
    every time, with a finite value for every buyer and a finite cost for every seller.

    Parameters
    ----------
    types
        The type assignment to check.
    network
        The network to assign types to; by default two buyers and two sellers named
        ``b0``, ``b1``, ``s0`` and ``s1``, all linked.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause, the seed and the agent.
    """
    _check_component(types, type_assignments)
    network = _default_network() if network is None else network
    for seed in SEEDS:
        first = types.build(network, np.random.default_rng(seed))
        second = types.build(network, np.random.default_rng(seed))
        _require(
            (dict(first.v), dict(first.c)) == (dict(second.v), dict(second.c)),
            types,
            "reproducibility",
            f"assignments from seed {seed} differ: the build is not reproducible",
        )
        for buyer in network.buyers:
            value = first.v.get(buyer)
            _require(
                value is not None and math.isfinite(value),
                types,
                "coverage",
                f"seed {seed}: buyer {buyer!r} has no finite value",
            )
        for seller in network.sellers:
            cost = first.c.get(seller)
            _require(
                cost is not None and math.isfinite(cost),
                types,
                "coverage",
                f"seed {seed}: seller {seller!r} has no finite cost",
            )


def _default_market() -> BuyerSellerMarket:
    return talamas_w(delta=0.98).build(run_seed=0)


def _answers[N: (float, Fraction)](agent: Agent[N], prices: Sequence[N]) -> tuple[object, ...]:
    receiver = agent.choose_receiver()
    offer = None if receiver is None else agent.offer(receiver)
    return (receiver, offer, *(agent.accepts(p) for p in prices))


def _check_agents[N: (float, Fraction)](
    population: Population,
    market: BuyerSellerMarket,
    numbers: Numbers[N],
    number_type: type,
    mode: str,
) -> None:
    agents = population.build(market, numbers)
    again = population.build(market, numbers)
    _require(
        tuple(agents) == market.agents,
        population,
        "agents",
        f"in {mode} mode it built agents {tuple(agents)}, not the market's {market.agents}",
    )
    types = [market.type_of(i) for i in market.agents]
    low, high = min(types), max(types)
    prices = [numbers.read(low + share * (high - low)) for share in PRICE_SHARES]
    for i, agent in agents.items():
        receiver = agent.choose_receiver()
        _require(
            receiver is None or receiver in market.neighbors(i),
            population,
            "receiver",
            f"agent {i!r} proposes to {receiver!r}, which is not a neighbor",
        )
        if receiver is not None:
            offer = agent.offer(receiver)
            _require(
                isinstance(offer, number_type) and math.isfinite(offer),
                population,
                "arithmetic",
                f"in {mode} mode agent {i!r} offers {offer!r}, not a finite "
                f"{number_type.__name__} (exact mode needs exact numbers)",
            )
        for price in prices:
            answer = cast("object", agent.accepts(price))
            _require(
                isinstance(answer, bool),
                population,
                "answers",
                f"agent {i!r}'s answer to {price!r} is not a bool",
            )
        _require(
            _answers(agent, prices) == _answers(again[i], prices) == _answers(agent, prices),
            population,
            "determinism",
            f"in {mode} mode agent {i!r} answers differently between builds or calls",
        )


def check_population(population: Population, market: BuyerSellerMarket | None = None) -> None:
    """Check that ``population`` meets the population contract.

    Besides the common clauses, in float and in exact arithmetic it builds one agent for
    every agent of the market, in the market's order; each proposes to a neighbor (or
    to no one) a finite price in the run's arithmetic, and answers offers with a bool;
    and its choices and answers are the same between builds and between calls.

    Parameters
    ----------
    population
        The population to check.
    market
        The market to build it on; by default Talamàs's Market W at delta = 0.98.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause, the arithmetic and the agent.
    """
    _check_component(population, populations)
    market = _default_market() if market is None else market
    _check_agents(population, market, FLOAT, float, "float")
    _check_agents(population, market, EXACT, Fraction, "exact")


def _component_of(market: BuyerSellerMarket, agent: str) -> set[str]:
    seen, frontier = {agent}, [agent]
    while frontier:
        for neighbor in market.neighbors(frontier.pop()):
            if neighbor not in seen:
                seen.add(neighbor)
                frontier.append(neighbor)
    return seen


def check_local_network(
    local_network: LocalNetwork, market: BuyerSellerMarket | None = None
) -> None:
    """Check that ``local_network`` meets the local-network contract.

    Besides the common clauses, for every agent: its model's root stands for the agent;
    at unbounded depth the model stands for exactly the agent's component, each agent
    once, with no edge agents, and it is the same model for every agent of the component
    (the same nodes in the same order, links and numbers; only the root differs), so
    one solve serves them all; at depth 1 every node stands for the agent or a
    neighbor; and, given the market's system with a positive approached cost, every
    model at depth 1 and unbounded carries that cost and each node's agent's q and
    delta.

    Parameters
    ----------
    local_network
        The local network to check.
    market
        The market whose agents' models are built; by default Market W at delta = 0.98.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause, the agent and the depth.
    """
    _check_component(local_network, local_networks)
    market = _default_market() if market is None else market
    system = market_system(market)
    for agent in market.agents:
        for depth in (1, None):
            model = local_network.build(system, agent, depth)
            _require(
                model.agent_of.get(model.root) == agent,
                local_network,
                "root",
                f"the depth-{depth} model of {agent!r} has a root standing for "
                f"{model.agent_of.get(model.root)!r}",
            )
            seen = set(model.agent_of.values())
            if depth is None:
                _require(
                    seen == _component_of(market, agent)
                    and len(model.agent_of) == len(seen)
                    and not model.unseen,
                    local_network,
                    "unbounded depth",
                    f"the model of {agent!r} stands for {sorted(seen)}, not its component "
                    f"{sorted(_component_of(market, agent))} once each, or has edge agents",
                )
                first = local_network.build(system, min(seen), None)
                _require(
                    _same_model(model, first),
                    local_network,
                    "unbounded depth",
                    f"the model of {agent!r} differs from the model of {min(seen)!r}, in "
                    "the same component, by more than its root",
                )
            else:
                allowed = {agent, *market.neighbors(agent)}
                _require(
                    seen <= allowed,
                    local_network,
                    "depth",
                    f"the depth-1 model of {agent!r} stands for {sorted(seen - allowed)}, "
                    "beyond its neighbors",
                )
    _check_carry_clause(local_network, market)


def _check_carry_clause(local_network: LocalNetwork, market: BuyerSellerMarket) -> None:
    system = market_system(market, "exact")
    if system.approached_cost == 0:
        system = replace(system, approached_cost=Fraction(1, 100))
    for agent in market.agents:
        for depth in (1, None):
            try:
                model = local_network.build(system, agent, depth)
            except ValueError as error:
                _fail(local_network, "carry", f"the depth-{depth} model of {agent!r}: {error}")
            local = model.system
            wrong = [
                node
                for node, i in model.agent_of.items()
                if (local.q.get(node), local.delta.get(node)) != (system.q[i], system.delta[i])
            ]
            _require(
                local.approached_cost == system.approached_cost and not wrong,
                local_network,
                "carry",
                f"the depth-{depth} model of {agent!r} does not carry the approached cost "
                f"{system.approached_cost} (it has {local.approached_cost}), or the market's "
                f"q and delta at nodes {wrong}",
            )


def _same_model[N: (float, Fraction)](a: LocalModel[N], b: LocalModel[N]) -> bool:
    """Whether two local models are the same but for their roots, in the same order."""
    x, y = a.system, b.system
    return (
        list(x.sides.items()) == list(y.sides.items())
        and list(x.types.items()) == list(y.types.items())
        and x.links == y.links
        and list(x.chi.items()) == list(y.chi.items())
        and list(x.omega.items()) == list(y.omega.items())
        and list(x.pinned.items()) == list(y.pinned.items())
        and x.approached_cost == y.approached_cost
        and list(x.q.items()) == list(y.q.items())
        and list(x.delta.items()) == list(y.delta.items())
        and dict(a.agent_of) == dict(b.agent_of)
        and a.stand_ins == b.stand_ins
    )


def _check_rule_on[N: (float, Fraction)](
    rule: BoundaryRule, model: LocalModel[N], label: str
) -> None:
    applied = rule.apply(model)
    before, after = model.system, applied.system
    edge = set(model.unseen)
    _require(applied.root == model.root, rule, "root", f"{label}: the root changed")
    for node in before.sides:
        _require(
            node in after.sides and applied.agent_of.get(node) == model.agent_of.get(node),
            rule,
            "nodes",
            f"{label}: node {node!r} was removed or stands for another agent",
        )
        if node in edge:
            continue
        unchanged = (
            after.sides[node] == before.sides[node]
            and after.types[node] == before.types[node]
            and after.chi[node] == before.chi[node]
            and after.omega[node] == before.omega[node]
            and after.pinned.get(node) == before.pinned.get(node)
        )
        _require(
            unchanged,
            rule,
            "edge agents only",
            f"{label}: node {node!r} is not an edge agent, but the rule changed it",
        )
    _require(
        set(before.links) <= set(after.links),
        rule,
        "links",
        f"{label}: the rule removed links",
    )
    added = set(after.sides) - set(before.sides)
    _require(
        added <= set(applied.stand_ins),
        rule,
        "stand-ins",
        f"{label}: new nodes {sorted(added - set(applied.stand_ins))} are not stand-ins",
    )
    new_links = set(after.links) - set(before.links)
    for b, s in new_links:
        _require(
            (b in added and s in edge) or (s in added and b in edge),
            rule,
            "stand-ins",
            f"{label}: new link ({b!r}, {s!r}) does not join a stand-in to an edge agent",
        )
    for node in added:
        _require(
            any(node in link for link in new_links),
            rule,
            "stand-ins",
            f"{label}: stand-in {node!r} is not linked to an edge agent",
        )


def check_boundary_rule(rule: BoundaryRule, market: BuyerSellerMarket | None = None) -> None:
    """Check that ``rule`` meets the boundary-rule contract.

    Besides the common clauses, applied to every agent's induced model at depths 1 and
    unbounded: the root and every node remain, standing for the same agents; only edge
    agents change (nodes that are not edge agents keep their side, type, chi, omega and
    pin); no link is removed; and new nodes are stand-ins, each linked to edge agents
    and only to them.
    At unbounded depth there are no edge agents, so nothing changes.

    Parameters
    ----------
    rule
        The boundary rule to check.
    market
        The market whose models it is applied to; by default Market W at delta = 0.98.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause, the agent and the depth.
    """
    _check_component(rule, boundary_rules)
    market = _default_market() if market is None else market
    system = market_system(market)
    for agent in market.agents:
        for depth in (1, None):
            model = InducedSubgraph().build(system, agent, depth)
            _check_rule_on(rule, model, f"the depth-{depth} model of {agent!r}")


def _idle_outcome(market: BuyerSellerMarket) -> Outcome:
    weight = 1 / len(market.agents)
    return Outcome(market, tuple(Record(i, None, None, False, weight) for i in market.agents))


def check_metric(metric: Metric, run: RunConfig | None = None) -> None:
    """Check that ``metric`` meets the metric contract.

    Besides the common clauses: its columns are distinct and its smooth columns are
    among them; on the run's outcome against its reference, and on an outcome without
    trades, its values cover exactly its columns, each a finite number (a bool counts,
    as an int) or ``None``, and
    are the same when computed again.

    Parameters
    ----------
    metric
        The metric to check.
    run
        The run whose outcome it is computed on, against fully rational agents on the
        same market; by default depth-1 agents in Market W at delta = 0.98.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause, the outcome and the column.
    """
    _check_component(metric, metrics)
    if run is None:
        run = RunConfig.model_validate(
            {
                "market": talamas_w(delta=0.98).model_dump(mode="json"),
                "population": {"kind": "local_talamas", "depth": 1},
            }
        )
    columns = metric.columns()
    _require(len(set(columns)) == len(columns), metric, "columns", f"repeated in {columns}")
    smooth = metric.smooth_columns()
    _require(
        set(smooth) <= set(columns),
        metric,
        "columns",
        f"smooth columns {sorted(set(smooth) - set(columns))} are not among its columns",
    )
    outcome = Outcome.of_run(run, run_seed=0)
    reference = Outcome.of_run(run.model_copy(update={"population": FullyRational()}), run_seed=0)
    for label, current in (
        ("the run", outcome),
        ("an outcome without trades", _idle_outcome(outcome.market)),
    ):
        values = metric.values(current, reference)
        _require(
            set(values) == set(columns),
            metric,
            "columns",
            f"on {label} its values cover {sorted(values)}, not its columns {sorted(columns)}",
        )
        for column, raw in values.items():
            value = cast("object", raw)
            number = value is None or (isinstance(value, (int, float)) and math.isfinite(value))
            _require(
                number,
                metric,
                "values",
                f"on {label} column {column!r} is {value!r}, not a finite number or None",
            )
        _require(
            dict(metric.values(current, reference)) == dict(values),
            metric,
            "determinism",
            f"on {label} its values differ when computed again",
        )


def _default_run() -> RunConfig:
    return RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.98).model_dump(mode="json"),
            "population": {"kind": "local_talamas", "depth": 1},
        }
    )


def check_agent_outcome(outcome: AgentOutcome, run: RunConfig | None = None) -> None:
    """Check that ``outcome`` meets the agent-outcome contract.

    Besides the common clauses: its columns are distinct; on the played run against a
    fully rational reference, against itself as reference (a reference that is not
    fully rational), and on an outcome without trades, its values cover exactly its
    columns, each column gives every agent of the market and no one else a finite
    number, a bool or ``None``, and the values are the same when computed again.

    Parameters
    ----------
    outcome
        The agent outcome to check.
    run
        The run it is computed on; by default depth-1 agents in Market W at
        delta = 0.98.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause, the case, the column and the
        agent.
    """
    _check_component(outcome, agent_outcomes)
    run = run if run is not None else _default_run()
    columns = outcome.columns()
    _require(len(set(columns)) == len(columns), outcome, "columns", f"repeated in {columns}")
    played = play(run, 0)
    reference = play(run.model_copy(update={"population": FullyRational()}), 0)
    idle = PlayedRun(played.market, played.population, played.agents, _idle_outcome(played.market))
    agents = set(played.market.agents)
    for label, current, benchmark in (
        ("the run", played, reference),
        ("the run as its own reference", played, played),
        ("an outcome without trades", idle, reference),
    ):
        values = outcome.values(current, benchmark)
        _require(
            set(values) == set(columns),
            outcome,
            "columns",
            f"on {label} its values cover {sorted(values)}, not its columns {sorted(columns)}",
        )
        for column, by_agent in values.items():
            _require(
                set(by_agent) == agents,
                outcome,
                "agents",
                f"on {label} column {column!r} covers {sorted(by_agent)}, not the market's "
                f"agents {sorted(agents)}",
            )
            for agent, raw in by_agent.items():
                value = cast("object", raw)
                _require(
                    _measure_value(value),
                    outcome,
                    "values",
                    f"on {label} column {column!r} gives {agent!r} {value!r}, not a finite "
                    "number, a bool or None",
                )
        again = outcome.values(current, benchmark)
        _require(
            {c: dict(v) for c, v in again.items()} == {c: dict(v) for c, v in values.items()},
            outcome,
            "determinism",
            f"on {label} its values differ when computed again",
        )


def _default_measured_network() -> Network:
    """Return a triangle with a tail plus an isolated agent: cycles, two components."""
    agents = ("a0", "a1", "a2", "a3", "a4")
    return Network(agents, (("a0", "a1"), ("a1", "a2"), ("a0", "a2"), ("a2", "a3")))


def _measure_value(value: object) -> bool:
    return value is None or (
        isinstance(value, int | float) and (isinstance(value, int) or math.isfinite(value))
    )


def check_network_measure(measure: NetworkMeasure, network: Network | None = None) -> None:
    """Check that ``measure`` meets the network-measure contract.

    Besides the common clauses, it gives a value for exactly its columns, each a finite
    number or ``None``, and the same values every time.

    Parameters
    ----------
    measure
        The network-level measure to check.
    network
        The network to measure; by default a triangle with a tail plus an isolated agent
        (``a0``..``a4``), so that measures meet cycles and a disconnected network.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause.
    """
    _check_component(measure, network_measures)
    network = network if network is not None else _default_measured_network()
    values = cast("Mapping[str, object]", measure.values(network))
    _require(
        tuple(values) == measure.columns(),
        measure,
        "columns",
        f"values for {tuple(values)}, columns {measure.columns()}",
    )
    for column, value in values.items():
        _require(
            _measure_value(value),
            measure,
            "values",
            f"column {column!r} is {value!r}, not a finite number or None",
        )
    _require(
        dict(measure.values(network)) == dict(values),
        measure,
        "reproducibility",
        "two measurements of the same network differ",
    )


def check_agent_measure(measure: AgentMeasure, network: Network | None = None) -> None:
    """Check that ``measure`` meets the agent-measure contract.

    Besides the common clauses, it gives every agent of the network, and no one else, a
    value that is a finite number or ``None``, and the same values every time.

    Parameters
    ----------
    measure
        The agent-level measure to check.
    network
        The network to measure; by default as for :func:`check_network_measure`.

    Raises
    ------
    AssertionError
        If a clause fails; the message names the clause.
    """
    _check_component(measure, agent_measures)
    network = network if network is not None else _default_measured_network()
    values = cast("Mapping[str, object]", measure.values(network))
    _require(
        set(values) == set(network.agents),
        measure,
        "agents",
        f"values for {sorted(values)}, agents {sorted(network.agents)}",
    )
    for agent, value in values.items():
        _require(
            _measure_value(value),
            measure,
            "values",
            f"agent {agent!r} has {value!r}, not a finite number or None",
        )
    _require(
        dict(measure.values(network)) == dict(values),
        measure,
        "reproducibility",
        "two measurements of the same network differ",
    )
