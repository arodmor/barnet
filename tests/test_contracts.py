"""Contracts every registered component must satisfy (design/05 §3.1).

Explicit assertions on topologies, type assignments and populations, and the shipped
checks (``barnet.testing``) on every extension point's built-in kinds.

Each registered kind needs an example configuration below; a kind without one fails
``test_every_registered_kind_has_an_example``, so no implementation skips the contract.
"""

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from barnet.agent_table import agent_outcomes
from barnet.agents import Agent, populations
from barnet.arithmetic import EXACT, FLOAT, Numbers
from barnet.components import Component
from barnet.examples import talamas_w
from barnet.local_models import boundary_rules, local_networks
from barnet.market_config import MarketConfig
from barnet.metric_columns import metrics
from barnet.network_measures import agent_measures, network_measures
from barnet.run_config import RunConfig
from barnet.sides import sides_rules
from barnet.testing import (
    check_agent_measure,
    check_agent_outcome,
    check_boundary_rule,
    check_local_network,
    check_metric,
    check_network_measure,
    check_population,
    check_sides_rule,
    check_topology,
    check_type_assignment,
)
from barnet.topologies import topologies
from barnet.type_assignments import type_assignments
from tests.registry_support import built_in_kinds

TOPOLOGY_EXAMPLES: dict[str, dict[str, Any]] = {
    "explicit": {"kind": "explicit", "buyers": ["b0"], "sellers": ["s0"], "links": [["b0", "s0"]]},
    "path": {"kind": "path", "n": 5},
    "star": {"kind": "star", "center": "seller", "leaves": 3},
    "complete_bipartite": {"kind": "complete_bipartite", "n_b": 3, "n_s": 2},
    "random_bipartite": {"kind": "random_bipartite", "n_b": 6, "n_s": 5, "link_probability": 0.5},
    "scale_free": {"kind": "scale_free", "n_b": 8, "n_s": 6, "gamma": 2.5, "min_degree": 1},
    "cycle": {"kind": "cycle", "m": 4},
    "random_regular": {"kind": "random_regular", "m": 6, "d": 3},
    "lattice": {"kind": "lattice", "dimensions": [3, 4]},
    "hypercube": {"kind": "hypercube", "d": 3},
    "complete": {"kind": "complete", "n": 5},
    "erdos_renyi": {"kind": "erdos_renyi", "n": 10, "link_probability": 0.3},
    "watts_strogatz": {"kind": "watts_strogatz", "n": 10, "d": 4, "rewiring_probability": 0.2},
    "barabasi_albert": {"kind": "barabasi_albert", "n": 10, "attachments": 2},
    "configuration": {"kind": "configuration", "degrees": {"law": "poisson", "n": 10, "mean": 2}},
    "stochastic_block": {
        "kind": "stochastic_block",
        "sizes": [3, 4],
        "link_probabilities": [[0.9, 0.2], [0.2, 0.7]],
    },
    "random_geometric": {"kind": "random_geometric", "n": 10, "connection_radius": 0.4},
    "tree": {"kind": "tree", "branching": 2, "height": 2},
    "bipartite_small_world": {
        "kind": "bipartite_small_world",
        "m": 6,
        "d": 2,
        "rewiring_probability": 0.3,
    },
    "bipartite_configuration": {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "poisson", "n": 6, "mean": 2},
        "seller_degrees": {"law": "sequence", "values": [3, 3, 2, 2]},
    },
    "bipartite_block": {
        "kind": "bipartite_block",
        "buyer_sizes": [2, 3],
        "seller_sizes": [3],
        "link_probabilities": [[0.8], [0.3]],
    },
    "bipartite_geometric": {
        "kind": "bipartite_geometric",
        "n_b": 5,
        "n_s": 4,
        "connection_radius": 0.5,
    },
    "connected": {
        "kind": "connected",
        "mode": "largest_component",
        "base": {"kind": "erdos_renyi", "n": 12, "link_probability": 0.15},
    },
    "rewired": {"kind": "rewired", "base": {"kind": "cycle", "m": 5}, "swaps": 10},
    "targeted": {
        "kind": "targeted",
        "base": {"kind": "watts_strogatz", "n": 12, "d": 4, "rewiring_probability": 0.0},
        "measure": {"kind": "clustering"},
        "column": "triangle_clustering",
        "target": 0.3,
        "tolerance": 0.1,
    },
    "networkx": {
        "kind": "networkx",
        "generator": "gnp_random_graph",
        "parameters": {"n": 8, "p": 0.4},
    },
    "file": {
        "kind": "file",
        "path": "tests/data/path5.graphml",
        "format": "graphml",
        "sha256": "29fe0492f066ef79cea9a2bad940563fcc4bc2ee482d63bc27a0a88bf3e5d436",
        "groups": "side",
    },
}
SIDES_RULE_EXAMPLES: dict[str, dict[str, Any]] = {
    "as_built": {"kind": "as_built"},
    "random": {"kind": "random", "buyer_share": 0.4},
    "max_cut": {"kind": "max_cut"},
    "by_measure": {"kind": "by_measure", "measure": {"kind": "betweenness"}, "high": "buyer"},
    "double_cover": {"kind": "double_cover"},
}
TYPE_EXAMPLES: dict[str, dict[str, Any]] = {
    "explicit": {"kind": "explicit", "v": {"b0": 1.0}, "c": {"s0": 0.0}},
    "uniform": {"kind": "uniform"},
    "by_measure": {
        "kind": "by_measure",
        "measure": {"kind": "degree"},
        "buyer_r": 0.5,
        "seller_r": -0.5,
    },
}
# Population examples are for Market W (b1, b2, b3; s1, s2).
POPULATION_EXAMPLES: dict[str, dict[str, Any]] = {
    "fully_rational": {"kind": "fully_rational"},
    "local_talamas": {"kind": "local_talamas", "depth": 1},
    "explicit_strategy": {
        "kind": "explicit_strategy",
        "strategies": {
            "b1": {"receiver": "s1", "offer": 50.0, "cutoff": 60.0},
            "b2": {"receiver": "s2", "offer": 30.0, "cutoff": 40.0},
            "b3": {"cutoff": 30.0},
            "s1": {"receiver": "b3", "offer": 45.0, "cutoff": 40.0},
            "s2": {"cutoff": 35.0},
        },
    },
}
# Every registered kind has an example above; these variants also run the population
# contract, for components a population carries (boundary rules).
POPULATION_VARIANTS: dict[str, dict[str, Any]] = {
    **POPULATION_EXAMPLES,
    "local_talamas, prior": {
        "kind": "local_talamas",
        "depth": 1,
        "boundary": {"kind": "prior", "value_range": [40.0, 100.0]},
    },
}
LOCAL_NETWORK_EXAMPLES: dict[str, dict[str, Any]] = {
    "induced": {"kind": "induced"},
    "tree": {"kind": "tree"},
}
BOUNDARY_RULE_EXAMPLES: dict[str, dict[str, Any]] = {
    "truncation": {"kind": "truncation"},
    "pessimistic": {"kind": "pessimistic"},
    "prior": {"kind": "prior", "value_range": [40, 100], "cost_range": [0, 40]},
}
METRIC_EXAMPLES: dict[str, dict[str, Any]] = {
    "rates": {"kind": "rates"},
    "price_moments": {"kind": "price_moments"},
    "welfare": {"kind": "welfare"},
    "breakdown_cost": {"kind": "breakdown_cost"},
    "dispersion_gap": {"kind": "dispersion_gap"},
    "distance": {"kind": "distance"},
    "decomposition": {"kind": "decomposition", "partition": "limit_submarkets"},
    "recovery": {"kind": "recovery"},
    "market": {"kind": "market"},
    "network": {"kind": "network"},
}
NETWORK_MEASURE_EXAMPLES: dict[str, dict[str, Any]] = {
    kind: {"kind": kind}
    for kind in (
        "size",
        "components",
        "distances",
        "spectral_radius",
        "spectral_gap",
        "algebraic_connectivity",
        "degrees",
        "assortativity",
        "clustering",
        "girth",
        "degeneracy",
        "matching",
    )
} | {"coverage": {"kind": "coverage", "depth": 2}}
AGENT_OUTCOME_EXAMPLES: dict[str, dict[str, Any]] = {
    "cutoffs": {"kind": "cutoffs"},
    "activity": {"kind": "activity"},
    "prices": {"kind": "prices"},
    "surplus": {"kind": "surplus"},
}

AGENT_MEASURE_EXAMPLES: dict[str, dict[str, Any]] = {
    kind: {"kind": kind}
    for kind in (
        "degree",
        "eccentricity",
        "closeness",
        "harmonic",
        "betweenness",
        "eigenvector",
        "pagerank",
        "core_number",
        "square_clustering",
    )
} | {"katz": {"kind": "katz", "alpha": 0.1}, "coverage": {"kind": "coverage", "depth": 2}}
UNIFORM_TYPES: dict[str, Any] = {"kind": "uniform"}
SINGLE_PAIR: dict[str, Any] = TOPOLOGY_EXAMPLES["explicit"]


def _config(
    topology: dict[str, Any], types: dict[str, Any], sides: str = "as_built"
) -> MarketConfig:
    return MarketConfig.model_validate(
        {"topology": topology, "sides": {"kind": sides}, "types": types, "delta": 0.9}
    )


def test_every_registered_kind_has_an_example():
    assert built_in_kinds(topologies) == set(TOPOLOGY_EXAMPLES)
    assert built_in_kinds(type_assignments) == set(TYPE_EXAMPLES)
    assert built_in_kinds(populations) == set(POPULATION_EXAMPLES)
    assert built_in_kinds(local_networks) == set(LOCAL_NETWORK_EXAMPLES)
    assert built_in_kinds(boundary_rules) == set(BOUNDARY_RULE_EXAMPLES)
    assert built_in_kinds(metrics) == set(METRIC_EXAMPLES)
    assert built_in_kinds(sides_rules) == set(SIDES_RULE_EXAMPLES)
    assert built_in_kinds(network_measures) == set(NETWORK_MEASURE_EXAMPLES)
    assert built_in_kinds(agent_measures) == set(AGENT_MEASURE_EXAMPLES)
    assert built_in_kinds(agent_outcomes) == set(AGENT_OUTCOME_EXAMPLES)


@pytest.mark.parametrize("kind", sorted(TOPOLOGY_EXAMPLES))
def test_topology_builds_reproducibly_and_round_trips(kind: str):
    # max_cut keeps a bipartite network's 2-coloring and converts the other families.
    config = _config(TOPOLOGY_EXAMPLES[kind], UNIFORM_TYPES, sides="max_cut")
    assert config.build(run_seed=3) == config.build(run_seed=3)
    assert MarketConfig.model_validate_json(config.model_dump_json()) == config
    assert MarketConfig.model_validate(config.model_dump()) == config


@pytest.mark.parametrize("kind", sorted(TYPE_EXAMPLES))
def test_type_assignment_builds_reproducibly_and_round_trips(kind: str):
    config = _config(SINGLE_PAIR, TYPE_EXAMPLES[kind])
    assert config.build(run_seed=3) == config.build(run_seed=3)
    assert MarketConfig.model_validate_json(config.model_dump_json()) == config


def _assert_deeply_immutable(component: Component) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        component.kind = "changed"  # type: ignore[attr-defined]  reason: asserting immutability
    for name in type(component).model_fields:
        value: object = getattr(component, name)
        if isinstance(value, Mapping):
            with pytest.raises(TypeError):
                value["new"] = 0.0  # type: ignore[index]  reason: asserting immutability


@pytest.mark.parametrize("kind", sorted(TOPOLOGY_EXAMPLES))
def test_topology_config_cannot_be_modified(kind: str):
    _assert_deeply_immutable(_config(TOPOLOGY_EXAMPLES[kind], UNIFORM_TYPES).topology)


@pytest.mark.parametrize("kind", sorted(TYPE_EXAMPLES))
def test_type_assignment_config_cannot_be_modified(kind: str):
    _assert_deeply_immutable(_config(SINGLE_PAIR, TYPE_EXAMPLES[kind]).types)


def _run(kind: str) -> RunConfig:
    return RunConfig.model_validate(
        {"market": talamas_w(delta=0.98).model_dump(), "population": POPULATION_VARIANTS[kind]}
    )


def _answers[N: (float, Fraction)](agent: Agent[N], prices: list[N]) -> tuple[object, ...]:
    receiver = agent.choose_receiver()
    offer = None if receiver is None else agent.offer(receiver)
    return (receiver, offer, *(agent.accepts(p) for p in prices))


def _check_population[N: (float, Fraction)](
    kind: str, numbers: Numbers[N], number_type: type[N]
) -> None:
    run = _run(kind)
    market = run.market.build(run_seed=0)
    agents, again = run.population.build(market, numbers), run.population.build(market, numbers)
    assert tuple(agents) == market.agents
    prices = [numbers.read(p) for p in (0.0, 25.0, 50.0, 75.0, 100.0)]
    for i, agent in agents.items():
        receiver = agent.choose_receiver()
        assert receiver is None or receiver in market.neighbors(i)
        if receiver is not None:
            offer = agent.offer(receiver)
            assert isinstance(offer, number_type)
            assert math.isfinite(offer)
            assert isinstance(agent.accepts(offer), bool)
        assert _answers(agent, prices) == _answers(agent, prices) == _answers(again[i], prices)


@pytest.mark.parametrize("kind", sorted(POPULATION_VARIANTS))
def test_population_builds_deterministic_agents_for_every_market_agent(kind: str):
    _check_population(kind, FLOAT, float)


@pytest.mark.parametrize("kind", sorted(POPULATION_VARIANTS))
def test_population_builds_exact_agents_in_exact_mode(kind: str):
    _check_population(kind, EXACT, Fraction)


@pytest.mark.parametrize("kind", sorted(POPULATION_VARIANTS))
def test_population_config_round_trips_and_cannot_be_modified(kind: str):
    run = _run(kind)
    assert RunConfig.model_validate_json(run.model_dump_json()) == run
    _assert_deeply_immutable(run.population)


# The shipped checks (``barnet.testing``) on every built-in kind: the contract a project's
# components are held to is the one barnet's own components pass.


@pytest.mark.parametrize("kind", sorted(TOPOLOGY_EXAMPLES))
def test_topology_passes_the_shipped_contract_check(kind: str):
    check_topology(topologies.validate(TOPOLOGY_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(TYPE_EXAMPLES))
def test_type_assignment_passes_the_shipped_contract_check(kind: str):
    # The examples are for the single pair b0-s0, as in the tests above.
    network = _config(SINGLE_PAIR, UNIFORM_TYPES).build(run_seed=0).network
    check_type_assignment(type_assignments.validate(TYPE_EXAMPLES[kind]), network)


@pytest.mark.parametrize("kind", sorted(POPULATION_VARIANTS))
def test_population_passes_the_shipped_contract_check(kind: str):
    check_population(populations.validate(POPULATION_VARIANTS[kind]))


@pytest.mark.parametrize("kind", sorted(LOCAL_NETWORK_EXAMPLES))
def test_local_network_passes_the_shipped_contract_check(kind: str):
    check_local_network(local_networks.validate(LOCAL_NETWORK_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(BOUNDARY_RULE_EXAMPLES))
def test_boundary_rule_passes_the_shipped_contract_check(kind: str):
    check_boundary_rule(boundary_rules.validate(BOUNDARY_RULE_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(METRIC_EXAMPLES))
def test_metric_passes_the_shipped_contract_check(kind: str):
    check_metric(metrics.validate(METRIC_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(SIDES_RULE_EXAMPLES))
def test_sides_rule_passes_the_shipped_contract_check(kind: str):
    check_sides_rule(sides_rules.validate(SIDES_RULE_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(NETWORK_MEASURE_EXAMPLES))
def test_network_measure_passes_the_shipped_contract_check(kind: str):
    check_network_measure(network_measures.validate(NETWORK_MEASURE_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(AGENT_MEASURE_EXAMPLES))
def test_agent_measure_passes_the_shipped_contract_check(kind: str):
    check_agent_measure(agent_measures.validate(AGENT_MEASURE_EXAMPLES[kind]))


@pytest.mark.parametrize("kind", sorted(AGENT_OUTCOME_EXAMPLES))
def test_agent_outcome_passes_the_shipped_contract_check(kind: str):
    check_agent_outcome(agent_outcomes.validate(AGENT_OUTCOME_EXAMPLES[kind]))
