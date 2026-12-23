"""``barnet.testing``: the contract checks a project runs on its own components.

Each check fails on a component broken for one clause of the
contract, naming the clause; ``test_contracts.py`` runs them on every built-in kind.
"""

import itertools
from collections.abc import Mapping
from fractions import Fraction
from typing import Literal, override

import numpy as np
import pytest
from pydantic import ConfigDict, Field

from barnet import (
    FLOAT,
    Agent,
    BipartiteNetwork,
    BoundaryRule,
    BuyerSellerMarket,
    InducedSubgraph,
    LocalModel,
    LocalNetwork,
    Metric,
    Network,
    Numbers,
    Population,
    SidesRule,
    StationaryAgent,
    Topology,
    TypeAssignment,
    Types,
)
from barnet.metrics import Outcome
from barnet.network_measures import (
    AgentMeasure,
    MeasureValue,
    NetworkMeasure,
    agent_measures,
    network_measures,
)
from barnet.networks import Sides
from barnet.registries import (
    boundary_rules,
    local_networks,
    metrics,
    populations,
    sides_rules,
    topologies,
    type_assignments,
)
from barnet.sides import sides_from_colors
from barnet.talamas import CutoffSystem
from barnet.testing import (
    check_agent_measure,
    check_boundary_rule,
    check_local_network,
    check_metric,
    check_network_measure,
    check_population,
    check_sides_rule,
    check_topology,
    check_type_assignment,
)

# --- broken components fail, naming the clause ---------------------------------------


class _Unregistered(Topology):
    kind: Literal["unregistered"] = "unregistered"

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))


_BUILDS = itertools.count(1)


@topologies.register
class _Unseeded(Topology):
    """Draws from its own state, not from the generator: every build differs."""

    kind: Literal["test_unseeded"] = "test_unseeded"

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        sellers = tuple(f"s{i}" for i in range(next(_BUILDS)))
        return BipartiteNetwork(("b0",), sellers, tuple(("b0", s) for s in sellers))


@topologies.register
class _Mutable(Topology):
    model_config = ConfigDict(frozen=False)
    kind: Literal["test_mutable"] = "test_mutable"

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))


@topologies.register
class _Lossy(Topology):
    kind: Literal["test_lossy"] = "test_lossy"
    n: int = Field(default=1, exclude=True)

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))


@topologies.register
class _MutableMapping(Topology):
    kind: Literal["test_mutable_mapping"] = "test_mutable_mapping"
    weights: dict[str, float] = Field(default_factory=lambda: {"b0": 1.0})

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))


@topologies.register
class _NoNetwork(Topology):
    kind: Literal["test_no_network"] = "test_no_network"

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return ("b0", "s0")  # type: ignore[return-value]  reason: the broken component under test


def test_a_component_with_a_modifiable_mapping_fails_the_immutability_clause():
    with pytest.raises(AssertionError, match="mapping 'weights' can be modified"):
        check_topology(_MutableMapping())


def test_a_topology_building_no_network_fails_the_network_clause():
    with pytest.raises(AssertionError, match="not a network"):
        check_topology(_NoNetwork())


def test_an_unregistered_topology_fails_the_registration_clause():
    with pytest.raises(AssertionError, match="is not registered"):
        check_topology(_Unregistered())


def test_a_topology_ignoring_its_generator_fails_the_reproducibility_clause():
    with pytest.raises(AssertionError, match="not reproducible"):
        check_topology(_Unseeded())


@topologies.register
class _ValidatedButMutable(Topology):
    model_config = ConfigDict(frozen=False, validate_assignment=True)
    kind: Literal["test_validated_mutable"] = "test_validated_mutable"
    m: int = 2

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))


def test_a_component_whose_fields_validate_but_can_change_fails_the_immutability_clause():
    with pytest.raises(AssertionError, match="immutability: its fields can be modified"):
        check_topology(_ValidatedButMutable())


def test_a_mutable_component_fails_the_immutability_clause():
    with pytest.raises(AssertionError, match="can be modified"):
        check_topology(_Mutable())


def test_a_component_that_loses_a_field_in_json_fails_the_round_trip_clause():
    with pytest.raises(AssertionError, match="round trip"):
        check_topology(_Lossy(n=3))


@type_assignments.register
class _BuyersOnly(TypeAssignment):
    kind: Literal["test_buyers_only"] = "test_buyers_only"

    @override
    def build(self, network: BipartiteNetwork, rng: np.random.Generator) -> Types:
        return Types(v=dict.fromkeys(network.buyers, 1.0), c={})


def test_a_type_assignment_missing_a_cost_fails_the_coverage_clause():
    with pytest.raises(AssertionError, match="cost"):
        check_type_assignment(_BuyersOnly())


@populations.register
class _Strangers(Population):
    kind: Literal["test_strangers"] = "test_strangers"

    @override
    def build[N: (float, Fraction)](
        self, market: BuyerSellerMarket, numbers: Numbers[N]
    ) -> Mapping[str, Agent[N]]:
        # Every agent proposes to an agent of its own side: never a neighbor.
        return {
            i: StationaryAgent(market.side(i), i, numbers.read(1.0), numbers.read(0.0))
            for i in market.agents
        }


@populations.register
class _FloatsAlways(Population):
    kind: Literal["test_floats_always"] = "test_floats_always"

    @override
    def build[N: (float, Fraction)](
        self, market: BuyerSellerMarket, numbers: Numbers[N]
    ) -> Mapping[str, Agent[N]]:
        # Offers in floats whatever the run's arithmetic.
        return {  # type: ignore[return-value]  reason: the broken component under test
            i: StationaryAgent(
                market.side(i),
                market.neighbors(i)[0],
                FLOAT.read(market.type_of(i)),
                FLOAT.read(market.type_of(i)),
            )
            for i in market.agents
        }


def test_a_population_proposing_to_a_non_neighbor_fails_the_receiver_clause():
    with pytest.raises(AssertionError, match="not a neighbor"):
        check_population(_Strangers())


def test_a_population_ignoring_exact_arithmetic_fails_the_arithmetic_clause():
    with pytest.raises(AssertionError, match="arithmetic:"):
        check_population(_FloatsAlways())


@local_networks.register
class _RootOnly(LocalNetwork):
    kind: Literal["test_root_only"] = "test_root_only"

    @override
    def build[N: (float, Fraction)](
        self, system: CutoffSystem[N], agent: str, depth: int | None
    ) -> LocalModel[N]:
        alone = CutoffSystem(
            sides={agent: system.sides[agent]},
            types={agent: system.types[agent]},
            links=(),
            chi={agent: system.chi[agent]},
            omega={agent: system.omega[agent]},
        )
        return LocalModel(alone, agent, {agent: agent}, {})


def test_a_local_network_that_never_sees_the_whole_component_fails_the_depth_clause():
    with pytest.raises(AssertionError, match="unbounded depth"):
        check_local_network(_RootOnly())


@local_networks.register
class _RootFirst(LocalNetwork):
    """The induced model, but with the agent's own node listed first."""

    kind: Literal["test_root_first"] = "test_root_first"

    @override
    def build[N: (float, Fraction)](
        self, system: CutoffSystem[N], agent: str, depth: int | None
    ) -> LocalModel[N]:
        model = InducedSubgraph().build(system, agent, depth)
        local = model.system
        order = [agent, *(i for i in local.sides if i != agent)]
        reordered = CutoffSystem(
            sides={i: local.sides[i] for i in order},
            types=dict(local.types),
            links=local.links,
            chi=dict(local.chi),
            omega=dict(local.omega),
        )
        return LocalModel(reordered, agent, model.agent_of, model.unseen)


def test_a_local_network_whose_unbounded_model_depends_on_the_agent_fails():
    # Solving is order-sensitive at ties, so at unbounded depth every agent of a
    # component must get the same model, node for node and in the same order.
    with pytest.raises(AssertionError, match="unbounded depth"):
        check_local_network(_RootFirst())


@boundary_rules.register
class _Meddling(BoundaryRule):
    kind: Literal["test_meddling"] = "test_meddling"

    @override
    def apply[N: (float, Fraction)](self, model: LocalModel[N]) -> LocalModel[N]:
        types = {node: t + t for node, t in model.system.types.items()}
        system = CutoffSystem(
            model.system.sides, types, model.system.links, model.system.chi, model.system.omega
        )
        return LocalModel(system, model.root, model.agent_of, model.unseen, model.stand_ins)


@boundary_rules.register
class _LooseStandIn(BoundaryRule):
    """Adds a stand-in linked to no one, even at unbounded depth."""

    kind: Literal["test_loose_stand_in"] = "test_loose_stand_in"

    @override
    def apply[N: (float, Fraction)](self, model: LocalModel[N]) -> LocalModel[N]:
        system = model.system
        root = model.root
        system = CutoffSystem(
            {**system.sides, "loose": system.sides[root]},
            {**system.types, "loose": system.types[root]},
            system.links,
            {**system.chi, "loose": system.chi[root]},
            {**system.omega, "loose": system.omega[root]},
        )
        return LocalModel(system, root, model.agent_of, model.unseen, frozenset({"loose"}))


def test_a_boundary_rule_adding_an_unlinked_stand_in_fails_the_stand_in_clause():
    with pytest.raises(AssertionError, match=r"stand-ins:.*not linked to an edge agent"):
        check_boundary_rule(_LooseStandIn())


def test_a_boundary_rule_changing_an_inner_agent_fails_the_edge_clause():
    with pytest.raises(AssertionError, match="edge agents only:"):
        check_boundary_rule(_Meddling())


@metrics.register
class _Forgetful(Metric):
    kind: Literal["test_forgetful"] = "test_forgetful"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("first", "second")

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, float | None]:
        return {"first": 1.0}


@metrics.register
class _Wordy(Metric):
    kind: Literal["test_wordy"] = "test_wordy"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("word",)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, float | None]:
        return {"word": "high"}  # type: ignore[dict-item]  reason: the broken component under test


def test_a_metric_missing_a_column_fails_the_columns_clause():
    with pytest.raises(AssertionError, match="columns"):
        check_metric(_Forgetful())


def test_a_metric_with_a_value_that_is_not_a_number_fails_the_values_clause():
    with pytest.raises(AssertionError, match="number"):
        check_metric(_Wordy())


# --- sides rules --------------------------------------------

_SIDES_DRAWS = itertools.count(1)


@sides_rules.register
class _UnseededSides(SidesRule):
    """Makes a different agent the buyer at every call: not reproducible."""

    kind: Literal["test_unseeded_sides"] = "test_unseeded_sides"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        first = next(_SIDES_DRAWS) % 2
        buyers = network.agents[first::2]
        return sides_from_colors(network, {a: 0 if a in buyers else 1 for a in network.agents})


@sides_rules.register
class _OverDropping(SidesRule):
    kind: Literal["test_over_dropping"] = "test_over_dropping"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        return Sides(BipartiteNetwork(("b0",), ("s0",), ()), len(network.links) + 1)


@sides_rules.register
class _NotSides(SidesRule):
    kind: Literal["test_not_sides"] = "test_not_sides"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        return network  # type: ignore[return-value]  reason: a rule broken on purpose


def test_a_sides_rule_ignoring_its_generator_fails_the_reproducibility_clause():
    with pytest.raises(AssertionError, match="reproducibility"):
        check_sides_rule(_UnseededSides())


def test_a_sides_rule_dropping_more_links_than_exist_fails_the_dropped_clause():
    with pytest.raises(AssertionError, match="dropped"):
        check_sides_rule(_OverDropping())


def test_a_sides_rule_returning_no_sides_fails_the_sides_clause():
    with pytest.raises(AssertionError, match="sides"):
        check_sides_rule(_NotSides())


def test_a_topology_returning_a_plain_network_passes():
    check_topology(topologies.validate({"kind": "hypercube", "d": 2}))


@sides_rules.register
class _PlainSides(SidesRule):
    kind: Literal["test_plain_sides"] = "test_plain_sides"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        return Sides(network, 0)  # type: ignore[arg-type]  reason: a rule broken on purpose


def test_a_sides_rule_returning_a_plain_network_fails_the_sides_clause():
    with pytest.raises(AssertionError, match="not a buyer-seller network"):
        check_sides_rule(_PlainSides())


# --- network and agent measures -------------------------------

_MEASURES = itertools.count()


@network_measures.register
class _MissingColumn(NetworkMeasure):
    kind: Literal["test_missing_column"] = "test_missing_column"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("a", "b")

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return {"a": 1}


@network_measures.register
class _NotANumber(NetworkMeasure):
    kind: Literal["test_nan_measure"] = "test_nan_measure"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("a",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return {"a": float("nan")}


@network_measures.register
class _Drifting(NetworkMeasure):
    kind: Literal["test_drifting"] = "test_drifting"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("a",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return {"a": next(_MEASURES)}


@agent_measures.register
class _MissingAgent(AgentMeasure):
    kind: Literal["test_missing_agent"] = "test_missing_agent"

    @override
    def column(self) -> str:
        return "a"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return dict.fromkeys(network.agents[1:], 0)


@agent_measures.register
class _TextValue(AgentMeasure):
    kind: Literal["test_text_value"] = "test_text_value"

    @override
    def column(self) -> str:
        return "a"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return dict.fromkeys(network.agents, "high")  # type: ignore[arg-type]  reason: broken on purpose


@agent_measures.register
class _DriftingAgents(AgentMeasure):
    kind: Literal["test_drifting_agents"] = "test_drifting_agents"

    @override
    def column(self) -> str:
        return "a"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return dict.fromkeys(network.agents, next(_MEASURES))


def test_a_network_measure_missing_a_column_fails_the_columns_clause():
    with pytest.raises(AssertionError, match="columns"):
        check_network_measure(_MissingColumn())


def test_a_network_measure_giving_nan_fails_the_values_clause():
    with pytest.raises(AssertionError, match="values"):
        check_network_measure(_NotANumber())


def test_a_network_measure_that_drifts_fails_the_reproducibility_clause():
    with pytest.raises(AssertionError, match="reproducibility"):
        check_network_measure(_Drifting())


def test_an_agent_measure_missing_an_agent_fails_the_agents_clause():
    with pytest.raises(AssertionError, match="agents"):
        check_agent_measure(_MissingAgent())


def test_an_agent_measure_giving_text_fails_the_values_clause():
    with pytest.raises(AssertionError, match="values"):
        check_agent_measure(_TextValue())


def test_an_agent_measure_that_drifts_fails_the_reproducibility_clause():
    with pytest.raises(AssertionError, match="reproducibility"):
        check_agent_measure(_DriftingAgents())
