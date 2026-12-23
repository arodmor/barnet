"""Local networks of depth-k agents (D-S1): induced subgraph and tree unravelling."""

from collections import deque
from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.arithmetic import EXACT
from barnet.examples import talamas_w
from barnet.local_models import (
    InducedSubgraph,
    LocalModel,
    Pessimistic,
    Prior,
    TreeUnravelling,
    Truncation,
    local_cutoffs,
    local_networks,
)
from barnet.market import BuyerSellerMarket, Link
from barnet.rng import stream
from barnet.talamas import market_system
from tests.markets import hand_market
from tests.registry_support import built_in_kinds

NETWORK_EXAMPLES: dict[str, dict[str, Any]] = {
    "induced": {"kind": "induced"},
    "tree": {"kind": "tree"},
}

CYCLE = hand_market(
    {"b0": 1.0, "b1": 0.8},
    {"s0": 0.0, "s1": 0.6},
    (("b0", "s0"), ("b0", "s1"), ("b1", "s0"), ("b1", "s1")),
)


def test_on_a_cycle_the_tree_and_induced_local_cutoffs_differ():
    # The 4-cycle b0-s0-b1-s1 with n = 4, delta = 0.9: chi = 9/13, and a free pair shares
    # its surplus at chi / (1 + chi) = 9/22 each (Algorithm A, design/04 §2.6).
    # Both models first tie b0 and s0 at 9/22 (surplus 1, each other's best). Then s1's
    # only gain is from b1 (surplus 0.2); her gain from b0 is 0.4 - 9/22 < 0.
    # - Tree: the copy of b1 next to s1 is a leaf, so s1 and it are a mutual pair:
    #   z_s1 = (9/22)(0.2) = 9/110 and rho_s1 = 0.6 + 9/110 = 15/22.
    # - Induced: b1 is one agent, who ties to s0 at (9/13)(0.8 - 9/22) = 387/1430 > 0.2,
    #   so s1 gains nothing from her either: z_s1 = 0 and rho_s1 = 3/5.
    tree = local_cutoffs(CYCLE, "b0", 2, TreeUnravelling(), Truncation(), EXACT)
    induced = local_cutoffs(CYCLE, "b0", 2, InducedSubgraph(), Truncation(), EXACT)
    assert dict(tree.neighbors) == {"s0": Fraction(9, 22), "s1": Fraction(15, 22)}
    assert dict(induced.neighbors) == {"s0": Fraction(9, 22), "s1": Fraction(3, 5)}
    assert tree.own == induced.own == Fraction(13, 22)


def _random_tree(seed: int, size: int) -> BuyerSellerMarket:
    """A tree-shaped market: each new agent links to a random earlier one, on the other side."""
    rng = stream(seed, "tree")
    sides = ["buyer"]
    links: list[Link] = []
    for new in range(1, size):
        parent = int(rng.integers(new))
        sides.append("seller" if sides[parent] == "buyer" else "buyer")
        pair = (parent, new) if sides[parent] == "buyer" else (new, parent)
        links.append((f"a{pair[0]}", f"a{pair[1]}"))
    types = rng.uniform(0, 1, size)
    v = {f"a{i}": float(types[i]) for i in range(size) if sides[i] == "buyer"}
    c = {f"a{i}": float(types[i]) for i in range(size) if sides[i] == "seller"}
    return hand_market(v, c, tuple(links))


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10**6), size=st.integers(2, 9), depth=st.integers(1, 4))
def test_on_a_tree_market_the_tree_and_induced_local_cutoffs_agree(
    seed: int, size: int, depth: int
):
    # On a tree, each agent within k links is reached by exactly one non-backtracking
    # walk, so the two local systems are the same up to node names.
    market = _random_tree(seed, size)
    for rule in (Truncation(), Pessimistic()):
        for agent in market.agents:
            tree = local_cutoffs(market, agent, depth, TreeUnravelling(), rule, EXACT)
            induced = local_cutoffs(market, agent, depth, InducedSubgraph(), rule, EXACT)
            # Node ids differ by design; what the agent uses must not.
            assert (tree.own, dict(tree.neighbors), tree.receiver) == (
                induced.own,
                dict(induced.neighbors),
                induced.receiver,
            )


def test_every_registered_local_network_has_an_example():
    assert built_in_kinds(local_networks) == set(NETWORK_EXAMPLES)


def _distances(model: LocalModel[float]) -> dict[str, int]:
    distance = {model.root: 0}
    queue = deque([model.root])
    while queue:
        node = queue.popleft()
        for other in model.system.neighbors[node]:
            if other not in distance:
                distance[other] = distance[node] + 1
                queue.append(other)
    return distance


@pytest.mark.parametrize("kind", sorted(NETWORK_EXAMPLES))
@pytest.mark.parametrize("depth", [1, 2, 3, None])
@pytest.mark.parametrize("market", [talamas_w(delta=0.98).build(run_seed=0), CYCLE])
def test_a_local_network_builds_a_faithful_local_model(
    kind: str, depth: int | None, market: BuyerSellerMarket
):
    network = local_networks.validate(NETWORK_EXAMPLES[kind])
    system = market_system(market)
    for agent in system.agents:
        model = network.build(system, agent, depth)
        assert model.agent_of[model.root] == agent
        for node, copied in model.agent_of.items():
            assert model.system.sides[node] == system.sides[copied]
            assert model.system.types[node] == system.types[copied]
            assert model.system.chi[node] == system.chi[copied]
            assert model.system.omega[node] == system.omega[copied]
        for buyer, seller in model.system.links:
            assert (model.agent_of[buyer], model.agent_of[seller]) in system.links
        assert set(model.neighbor_nodes) == set(system.neighbors[agent])
        distance = _distances(model)
        assert all(d <= (depth if depth is not None else market.n) for d in distance.values())
        expected_edge: set[str] = (
            {n for n, d in distance.items() if d == depth} if depth else set()
        )
        assert set(model.edge) == expected_edge
        assert not model.system.pinned
        # Unseen links counted another way: induced, the edge agent's market neighbors
        # outside the view; tree, her market neighbors other than her parent copy's agent.
        in_view = set(model.agent_of.values())
        for node, unseen in model.unseen.items():
            agent_neighbors = system.neighbors[model.agent_of[node]]
            if kind == "induced":
                assert unseen == sum(1 for j in agent_neighbors if j not in in_view)
            else:
                (parent,) = model.system.neighbors[node]
                assert unseen == sum(1 for j in agent_neighbors if j != model.agent_of[parent])
        assert not model.stand_ins


@pytest.mark.parametrize(
    ("network", "agent", "depth", "expected"),
    [
        # Market W from b3: at depth 1 the edge agents s1 and s2 each have degree 2 and
        # one link in view; at depth 2 the edge agents b1 and b2 have one link, in view.
        (InducedSubgraph(), "b3", 1, {"s1": 1, "s2": 1}),
        (InducedSubgraph(), "b3", 2, {"b1": 0, "b2": 0}),
        (TreeUnravelling(), "b3", 1, {"s1": 1, "s2": 1}),
    ],
)
def test_unseen_links_of_edge_agents_in_market_w(
    network: InducedSubgraph | TreeUnravelling, agent: str, depth: int, expected: dict[str, int]
):
    system = market_system(talamas_w(delta=0.98).build(run_seed=0))
    model = network.build(system, agent, depth)
    assert {model.agent_of[node]: u for node, u in model.unseen.items()} == expected


def test_unseen_links_on_the_cycle_differ_between_networks():
    # From b0 at depth 2 on the 4-cycle, the edge agent b1 has both her links in view in
    # the induced model; each of her two copies in the tree sees only its parent link.
    system = market_system(CYCLE)
    induced = InducedSubgraph().build(system, "b0", 2)
    tree = TreeUnravelling().build(system, "b0", 2)
    assert dict(induced.unseen) == {"b1": 0}
    assert sorted(tree.unseen.values()) == [1, 1]
    assert {tree.agent_of[node] for node in tree.unseen} == {"b1"}


def test_the_prior_rule_in_a_tree_counts_degree_minus_one_unseen_links():
    # From b0 at depth 2 on the 4-cycle, each copy of b1 sees only its parent link: one
    # unseen link, so a stand-in seller of cost 0 + (1 - 0) / 2 = 1/2 (prior [0, 1]).
    # chi = 9/13, free-pair share 9/22. b0-s0 is mutual (z = 9/22). The copy of b1 next
    # to s1 prefers its stand-in (surplus 0.3) to s1 (0.2): z = (9/22)(0.3) = 27/220 each.
    # s1 then gains (9/13)(0.2 - 27/220) = 153/2860 from that copy, more than from b0, so
    # rho_s1 = 0.6 + 153/2860 = 1869/2860 (15/22 under truncation).
    cutoffs = local_cutoffs(CYCLE, "b0", 2, TreeUnravelling(), Prior(), EXACT)
    assert dict(cutoffs.neighbors) == {"s0": Fraction(9, 22), "s1": Fraction(1869, 2860)}
