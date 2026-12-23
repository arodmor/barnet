"""Sides rules: a buyer-seller market's sides from a role-free network (network lens, 01)."""

import itertools

import numpy as np
import pytest

from barnet import BipartiteNetwork, MarketConfig, Network, SidesRule
from barnet.networks import (
    AgentDegree,
    AsBuilt,
    Betweenness,
    ByMeasure,
    Components,
    DoubleCover,
    Eigenvector,
    MaxCut,
    NotBipartiteError,
    RandomSides,
    measure_network,
    spectral_radius,
    two_coloring,
)
from tests.approx import assert_close

RNG = np.random.default_rng(0)


def _path(n: int) -> Network:
    agents = tuple(f"a{k}" for k in range(n))
    return Network(agents, tuple(itertools.pairwise(agents)))


def test_a_path_alternates_from_its_first_agent():
    assert two_coloring(_path(5)) == {"a0": 0, "a1": 1, "a2": 0, "a3": 1, "a4": 0}


def test_each_component_starts_with_a_buyer():
    network = Network(("x", "y", "p", "q"), (("y", "x"), ("q", "p")))
    assert two_coloring(network) == {"x": 0, "y": 1, "p": 0, "q": 1}


def test_an_odd_cycle_is_named():
    agents = tuple(f"a{k}" for k in range(5))
    ring = Network(agents, [*itertools.pairwise(agents), ("a4", "a0")])
    with pytest.raises(NotBipartiteError) as caught:
        two_coloring(ring)
    cycle = caught.value.cycle
    assert len(cycle) % 2 == 1
    assert sorted(cycle) == sorted(agents)
    for i, j in zip(cycle, cycle[1:] + cycle[:1], strict=True):
        assert j in ring.neighbors(i)


def test_the_odd_cycle_found_is_a_cycle_of_the_network():
    # A triangle hanging off a path: the cycle is the triangle only.
    network = Network(
        ("a", "b", "c", "d", "e"), (("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("c", "e"))
    )
    with pytest.raises(NotBipartiteError) as caught:
        two_coloring(network)
    cycle = caught.value.cycle
    assert sorted(cycle) == ["c", "d", "e"]


def test_the_error_names_the_opt_in_rules():
    with pytest.raises(NotBipartiteError, match="random, max_cut, by_measure, double_cover"):
        AsBuilt().build(Network(("a", "b", "c"), (("a", "b"), ("b", "c"), ("a", "c"))), RNG)


def test_as_built_keeps_a_two_sided_network():
    network = BipartiteNetwork(("b0",), ("s0", "s1"), (("b0", "s0"), ("b0", "s1")))
    sides = AsBuilt().build(network, RNG)
    assert sides.network is network
    assert sides.dropped == 0


def test_as_built_uses_buyer_and_seller_groups():
    network = Network(
        ("s0", "b0", "b1"),
        (("s0", "b0"), ("s0", "b1")),
        {"seller": ("s0",), "buyer": ("b0", "b1"), "block": ("b1",)},
    )
    sides = AsBuilt().build(network, RNG).network
    assert sides.buyers == ("b0", "b1")
    assert sides.sellers == ("s0",)
    assert sides.links == (("b0", "s0"), ("b1", "s0"))
    assert sides.groups["block"] == ("b1",)


def test_as_built_refuses_groups_that_miss_an_agent():
    network = Network(("b0", "s0", "x"), (("b0", "s0"),), {"buyer": ("b0",), "seller": ("s0",)})
    with pytest.raises(ValueError, match="cover every agent"):
        AsBuilt().build(network, RNG)


def test_as_built_two_colors_a_bipartite_network_without_dropping():
    sides = AsBuilt().build(_path(4), RNG)
    assert sides.network.buyers == ("a0", "a2")
    assert sides.network.sellers == ("a1", "a3")
    assert sides.dropped == 0
    assert len(sides.network.links) == 3


def test_a_market_defaults_to_as_built_and_old_configurations_still_validate():
    config = MarketConfig.model_validate(
        {"topology": {"kind": "cycle", "m": 3}, "types": {"kind": "uniform"}, "delta": 0.9}
    )
    assert config.sides == AsBuilt()
    assert config.model_dump(mode="json")["sides"] == {"kind": "as_built"}


def test_a_lattice_becomes_a_buyer_seller_market():
    config = MarketConfig.model_validate(
        {
            "topology": {"kind": "lattice", "dimensions": [3, 4]},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    market = config.build(run_seed=1)
    assert market.n == 12
    assert len(market.links) == 3 * 3 + 4 * 2
    assert market.buyers[0] == "a0"
    assert market.side("a1") == "seller"
    assert market.side("a5") == "buyer"  # a5 is at (1, 1): an even coordinate sum


def test_a_periodic_lattice_of_odd_size_is_refused():
    config = MarketConfig.model_validate(
        {
            "topology": {"kind": "lattice", "dimensions": [3, 4], "periodic": True},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    with pytest.raises(NotBipartiteError, match="odd length 3"):
        config.build(run_seed=1)


# --- Opt-in rules (network lens, 03) ---------------------------------------------------


def _random_network(seed: int, n: int = 12, p: float = 0.35) -> Network:
    rng = np.random.default_rng(seed)
    agents = tuple(f"a{k}" for k in range(n))
    links = [(i, j) for i, j in itertools.combinations(agents, 2) if rng.random() < p]
    return Network(agents, links)


def _triangle_with_tail() -> Network:
    return Network(("a", "b", "c", "d"), (("a", "b"), ("b", "c"), ("a", "c"), ("c", "d")))


def _kept_by(network: Network, color: dict[str, int]) -> int:
    return sum(color[i] != color[j] for i, j in network.links)


OPT_IN = (
    RandomSides(),
    RandomSides(buyer_share=0.3),
    MaxCut(),
    ByMeasure(measure=AgentDegree()),
    ByMeasure(measure=Betweenness(), seller_share=0.25, high="buyer"),
    DoubleCover(),
)


@pytest.mark.parametrize("rule", OPT_IN, ids=repr)
@pytest.mark.parametrize("seed", range(8))
def test_each_rule_gives_a_two_sided_network_and_counts_what_it_drops(
    rule: SidesRule, seed: int
) -> None:
    network = _random_network(seed)
    sides = rule.build(network, np.random.default_rng(seed))
    two_sided = sides.network
    buyers = set(two_sided.buyers)
    assert all(b in buyers and s not in buyers for b, s in two_sided.links)
    if isinstance(rule, DoubleCover):
        assert sides.dropped == 0
        assert len(two_sided.links) == 2 * len(network.links)
    else:
        assert set(two_sided.agents) == set(network.agents)
        assert len(two_sided.links) + sides.dropped == len(network.links)
        kept = {frozenset(link) for link in two_sided.links}
        assert kept <= {frozenset(link) for link in network.links}


@pytest.mark.parametrize("rule", OPT_IN, ids=repr)
def test_the_same_seed_gives_the_same_sides(rule: SidesRule) -> None:
    network = _random_network(3)
    first = rule.build(network, np.random.default_rng(11))
    again = rule.build(network, np.random.default_rng(11))
    assert first == again


def test_random_sides_follow_the_buyer_share():
    agents = tuple(f"a{k}" for k in range(4000))
    network = Network(agents, ())
    buyers = RandomSides(buyer_share=0.3).build(network, np.random.default_rng(0)).network.buyers
    # Binomial(4000, 0.3): sd about 29; 5 sd is about 145.
    assert abs(len(buyers) - 1200) < 145


def test_random_sides_refuse_a_share_outside_zero_one():
    with pytest.raises(ValueError, match="buyer_share"):
        RandomSides(buyer_share=1.0)


@pytest.mark.parametrize("seed", range(20))
def test_max_cut_keeps_at_least_its_random_start_and_is_a_local_optimum(seed: int) -> None:
    network = _random_network(seed, n=15, p=0.4)
    start = np.random.default_rng(seed).integers(0, 2, size=network.n)
    start_color = {a: int(c) for a, c in zip(network.agents, start, strict=True)}
    two_sided = MaxCut().build(network, np.random.default_rng(seed)).network
    color = dict.fromkeys(two_sided.buyers, 0) | dict.fromkeys(two_sided.sellers, 1)
    assert len(two_sided.links) >= _kept_by(network, start_color)
    assert len(two_sided.links) == _kept_by(network, color)
    for agent in network.agents:
        same = sum(color[j] == color[agent] for j in network.neighbors(agent))
        assert 2 * same <= len(network.neighbors(agent))


def test_max_cut_keeps_every_link_of_a_bipartite_network():
    sides = MaxCut().build(_path(7), np.random.default_rng(0))
    assert sides.dropped == 0


def test_max_cut_of_a_triangle_drops_one_link():
    triangle = Network(("a", "b", "c"), (("a", "b"), ("b", "c"), ("a", "c")))
    assert MaxCut().build(triangle, np.random.default_rng(0)).dropped == 1


def test_by_measure_makes_the_highest_degree_agents_sellers():
    # A star with center x and leaves l0..l4, plus the link l0-l1: x has degree 5.
    leaves = tuple(f"l{k}" for k in range(5))
    network = Network(("x", *leaves), (*(("x", leaf) for leaf in leaves), ("l0", "l1")))
    two_sided = (
        ByMeasure(measure=AgentDegree(), seller_share=1 / 6)
        .build(network, np.random.default_rng(0))
        .network
    )
    assert two_sided.sellers == ("x",)
    assert two_sided.links == tuple((leaf, "x") for leaf in leaves)


def test_by_measure_high_buyer_puts_the_top_agents_among_the_buyers():
    leaves = tuple(f"l{k}" for k in range(5))
    network = Network(("x", *leaves), tuple(("x", leaf) for leaf in leaves))
    rule = ByMeasure(measure=AgentDegree(), seller_share=5 / 6, high="buyer")
    two_sided = rule.build(network, np.random.default_rng(0)).network
    assert two_sided.buyers == ("x",)
    assert len(two_sided.sellers) == 5


def test_by_measure_breaks_ties_with_the_stream():
    ring = Network(
        tuple(f"a{k}" for k in range(8)),
        tuple((f"a{k}", f"a{(k + 1) % 8}") for k in range(8)),
    )
    rule = ByMeasure(measure=AgentDegree())
    seen = {rule.build(ring, np.random.default_rng(seed)).network.sellers for seed in range(10)}
    assert len(seen) > 1
    assert all(len(sellers) == 4 for sellers in seen)


def test_by_measure_refuses_an_undefined_measure():
    # Eigenvector centrality is undefined when the network has no links.
    network = Network(("a", "b"), ())
    with pytest.raises(ValueError, match=r"eigenvector.*undefined"):
        ByMeasure(measure=Eigenvector()).build(network, np.random.default_rng(0))


def test_double_cover_doubles_each_agent_and_link():
    sides = DoubleCover().build(_triangle_with_tail(), np.random.default_rng(0))
    two_sided = sides.network
    assert two_sided.buyers == ("a.b", "b.b", "c.b", "d.b")
    assert two_sided.sellers == ("a.s", "b.s", "c.s", "d.s")
    assert ("a.b", "b.s") in two_sided.links
    assert ("b.b", "a.s") in two_sided.links
    assert sides.dropped == 0


def test_double_cover_of_a_bipartite_network_is_two_disconnected_copies():
    path = Network(("a", "b", "c", "d"), (("a", "b"), ("b", "c"), ("c", "d")))
    cover = DoubleCover().build(path, np.random.default_rng(0)).network
    values = measure_network(cover, [Components()])
    assert values["components"] == 2
    assert values["largest_component_share"] == 0.5
    assert len(cover.links) == 2 * len(path.links)


@pytest.mark.parametrize("seed", range(5))
def test_double_cover_spectrum_is_the_network_spectrum_and_its_negatives(seed: int) -> None:
    network = _random_network(seed, n=9)
    cover = DoubleCover().build(network, np.random.default_rng(0)).network

    def spectrum(of: Network) -> list[float]:
        index = {a: k for k, a in enumerate(of.agents)}
        adjacency = np.zeros((of.n, of.n))
        for i, j in of.links:
            adjacency[index[i], index[j]] = adjacency[index[j], index[i]] = 1
        return sorted(np.linalg.eigvalsh(adjacency).tolist())

    base = spectrum(network)
    expected = sorted(base + [-x for x in base])
    for actual, wanted in zip(spectrum(cover), expected, strict=True):
        assert_close(actual, wanted, tol=1e-9)
    assert_close(spectral_radius(cover), spectral_radius(network), tol=1e-9)


def test_double_cover_copies_further_groups_to_both_copies():
    network = Network(("a", "b"), (("a", "b"),), {"block": ("a",)})
    cover = DoubleCover().build(network, np.random.default_rng(0)).network
    assert cover.groups["block"] == ("a.b", "a.s")


def test_a_triangle_market_builds_with_an_opt_in_rule_and_records_the_drop():
    config = MarketConfig.model_validate(
        {
            "topology": {"kind": "lattice", "dimensions": [3], "periodic": True},
            "sides": {"kind": "max_cut"},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    market = config.build(run_seed=1)
    assert len(market.links) == 2
    assert market.dropped_links == 1


def test_the_topology_drawn_does_not_depend_on_the_sides_rule():
    base = {
        "topology": {"kind": "scale_free", "n_b": 6, "n_s": 6, "gamma": 2.5, "min_degree": 1},
        "types": {"kind": "uniform"},
        "delta": 0.9,
    }
    as_built = MarketConfig.model_validate(base).build(run_seed=4)
    cover = MarketConfig.model_validate(base | {"sides": {"kind": "double_cover"}}).build(
        run_seed=4
    )
    projected = {(i.removesuffix(".b"), j.removesuffix(".s")) for i, j in cover.links}
    assert projected == set(as_built.links) | {(s, b) for b, s in as_built.links}
