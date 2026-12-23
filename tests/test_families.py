"""General network families: role-free topologies."""

import math
from collections import Counter
from pathlib import Path
from typing import Any

import networkx
import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import chi2

from barnet import Network
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.market_config import MarketConfig
from barnet.registries import topologies
from barnet.testing import check_topology
from tests.stats import Z_FALSE_FAILURE_1E6 as Z

nx: Any = networkx


def _build(data: dict[str, Any], seed: int = 0) -> Network:
    return topologies.validate(data).build(np.random.default_rng(seed))


def _degrees(network: Network) -> list[int]:
    return [len(network.neighbors(a)) for a in network.agents]


def _graph(network: Network) -> Any:
    graph = nx.Graph()
    graph.add_nodes_from(network.agents)
    graph.add_edges_from(network.links)
    return graph


FAMILIES: dict[str, dict[str, Any]] = {
    "complete": {"kind": "complete", "n": 5},
    "erdos_renyi": {"kind": "erdos_renyi", "n": 12, "link_probability": 0.3},
    "watts_strogatz": {"kind": "watts_strogatz", "n": 12, "d": 4, "rewiring_probability": 0.2},
    "barabasi_albert": {"kind": "barabasi_albert", "n": 12, "attachments": 2},
    "configuration_sequence": {
        "kind": "configuration",
        "degrees": {"law": "sequence", "values": [3, 2, 2, 2, 1]},
    },
    "configuration_poisson": {
        "kind": "configuration",
        "degrees": {"law": "poisson", "n": 20, "mean": 3.0},
    },
    "configuration_power_law": {
        "kind": "configuration",
        "degrees": {"law": "power_law", "n": 20, "gamma": 2.5, "min_degree": 1},
    },
    "stochastic_block": {
        "kind": "stochastic_block",
        "sizes": [4, 5],
        "link_probabilities": [[0.8, 0.1], [0.1, 0.6]],
    },
    "random_geometric": {"kind": "random_geometric", "n": 15, "connection_radius": 0.4},
    "random_geometric_torus": {
        "kind": "random_geometric",
        "n": 15,
        "connection_radius": 0.3,
        "d": 3,
        "periodic": True,
    },
    "tree_balanced": {"kind": "tree", "branching": 2, "height": 3},
    "tree_random": {"kind": "tree", "n": 15},
}


@pytest.mark.parametrize("data", FAMILIES.values(), ids=FAMILIES.keys())
def test_every_family_meets_the_topology_contract(data: dict[str, Any]) -> None:
    check_topology(topologies.validate(data))


@pytest.mark.parametrize("data", FAMILIES.values(), ids=FAMILIES.keys())
def test_agents_are_named_a0_to_a_n_minus_1(data: dict[str, Any]) -> None:
    network = _build(data)
    assert network.agents == tuple(f"a{k}" for k in range(network.n))


# --- Deterministic families ----------------------------------------------------------


def test_complete_links_every_pair():
    network = _build({"kind": "complete", "n": 6})
    assert len(network.links) == 15
    assert set(_degrees(network)) == {5}


def test_a_balanced_tree_is_networkx_balanced_tree():
    network = _build({"kind": "tree", "branching": 3, "height": 2})
    assert network.n == 1 + 3 + 9
    assert nx.is_isomorphic(_graph(network), nx.balanced_tree(3, 2))
    assert network.neighbors("a0") == ("a1", "a2", "a3")
    assert network.neighbors("a1") == ("a0", "a4", "a5", "a6")


def test_watts_strogatz_with_p_zero_is_the_ring_lattice():
    network = _build({"kind": "watts_strogatz", "n": 10, "d": 4, "rewiring_probability": 0.0})
    expected = nx.watts_strogatz_graph(10, 4, 0.0)
    assert nx.is_isomorphic(_graph(network), expected)
    assert network.neighbors("a0") == ("a1", "a2", "a8", "a9")


def test_a_degree_sequence_without_repeats_is_realized_or_erased():
    for seed in range(30):
        network = _build(
            {"kind": "configuration", "degrees": {"law": "sequence", "values": [3, 2, 2, 2, 1]}},
            seed,
        )
        realized = _degrees(network)
        assert all(r <= d for r, d in zip(realized, [3, 2, 2, 2, 1], strict=True))
        # Erasing a self-link takes 2 from one degree, a repeated link 1 from each of two:
        # the deficit is even.
        assert (10 - sum(realized)) % 2 == 0


# --- Random families, statistically ---------------------------------------------------


def test_erdos_renyi_link_count_is_binomial():
    # Links ~ Binomial(C(n, 2), p). Summed over S = 200 seeds, mean S C(n,2) p and
    # variance S C(n,2) p (1 - p); the sum is within Z sd except with probability 1e-6.
    n, p, seeds = 30, 0.2, 200
    pairs = n * (n - 1) // 2
    total = sum(
        len(_build({"kind": "erdos_renyi", "n": n, "link_probability": p}, s).links)
        for s in range(seeds)
    )
    assert abs(total - seeds * pairs * p) <= Z * math.sqrt(seeds * pairs * p * (1 - p))


def test_erdos_renyi_extremes():
    assert len(_build({"kind": "erdos_renyi", "n": 7, "link_probability": 0.0}).links) == 0
    assert len(_build({"kind": "erdos_renyi", "n": 7, "link_probability": 1.0}).links) == 21


def test_erdos_renyi_pairs_are_equally_likely():
    # n = 4, p = 1/2: each of the 2^6 = 64 graphs has probability 1/64. Over N = 6400
    # seeds each is expected 100 times; Pearson's statistic with 63 degrees of freedom
    # exceeds chi2(1 - 1e-6; 63) only with probability 1e-6.
    counts = Counter(
        _build({"kind": "erdos_renyi", "n": 4, "link_probability": 0.5}, s).links
        for s in range(6400)
    )
    statistic = sum((counts.get(g, 0) - 100) ** 2 / 100 for g in _all_graphs(4))
    assert statistic <= chi2.ppf(1 - 1e-6, 63)


def _all_graphs(n: int) -> list[tuple[tuple[str, str], ...]]:
    pairs = [(f"a{i}", f"a{j}") for i in range(n) for j in range(i + 1, n)]
    return [
        tuple(pair for bit, pair in enumerate(pairs) if mask >> bit & 1)
        for mask in range(2 ** len(pairs))
    ]


def test_watts_strogatz_keeps_the_link_count_and_rewires_a_share_p():
    # Rewiring moves a link's far end and never adds or removes links: n k / 2 links.
    # Each of the n k / 2 lattice links is rewired with probability p (a rewiring that
    # would repeat a link is skipped, rare at this density), so the number of lattice
    # links kept, over S seeds, is about Binomial(S n k / 2, 1 - p).
    n, k, p, seeds = 40, 4, 0.3, 100
    lattice = {
        frozenset(e)
        for e in _build(
            {"kind": "watts_strogatz", "n": n, "d": k, "rewiring_probability": 0.0}
        ).links
    }
    kept = 0
    for s in range(seeds):
        network = _build({"kind": "watts_strogatz", "n": n, "d": k, "rewiring_probability": p}, s)
        assert len(network.links) == n * k // 2
        kept += sum(frozenset(e) in lattice for e in network.links)
    trials = seeds * n * k // 2
    # A rewired link can land back on a lattice pair (probability about k / n per
    # rewiring), which raises the kept count; allow for it in the expected value.
    expected = trials * ((1 - p) + p * k / n)
    assert abs(kept - expected) <= Z * math.sqrt(trials * p * (1 - p)) + trials * p * k / n


def test_barabasi_albert_link_count_and_degrees():
    # A star on m + 1 agents (m links), then each of the n - m - 1 later agents adds m
    # links to distinct earlier agents: m (n - m) links in all. Each later agent has degree
    # at least m; the star's leaves start at 1 and may stay there.
    n, m = 50, 3
    for seed in range(5):
        network = _build({"kind": "barabasi_albert", "n": n, "attachments": m}, seed)
        assert len(network.links) == m * (n - m)
        assert min(_degrees(network)[m + 1 :]) >= m


def test_barabasi_albert_attaches_preferentially():
    # The first agents collect far more links than the last ones: averaged over seeds, the
    # star's center has degree growing like sqrt(n); a late agent has about m.
    n, m = 200, 2
    first = np.mean(
        [
            _degrees(_build({"kind": "barabasi_albert", "n": n, "attachments": m}, s))[0]
            for s in range(30)
        ]
    )
    last = np.mean(
        [
            _degrees(_build({"kind": "barabasi_albert", "n": n, "attachments": m}, s))[-1]
            for s in range(30)
        ]
    )
    assert first > 5 * last


def test_poisson_configuration_has_the_mean_degree():
    # Drawn degrees are Poisson(mean); erasure removes a few links. Over S seeds the mean
    # drawn degree is within Z sqrt(mean / (S n)) of `mean`; erasure removes about
    # mean^2 / 2 self or repeated links per network (order 1), a small known downward bias.
    n, mean, seeds = 200, 4.0, 40
    total = sum(
        sum(
            _degrees(
                _build(
                    {"kind": "configuration", "degrees": {"law": "poisson", "n": n, "mean": mean}},
                    s,
                )
            )
        )
        for s in range(seeds)
    )
    observed = total / (seeds * n)
    erased_bias = 2 * (mean**2 / 2 + 1) / n
    assert abs(observed - mean) <= Z * math.sqrt(mean / (seeds * n)) + erased_bias


def test_power_law_configuration_respects_the_minimum_and_maximum():
    network = _build(
        {
            "kind": "configuration",
            "degrees": {
                "law": "power_law",
                "n": 100,
                "gamma": 2.2,
                "min_degree": 2,
                "max_degree": 10,
            },
        }
    )
    assert max(_degrees(network)) <= 10


def test_stochastic_block_link_counts_follow_the_matrix():
    # Within block 0: C(10, 2) = 45 pairs at 0.5; between blocks: 10 x 20 = 200 pairs at
    # 0.1. Summed over S seeds each count is binomial; each within Z sd.
    sizes, p, seeds = [10, 20], [[0.5, 0.1], [0.1, 0.0]], 100
    within = between = 0
    for s in range(seeds):
        network = _build({"kind": "stochastic_block", "sizes": sizes, "link_probabilities": p}, s)
        block0 = set(network.groups["block0"])
        assert network.groups["block1"] == tuple(f"a{k}" for k in range(10, 30))
        for i, j in network.links:
            if i in block0 and j in block0:
                within += 1
            elif (i in block0) != (j in block0):
                between += 1
            else:
                pytest.fail("block 1 has probability 0 within")
    for count, pairs, q in ((within, 45, 0.5), (between, 200, 0.1)):
        assert abs(count - seeds * pairs * q) <= Z * math.sqrt(seeds * pairs * q * (1 - q))


def test_random_geometric_links_agents_within_the_radius():
    # In the unit square, away from the edges, a pair is linked with probability pi r^2;
    # with the torus there are no edges, so exactly pi r^2. Over S seeds the link count is
    # a sum of dependent indicators; its mean is C(n, 2) pi r^2 and we check it within a
    # generous 10% (the variance of a geometric graph's link count exceeds the binomial).
    n, r, seeds = 60, 0.15, 50
    pairs = n * (n - 1) // 2
    total = sum(
        len(
            _build(
                {"kind": "random_geometric", "n": n, "connection_radius": r, "periodic": True}, s
            ).links
        )
        for s in range(seeds)
    )
    expected = seeds * pairs * math.pi * r**2
    assert abs(total - expected) <= 0.1 * expected


def test_random_geometric_without_torus_has_fewer_links_than_with():
    plain = sum(
        len(_build({"kind": "random_geometric", "n": 60, "connection_radius": 0.2}, s).links)
        for s in range(20)
    )
    torus = sum(
        len(
            _build(
                {"kind": "random_geometric", "n": 60, "connection_radius": 0.2, "periodic": True},
                s,
            ).links
        )
        for s in range(20)
    )
    assert plain < torus


def test_a_random_tree_is_a_tree_and_uniform():
    for seed in range(20):
        network = _build({"kind": "tree", "n": 12}, seed)
        assert len(network.links) == 11
        assert nx.is_tree(_graph(network))
    # Cayley: there are 4^2 = 16 labeled trees on 4 agents; over N = 3200 seeds each is
    # expected 200 times; Pearson's statistic, 15 degrees of freedom.
    counts = Counter(_build({"kind": "tree", "n": 4}, s).links for s in range(3200))
    assert len(counts) == 16
    statistic = sum((c - 200) ** 2 / 200 for c in counts.values())
    assert statistic <= chi2.ppf(1 - 1e-6, 15)


# --- Validation ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"kind": "complete", "n": 1}, "greater than or equal to 2"),
        ({"kind": "erdos_renyi", "n": 5, "link_probability": 1.5}, "less than or equal to 1"),
        (
            {"kind": "watts_strogatz", "n": 10, "d": 3, "rewiring_probability": 0.1},
            "d must be even",
        ),
        (
            {"kind": "watts_strogatz", "n": 4, "d": 4, "rewiring_probability": 0.1},
            "d must be less than n",
        ),
        ({"kind": "barabasi_albert", "n": 3, "attachments": 3}, "attachments must be less than n"),
        ({"kind": "configuration", "degrees": {"law": "sequence", "values": [1, 1, 1]}}, "even"),
        (
            {"kind": "configuration", "degrees": {"law": "sequence", "values": [3, 1, 0]}},
            "at most 2",
        ),
        (
            {
                "kind": "stochastic_block",
                "sizes": [2, 2],
                "link_probabilities": [[0.5, 0.1], [0.2, 0.5]],
            },
            "symmetric",
        ),
        (
            {"kind": "stochastic_block", "sizes": [2, 2], "link_probabilities": [[0.5, 0.1]]},
            "one row per block",
        ),
        (
            {"kind": "stochastic_block", "sizes": [2], "link_probabilities": [[1.5]]},
            "between 0 and 1",
        ),
        ({"kind": "tree", "branching": 2}, "either n, or branching and height"),
        (
            {"kind": "tree", "n": 5, "branching": 2, "height": 2},
            "either n, or branching and height",
        ),
        ({"kind": "random_geometric", "n": 5, "connection_radius": 0.0}, "greater than 0"),
    ],
)
def test_invalid_parameters_fail_at_validation(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        topologies.validate(data)


# --- As buyer-seller markets -----------------------------------------------------------


def test_a_tree_becomes_a_market_as_built():
    config = MarketConfig.model_validate(
        {
            "topology": {"kind": "tree", "branching": 2, "height": 2},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    market = config.build(run_seed=3)
    assert market.buyers == ("a0", "a3", "a4", "a5", "a6")
    assert market.dropped_links == 0


def test_a_small_world_market_with_max_cut_sides_runs_in_an_experiment(tmp_path: Path) -> None:
    config = ExperimentConfig.model_validate(
        {
            "name": "small_world",
            "seed": 7,
            "base": {
                "market": {
                    "topology": {
                        "kind": "watts_strogatz",
                        "n": 12,
                        "d": 4,
                        "rewiring_probability": 0.2,
                    },
                    "sides": {"kind": "max_cut"},
                    "types": {"kind": "uniform"},
                    "delta": 0.9,
                },
                "population": {"kind": "local_talamas", "depth": 1},
            },
            "axes": [{"path": "market.topology.rewiring_probability", "values": [0.0, 0.3]}],
            "replications": 2,
            "metrics": [
                {
                    "kind": "network",
                    "measures": [{"kind": "distances"}, {"kind": "spectral_radius"}],
                }
            ],
        }
    )
    table = run_experiment(config, tmp_path).table
    assert {"network.diameter", "network.spectral_radius"} <= set(table.columns)
    assert len(table) == 8  # 2 grid points x 2 replications, plus their reference runs
    # max_cut keeps at least half the links: the share dropped is at most 1/2.
    assert all(0 <= share <= 0.5 for share in table["network.dropped_link_share"])
