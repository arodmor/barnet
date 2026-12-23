"""Two-sided network families: every link joins a buyer and a seller (network lens, 05)."""

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from barnet import BipartiteNetwork
from barnet.market_config import MarketConfig
from barnet.registries import topologies
from barnet.testing import check_topology
from tests.stats import Z_FALSE_FAILURE_1E6 as Z


def _build(data: dict[str, Any], seed: int = 0) -> BipartiteNetwork:
    network = topologies.validate(data).build(np.random.default_rng(seed))
    assert isinstance(network, BipartiteNetwork)
    return network


def _degree(network: BipartiteNetwork, agent: str) -> int:
    return len(network.neighbors(agent))


FAMILIES: dict[str, dict[str, Any]] = {
    "small_world": {"kind": "bipartite_small_world", "m": 8, "d": 3, "rewiring_probability": 0.3},
    "configuration_sequence": {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "sequence", "values": [2, 2, 1]},
        "seller_degrees": {"law": "sequence", "values": [1, 1, 3]},
    },
    "configuration_poisson": {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "poisson", "n": 10, "mean": 2.0},
        "seller_degrees": {"law": "power_law", "n": 8, "gamma": 2.5, "min_degree": 1},
    },
    "block": {
        "kind": "bipartite_block",
        "buyer_sizes": [3, 2],
        "seller_sizes": [2, 4],
        "link_probabilities": [[0.9, 0.1], [0.2, 0.7]],
    },
    "geometric": {"kind": "bipartite_geometric", "n_b": 6, "n_s": 7, "connection_radius": 0.4},
    "geometric_torus": {
        "kind": "bipartite_geometric",
        "n_b": 6,
        "n_s": 7,
        "connection_radius": 0.3,
        "periodic": True,
    },
}


@pytest.mark.parametrize("data", FAMILIES.values(), ids=FAMILIES.keys())
def test_every_family_meets_the_topology_contract(data: dict[str, Any]) -> None:
    check_topology(topologies.validate(data))


@pytest.mark.parametrize("data", FAMILIES.values(), ids=FAMILIES.keys())
def test_every_family_becomes_a_market_as_built(data: dict[str, Any]) -> None:
    config = MarketConfig.model_validate(
        {"topology": data, "types": {"kind": "uniform"}, "delta": 0.9}
    )
    market = config.build(run_seed=1)
    assert market.dropped_links == 0
    assert market.buyers[0] == "b0"


# --- Small world ----------------------------------------------------------------------


def _ring(m: int, d: int) -> set[tuple[str, str]]:
    return {(f"b{i}", f"s{(i + t) % m}") for i in range(m) for t in range(d)}


def test_small_world_with_p_zero_is_the_ring_lattice():
    network = _build(
        {"kind": "bipartite_small_world", "m": 7, "d": 3, "rewiring_probability": 0.0}
    )
    assert set(network.links) == _ring(7, 3)
    assert network.buyers == tuple(f"b{i}" for i in range(7))
    assert network.sellers == tuple(f"s{i}" for i in range(7))


def test_small_world_with_d_one_and_p_zero_is_a_perfect_matching():
    network = _build(
        {"kind": "bipartite_small_world", "m": 4, "d": 1, "rewiring_probability": 0.0}
    )
    assert network.links == (("b0", "s0"), ("b1", "s1"), ("b2", "s2"), ("b3", "s3"))


def test_small_world_rewiring_keeps_buyer_degrees_and_moves_a_share_p():
    # Each buyer keeps d links (a rewired link moves its seller end). Each of the m d
    # lattice links is rewired with probability p, never back onto a seller the buyer
    # already has; it can land on one of the buyer's d lattice sellers whose link was
    # rewired earlier (probability at most d / m per rewiring). So the number of lattice
    # links kept, over S seeds, is within Z sd of trials (1 - p), up to that small excess.
    m, d, p, seeds = 30, 3, 0.4, 100
    ring = _ring(m, d)
    kept = 0
    for seed in range(seeds):
        network = _build(
            {"kind": "bipartite_small_world", "m": m, "d": d, "rewiring_probability": p}, seed
        )
        assert all(_degree(network, b) == d for b in network.buyers)
        kept += len(set(network.links) & ring)
    trials = seeds * m * d
    excess = trials * p * d / m
    assert -Z * math.sqrt(trials * p * (1 - p)) <= kept - trials * (1 - p)
    assert kept - trials * (1 - p) <= Z * math.sqrt(trials * p * (1 - p)) + excess


def test_small_world_with_d_equal_m_is_complete_whatever_p():
    network = _build(
        {"kind": "bipartite_small_world", "m": 4, "d": 4, "rewiring_probability": 1.0}
    )
    assert len(network.links) == 16


# --- Configuration --------------------------------------------------------------------


def test_bipartite_configuration_realizes_or_erases_a_sequence():
    buyers, sellers = [2, 2, 1, 3], [2, 2, 2, 2]
    for seed in range(30):
        network = _build(
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "sequence", "values": buyers},
                "seller_degrees": {"law": "sequence", "values": sellers},
            },
            seed,
        )
        got_b = [_degree(network, f"b{i}") for i in range(4)]
        got_s = [_degree(network, f"s{j}") for j in range(4)]
        assert all(g <= w for g, w in zip(got_b, buyers, strict=True))
        assert all(g <= w for g, w in zip(got_s, sellers, strict=True))
        # Erasing a repeated link takes one from a buyer and one from a seller.
        assert sum(buyers) - sum(got_b) == sum(sellers) - sum(got_s)


def test_bipartite_configuration_drawn_degrees_have_equal_totals_and_the_mean():
    # Buyer degrees are Poisson(2) clipped to [0, n_s], then both sides are moved to a
    # common total. Over S seeds the buyer mean degree stays within Z sd of 2 plus the
    # adjustment, which moves at most |total_b - total_s| ends, here of order sqrt(n).
    seeds, n_b, n_s, mean = 60, 40, 40, 2.0
    total = 0
    for seed in range(seeds):
        network = _build(
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "poisson", "n": n_b, "mean": mean},
                "seller_degrees": {"law": "poisson", "n": n_s, "mean": mean},
            },
            seed,
        )
        assert network.n == n_b + n_s
        total += len(network.links)
    observed = total / (seeds * n_b)
    # Erased repeats: about mean^2 / 2 per network; the move adds noise of order
    # sqrt(2 n mean) / n per agent, averaged over seeds.
    slack = Z * math.sqrt(2 * mean / (seeds * n_b)) + (mean**2 / 2 + 1) / n_b
    assert abs(observed - mean) <= slack


# --- Block model ----------------------------------------------------------------------


def test_bipartite_block_link_counts_follow_the_matrix():
    # Buyer group 0 (5 buyers) x seller group 1 (6 sellers): 30 pairs at 0.3; buyer
    # group 1 x seller group 0: 4 x 3 = 12 pairs at 0. Summed over S seeds, binomial.
    data = {
        "kind": "bipartite_block",
        "buyer_sizes": [5, 4],
        "seller_sizes": [3, 6],
        "link_probabilities": [[1.0, 0.3], [0.0, 0.5]],
    }
    seeds, hits = 100, 0
    for seed in range(seeds):
        network = _build(data, seed)
        assert network.groups["buyer_block1"] == ("b5", "b6", "b7", "b8")
        assert network.groups["seller_block0"] == ("s0", "s1", "s2")
        group_b = {b: 0 if b in network.groups["buyer_block0"] else 1 for b in network.buyers}
        group_s = {s: 0 if s in network.groups["seller_block0"] else 1 for s in network.sellers}
        pairs = [(group_b[b], group_s[s]) for b, s in network.links]
        assert pairs.count((0, 0)) == 15
        assert pairs.count((1, 0)) == 0
        hits += pairs.count((0, 1))
    assert abs(hits - seeds * 30 * 0.3) <= Z * math.sqrt(seeds * 30 * 0.3 * 0.7)


# --- Geometric ------------------------------------------------------------------------


def test_bipartite_geometric_on_the_torus_links_pairs_with_probability_pi_r_squared():
    # On the torus each buyer-seller pair is linked with probability pi r^2. The count is
    # a sum of dependent indicators (shared positions), so we allow a generous 10%.
    n_b, n_s, r, seeds = 30, 40, 0.15, 50
    data = {
        "kind": "bipartite_geometric",
        "n_b": n_b,
        "n_s": n_s,
        "connection_radius": r,
        "periodic": True,
    }
    total = sum(len(_build(data, seed).links) for seed in range(seeds))
    expected = seeds * n_b * n_s * math.pi * r**2
    assert abs(total - expected) <= 0.1 * expected


# --- Validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {"kind": "bipartite_small_world", "m": 3, "d": 4, "rewiring_probability": 0.1},
            "d must be at most m",
        ),
        (
            {"kind": "bipartite_small_world", "m": 3, "d": 0, "rewiring_probability": 0.1},
            "greater than or equal",
        ),
        (
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "sequence", "values": [2, 1]},
                "seller_degrees": {"law": "sequence", "values": [1, 1]},
            },
            "equal totals",
        ),
        (
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "sequence", "values": [3]},
                "seller_degrees": {"law": "sequence", "values": [1, 2]},
            },
            "at most 2",
        ),
        (
            {
                "kind": "bipartite_block",
                "buyer_sizes": [2],
                "seller_sizes": [2, 2],
                "link_probabilities": [[0.5]],
            },
            "one row per buyer group",
        ),
        (
            {"kind": "bipartite_geometric", "n_b": 2, "n_s": 2, "connection_radius": -1.0},
            "greater than 0",
        ),
        (
            # Two buyers, each with at least 3 of the 3 sellers: total 6; the sellers' 2.
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "power_law", "n": 2, "gamma": 2, "min_degree": 3},
                "seller_degrees": {"law": "sequence", "values": [1, 1, 0]},
            },
            "cannot reach the seller sequence's total",
        ),
        (
            {
                "kind": "bipartite_configuration",
                # Total 3; two sellers with at least 3 of the 3 buyers need 6.
                "buyer_degrees": {"law": "sequence", "values": [1, 1, 1]},
                "seller_degrees": {"law": "power_law", "n": 2, "gamma": 2, "min_degree": 3},
            },
            "cannot reach the buyer sequence's total",
        ),
        (
            # Ten buyers with at least 3 sellers each: at least 30 ends; three sellers
            # with at most 2 buyers each: at most 6.
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "power_law", "n": 10, "gamma": 2, "min_degree": 3},
                "seller_degrees": {
                    "law": "power_law",
                    "n": 3,
                    "gamma": 2,
                    "min_degree": 1,
                    "max_degree": 2,
                },
            },
            "no common total",
        ),
        (
            {
                "kind": "bipartite_configuration",
                "buyer_degrees": {
                    "law": "power_law",
                    "n": 2,
                    "gamma": 2,
                    "min_degree": 2,
                    "max_degree": 1,
                },
                "seller_degrees": {"law": "sequence", "values": [1, 1]},
            },
            "max_degree must be at least min_degree",
        ),
    ],
)
def test_invalid_parameters_fail_at_validation(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        topologies.validate(data)
