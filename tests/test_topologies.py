"""Topologies, built through market configurations."""

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import chi2

from barnet import HypercubeTopology, LatticeTopology
from barnet.market import BuyerSellerMarket
from barnet.market_config import MarketConfig
from tests.stats import Z_FALSE_FAILURE_1E6 as Z


def _build(topology: dict[str, Any], buyers: list[str], sellers: list[str]) -> BuyerSellerMarket:
    types = {"kind": "explicit", "v": dict.fromkeys(buyers, 1.0), "c": dict.fromkeys(sellers, 0.0)}
    config = MarketConfig.model_validate({"topology": topology, "types": types, "delta": 0.9})
    return config.build(run_seed=0)


def test_path_alternates_buyers_and_sellers_starting_with_a_buyer():
    market = _build({"kind": "path", "n": 5}, ["b0", "b1", "b2"], ["s0", "s1"])
    assert market.buyers == ("b0", "b1", "b2")
    assert market.sellers == ("s0", "s1")
    assert market.links == (("b0", "s0"), ("b1", "s0"), ("b1", "s1"), ("b2", "s1"))


def test_path_of_even_length_ends_with_a_seller():
    market = _build({"kind": "path", "n": 4}, ["b0", "b1"], ["s0", "s1"])
    assert market.links == (("b0", "s0"), ("b1", "s0"), ("b1", "s1"))


def test_star_with_a_buyer_center_links_it_to_every_seller():
    market = _build({"kind": "star", "center": "buyer", "leaves": 3}, ["b0"], ["s0", "s1", "s2"])
    assert market.links == (("b0", "s0"), ("b0", "s1"), ("b0", "s2"))


def test_star_with_a_seller_center_links_it_to_every_buyer():
    market = _build({"kind": "star", "center": "seller", "leaves": 2}, ["b0", "b1"], ["s0"])
    assert market.links == (("b0", "s0"), ("b1", "s0"))


def test_complete_bipartite_links_every_buyer_to_every_seller():
    market = _build(
        {"kind": "complete_bipartite", "n_b": 2, "n_s": 3}, ["b0", "b1"], ["s0", "s1", "s2"]
    )
    assert len(market.links) == 6
    assert all(market.neighbors(b) == ("s0", "s1", "s2") for b in market.buyers)


@pytest.mark.parametrize(
    ("topology", "field"),
    [
        ({"kind": "path", "n": 1}, "n"),
        ({"kind": "star", "center": "buyer", "leaves": 0}, "leaves"),
        ({"kind": "star", "center": "broker", "leaves": 2}, "center"),
        ({"kind": "complete_bipartite", "n_b": 0, "n_s": 2}, "n_b"),
        ({"kind": "cycle", "m": 1}, "m"),
        ({"kind": "random_regular", "m": 0, "d": 1}, "m"),
        ({"kind": "random_regular", "m": 3, "d": 0}, "d"),
    ],
)
def test_invalid_sizes_are_rejected_naming_the_field(topology: dict[str, Any], field: str):
    with pytest.raises(ValidationError, match=rf"topology\.{field}\n"):
        MarketConfig.model_validate(
            {"topology": topology, "types": {"kind": "explicit", "v": {}, "c": {}}, "delta": 0.9}
        )


def _names(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


def test_a_cycle_links_each_buyer_to_two_consecutive_sellers():
    market = _build({"kind": "cycle", "m": 3}, _names("b", 3), _names("s", 3))
    assert set(market.links) == {
        ("b0", "s0"),
        ("b0", "s1"),
        ("b1", "s1"),
        ("b1", "s2"),
        ("b2", "s2"),
        ("b2", "s0"),
    }
    assert all(len(market.neighbors(i)) == 2 for i in market.agents)


def _regular(m: int, d: int, seed: int) -> BuyerSellerMarket:
    topology = {"kind": "random_regular", "m": m, "d": d}
    types = {"kind": "uniform"}
    return MarketConfig.model_validate({"topology": topology, "types": types, "delta": 0.9}).build(
        seed
    )


# (5, 3) and (6, 4) are drawn through their complements, of degree 2.
@pytest.mark.parametrize(("m", "d"), [(1, 1), (4, 2), (6, 3), (10, 4), (5, 3), (6, 4), (5, 5)])
def test_a_random_regular_network_gives_every_agent_degree_d(m: int, d: int):
    for seed in range(20):
        market = _regular(m, d, seed)
        assert (len(market.buyers), len(market.sellers)) == (m, m)
        assert all(len(market.neighbors(i)) == d for i in market.agents)
        assert len(set(market.links)) == len(market.links) == m * d


def test_random_regular_draws_are_uniform_over_the_graphs():
    # m = 2, d = 1: the two perfect matchings {b0-s0, b1-s1} and {b0-s1, b1-s0}. Over
    # N = 2000 seeds the first one's count is Binomial(N, 1/2): within
    # z sqrt(N / 4) = 4.892 * 22.4 = 109 of 1000 except with probability 1e-6.
    first = sum(
        1
        for seed in range(2000)
        if set(_regular(2, 1, seed).links) == {("b0", "s0"), ("b1", "s1")}
    )
    assert abs(first - 1000) <= Z * (2000 / 4) ** 0.5


def test_random_regular_draws_with_rejection_are_uniform():
    # m = 4, d = 2: there are 90 2-regular bipartite graphs on 4 + 4 agents (4 x 4 0-1
    # matrices with line sums 2), and the pairing model rejects draws with repeated
    # links. Over N = 9000 seeds each graph is expected 100 times; Pearson's statistic
    # has 89 degrees of freedom, so it exceeds chi2(1 - 1e-6; 89) only with probability
    # 1e-6 if the draws are uniform.
    counts: dict[tuple[tuple[str, str], ...], int] = {}
    for seed in range(9000):
        links = tuple(sorted(_regular(4, 2, seed).links))
        counts[links] = counts.get(links, 0) + 1
    assert len(counts) == 90
    statistic = sum((count - 100) ** 2 / 100 for count in counts.values())
    assert statistic <= chi2.ppf(1 - 1e-6, 89)


def test_random_regular_needs_d_at_most_m():
    with pytest.raises(ValidationError, match="d must not exceed m"):
        MarketConfig.model_validate(
            {
                "topology": {"kind": "random_regular", "m": 2, "d": 3},
                "types": {"kind": "uniform"},
                "delta": 0.9,
            }
        )


def test_a_hopeless_regular_draw_is_an_error():
    # m = 20, d = 10: a draw is simple with probability about exp(-81/2), so all 10,000
    # attempts fail (the complement is drawn only above m/2).
    with pytest.raises(ValueError, match="no simple 10-regular graph"):
        _regular(20, 10, 0)


# --- role-free families: lattices and hypercubes ---------------


def test_a_lattice_links_neighboring_points_row_major():
    grid = LatticeTopology(dimensions=(3, 4)).build(np.random.default_rng(0))
    assert grid.agents == tuple(f"a{k}" for k in range(12))
    assert len(grid.links) == 3 * 3 + 4 * 2
    # a5 is at (1, 1): neighbors (0, 1), (2, 1), (1, 0), (1, 2).
    assert grid.neighbors("a5") == ("a1", "a4", "a6", "a9")


def test_a_periodic_lattice_wraps_around():
    torus = LatticeTopology(dimensions=(3, 4), periodic=True).build(np.random.default_rng(0))
    assert len(torus.links) == 2 * 12
    assert all(len(torus.neighbors(a)) == 4 for a in torus.agents)
    assert "a3" in torus.neighbors("a0")  # (0, 0) and (0, 3)


def test_a_one_dimensional_lattice_is_a_path():
    line = LatticeTopology(dimensions=(4,)).build(np.random.default_rng(0))
    assert line.links == (("a0", "a1"), ("a1", "a2"), ("a2", "a3"))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"dimensions": []}, "at least 1"),
        ({"dimensions": [1, 3]}, "at least 2 points"),
        ({"dimensions": [2, 3], "periodic": True}, "at least 3 points"),
    ],
)
def test_a_lattice_needs_enough_points(fields: dict[str, Any], message: str):
    with pytest.raises(ValidationError, match=message):
        LatticeTopology.model_validate(fields)


@pytest.mark.parametrize("d", [1, 2, 3, 5])
def test_a_hypercube_has_degree_d_everywhere(d: int):
    cube = HypercubeTopology(d=d).build(np.random.default_rng(0))
    assert cube.n == 2**d
    assert len(cube.links) == d * 2 ** (d - 1)
    assert all(len(cube.neighbors(a)) == d for a in cube.agents)
    assert cube.neighbors("a0") == tuple(sorted(f"a{1 << bit}" for bit in range(d)))


def test_a_hypercube_dimension_is_bounded():
    with pytest.raises(ValidationError):
        HypercubeTopology(d=17)
