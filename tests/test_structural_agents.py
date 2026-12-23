"""Agents that depend on structure: by_measure types and DepthByMeasure."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import rankdata

from barnet import BipartiteNetwork, LocalTalamas
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.networks import measure_agents
from barnet.registries import topologies, type_assignments
from barnet.testing import check_population, check_type_assignment
from tests.stats import Z_FALSE_FAILURE_1E6

#: An upper bound on the finite-n bias of the copula's Spearman rho (probed, see below).
REORDERING_BIAS = 0.01


def _network(seed: int = 0, n: int = 60, p: float = 0.08) -> BipartiteNetwork:
    data = {"kind": "random_bipartite", "n_b": n, "n_s": n, "link_probability": p}
    network = topologies.validate(data).build(np.random.default_rng(seed))
    assert isinstance(network, BipartiteNetwork)
    return network


def _types(**fields: Any) -> Any:
    return type_assignments.validate(
        {"kind": "by_measure", "measure": {"kind": "eigenvector"}} | fields
    )


# --- by_measure types ------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_zero_correlation_reproduces_uniform_types_exactly(seed: int) -> None:
    network = _network(seed)
    ranges = {"v_range": (0.2, 1.4), "c_range": (0.0, 0.9)}
    uniform = type_assignments.validate({"kind": "uniform"} | ranges)
    expected = uniform.build(network, np.random.default_rng(seed))
    got = _types(**ranges).build(network, np.random.default_rng(seed))
    assert dict(got.v) == dict(expected.v)
    assert dict(got.c) == dict(expected.c)


def test_varying_r_reuses_the_same_draws():
    network = _network(1)
    base = _types().build(network, np.random.default_rng(3))
    for r in (-1.0, -0.4, 0.5, 1.0):
        types = _types(buyer_r=r, seller_r=-r).build(network, np.random.default_rng(3))
        assert sorted(types.v.values()) == sorted(base.v.values())
        assert sorted(types.c.values()) == sorted(base.c.values())


def test_full_correlation_orders_types_by_the_measure():
    network = _network(2)
    eigen = measure_agents(network, [_types().measure])["eigenvector"]
    types = _types(buyer_r=1.0, seller_r=-1.0).build(network, np.random.default_rng(0))
    buyers = sorted(network.buyers, key=lambda b: (eigen[b], types.v[b]))
    assert [types.v[b] for b in buyers] == sorted(types.v.values())
    sellers = sorted(network.sellers, key=lambda s: (eigen[s], -types.c[s]))
    assert [types.c[s] for s in sellers] == sorted(types.c.values(), reverse=True)


def _spearman(
    network: BipartiteNetwork, values: dict[str, float], agents: tuple[str, ...]
) -> float:
    """Return Spearman's rho of eigenvector centrality and ``values`` (average ranks)."""
    eigen = measure_agents(network, [_types().measure])["eigenvector"]
    measure = rankdata([float(eigen[a] or 0.0) for a in agents])
    ranked = rankdata([values[a] for a in agents])
    return float(np.corrcoef(measure, ranked)[0, 1])


@pytest.mark.parametrize("r", [-0.8, -0.3, 0.3, 0.8])
def test_the_rank_correlation_follows_r(r: float) -> None:
    # Under a Gaussian copula with correlation r, Spearman's rho is (6/pi) asin(r/2).
    # Each draw's Spearman has standard deviation at most 1/sqrt(n - 1) (its value under
    # independence; it is smaller under dependence), so the mean of `seeds` draws is
    # within Z * 1/sqrt(seeds (n - 1)) of its expectation with probability 1 - 1e-6.
    # The expectation is off (6/pi) asin(r/2) by the finite-n reordering: a probe of 400
    # draws at n = 60 put it under 0.004 for each r here; 0.01 is added for it.
    seeds, n = 40, 60
    expected = 6 / math.pi * math.asin(r / 2)
    draws: list[float] = []
    for seed in range(seeds):
        network = _network(seed, n)
        types = _types(buyer_r=r).build(network, np.random.default_rng(seed))
        draws.append(_spearman(network, dict(types.v), network.buyers))
    tolerance = Z_FALSE_FAILURE_1E6 / math.sqrt(seeds * (n - 1)) + REORDERING_BIAS
    assert abs(float(np.mean(draws)) - expected) <= tolerance


def test_types_stay_continuous_and_in_range():
    network = _network(4)
    types = _types(buyer_r=0.9, seller_r=0.9, v_range=(1.0, 2.0)).build(
        network, np.random.default_rng(1)
    )
    assert len(set(types.v.values())) == len(network.buyers)
    assert all(1.0 <= v < 2.0 for v in types.v.values())
    assert all(0.0 <= c < 1.0 for c in types.c.values())


def test_by_measure_types_meet_the_contract():
    check_type_assignment(_types(buyer_r=0.5, seller_r=-0.5))


@pytest.mark.parametrize("r", [-1.5, 1.01])
def test_correlations_lie_in_minus_one_to_one(r: float) -> None:
    with pytest.raises(ValidationError, match="1"):
        _types(buyer_r=r)


def test_an_undefined_measure_fails_clearly():
    network = _network(0, 10, 0.05)  # sparse: disconnected, so eccentricity is undefined
    types = type_assignments.validate(
        {"kind": "by_measure", "measure": {"kind": "eccentricity"}, "buyer_r": 0.5}
    )
    with pytest.raises(ValueError, match="undefined for agent"):
        types.build(network, np.random.default_rng(0))


# --- DepthByMeasure --------------------------------------------------------------------


def _population(depth: dict[str, Any]) -> LocalTalamas:
    return LocalTalamas.model_validate({"kind": "local_talamas", "depth": depth})


def _market(seed: int = 0) -> Any:
    from barnet import MarketConfig  # noqa: PLC0415  reason: kept beside its only use

    config = MarketConfig.model_validate(
        {
            "topology": {
                "kind": "bipartite_configuration",
                "buyer_degrees": {"law": "sequence", "values": [1, 1, 2, 2, 2, 3, 3, 4]},
                "seller_degrees": {"law": "sequence", "values": [4, 4, 5, 5]},
            },
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    return config.build(seed)


def test_depths_follow_the_quantile_bins():
    market = _market()
    population = _population(
        {"measure": {"kind": "degree"}, "bins": {"cuts": [0.5], "depths": [1, 3]}}
    )
    depths = population.depths(market)
    degree = {a: len(market.neighbors(a)) for a in market.agents}
    ordered = sorted(degree.values())
    for agent, d in depths.items():
        below = sum(1 for x in ordered if x < degree[agent]) / len(ordered)
        assert d == (3 if below >= 0.5 else 1)
    # Equal measures, equal depths.
    for a in market.agents:
        for b in market.agents:
            if degree[a] == degree[b]:
                assert depths[a] == depths[b]


def test_depths_per_side_use_each_sides_quantiles():
    market = _market()
    population = _population(
        {
            "measure": {"kind": "degree"},
            "buyers": {"cuts": [0.5], "depths": [1, 2]},
            "sellers": {"cuts": [], "depths": [None]},
        }
    )
    depths = population.depths(market)
    assert all(depths[s] is None for s in market.sellers)
    buyer_degree = {b: len(market.neighbors(b)) for b in market.buyers}
    low = [b for b in market.buyers if depths[b] == 1]
    high = [b for b in market.buyers if depths[b] == 2]
    assert low
    assert high
    assert max(buyer_degree[b] for b in low) < min(buyer_degree[b] for b in high)


@pytest.mark.parametrize(
    ("depth", "message"),
    [
        ({"bins": {"cuts": [0.5], "depths": [1]}}, "one depth more than cuts"),
        ({"bins": {"cuts": [0.6, 0.4], "depths": [1, 2, 3]}}, "increasing"),
        ({"bins": {"cuts": [1.0], "depths": [1, 2]}}, "between 0 and 1"),
        ({"buyers": {"cuts": [], "depths": [1]}}, "bins, or both buyers and sellers"),
        ({}, "bins, or both buyers and sellers"),
    ],
)
def test_depth_by_measure_validation(depth: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _population({"measure": {"kind": "degree"}} | depth)


def test_a_population_with_depth_by_measure_meets_the_contract():
    check_population(
        _population({"measure": {"kind": "degree"}, "bins": {"cuts": [0.5], "depths": [1, 2]}})
    )


def test_sellers_with_higher_degree_and_depth_run_from_a_configuration_file(tmp_path: Path):
    config = {
        "name": "deep-sellers",
        "seed": 2,
        "base": {
            "market": {
                "topology": {
                    "kind": "bipartite_configuration",
                    "buyer_degrees": {"law": "sequence", "values": [2, 2, 2, 2, 2, 2]},
                    "seller_degrees": {"law": "sequence", "values": [4, 4, 4]},
                },
                "types": {
                    "kind": "by_measure",
                    "measure": {"kind": "degree"},
                    "seller_r": -0.5,
                },
                "delta": 0.9,
            },
            "population": {
                "kind": "local_talamas",
                "depth": {
                    "measure": {"kind": "degree"},
                    "bins": {"cuts": [0.6], "depths": [1, 2]},
                },
            },
        },
        "replications": 2,
        "metrics": [{"kind": "rates"}],
        "agents": {"measures": [{"kind": "degree"}]},
    }
    path = tmp_path / "deep-sellers.json"
    path.write_text(json.dumps(config))
    results = run_experiment(
        ExperimentConfig.model_validate_json(path.read_text()), tmp_path / "store"
    )
    agents = results.agents[~results.agents["reference"]]
    degree = agents.groupby("group")["degree"]
    assert int(degree.min()["seller"]) > int(degree.max()["buyer"])
    assert (agents.loc[agents["group"] == "seller", "depth"] == 2).all()
    assert (agents.loc[agents["group"] == "buyer", "depth"] == 1).all()
