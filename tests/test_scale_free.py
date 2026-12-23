"""Bipartite scale-free topology: configuration model with power-law degrees."""

import math
from collections import Counter
from typing import Any

import pytest
from pydantic import ValidationError

from barnet.market import BuyerSellerMarket
from barnet.market_config import MarketConfig
from tests.stats import Z_FALSE_FAILURE_1E6


def _config(
    n_b: int = 300, n_s: int = 300, gamma: float = 2.5, min_degree: int = 1
) -> MarketConfig:
    return MarketConfig.model_validate(
        {
            "topology": {
                "kind": "scale_free",
                "n_b": n_b,
                "n_s": n_s,
                "gamma": gamma,
                "min_degree": min_degree,
            },
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )


def _degrees(market: BuyerSellerMarket, agents: tuple[str, ...]) -> list[int]:
    return [len(market.neighbors(a)) for a in agents]


def test_same_seed_builds_the_same_network():
    assert _config().build(run_seed=4).links == _config().build(run_seed=4).links


def test_every_agent_has_a_link_and_no_degree_exceeds_the_other_side():
    market = _config(n_b=200, n_s=150, min_degree=2).build(run_seed=11)
    assert min(_degrees(market, market.agents)) >= 1
    assert max(_degrees(market, market.buyers)) <= 150
    assert max(_degrees(market, market.sellers)) <= 200


def test_share_of_buyers_with_the_minimum_degree_follows_the_power_law():
    # With equal sides the sellers absorb the stub difference, so buyers' degrees are an
    # exact draw from P(d) proportional to d**-gamma on [min_degree, n_s] and the count at
    # the minimum degree is binomial. Collapsing repeated links moves a buyer of degree
    # d >= 2 to degree 1 only if all d stubs land on one seller; for d = 2 that has
    # probability sum_s k_s (k_s - 1) / (T (T - 1)) ~ 6.6e-3 at this seed, so the share
    # rises by at most ~1.7e-3, against a tolerance of 0.039. The test fails for
    # gamma = 2.2 and 3.0 (checked by hand on 2026-11-25).
    n_b = n_s = 3000
    gamma = 2.5
    normalizer = math.fsum(d**-gamma for d in range(1, n_s + 1))
    p_min = 1 / normalizer
    market = _config(n_b=n_b, n_s=n_s, gamma=gamma).build(run_seed=20261125)
    share = Counter(_degrees(market, market.buyers))[1] / n_b
    assert abs(share - p_min) < Z_FALSE_FAILURE_1E6 * math.sqrt(p_min * (1 - p_min) / n_b)


@pytest.mark.parametrize(
    ("changes", "location"),
    [
        ({"gamma": 1.0}, r"topology\.gamma\n"),
        ({"min_degree": 0}, r"topology\.min_degree\n"),
        ({"min_degree": 400}, r"min_degree must not exceed the size of either side"),
    ],
)
def test_invalid_exponent_or_minimum_degree_is_rejected(changes: dict[str, Any], location: str):
    with pytest.raises(ValidationError, match=location):
        _config(**changes)


@pytest.mark.parametrize(("n_b", "n_s"), [(5, 50), (50, 5), (1, 5)])
def test_unbalanced_sides_build_with_every_agent_linked(n_b: int, n_s: int):
    for seed in range(20):
        market = _config(n_b=n_b, n_s=n_s).build(run_seed=seed)
        assert min(_degrees(market, market.agents)) >= 1
