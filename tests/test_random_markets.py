"""Random bipartite topologies and uniform type draws, reproducible from the run seed."""

import math
from typing import Any

import pytest
from pydantic import ValidationError

from barnet.market_config import MarketConfig
from tests.stats import Z_FALSE_FAILURE_1E6


def _config(p: float = 0.1, n_b: int = 50, n_s: int = 40, **types: Any) -> MarketConfig:
    return MarketConfig.model_validate(
        {
            "topology": {
                "kind": "random_bipartite",
                "n_b": n_b,
                "n_s": n_s,
                "link_probability": p,
            },
            "types": {"kind": "uniform", **types},
            "delta": 0.9,
        }
    )


def test_same_seed_builds_the_same_market():
    assert _config().build(run_seed=7) == _config().build(run_seed=7)


def test_different_seeds_build_different_markets():
    first, second = _config().build(run_seed=7), _config().build(run_seed=8)
    assert first.links != second.links
    assert first.v != second.v


def test_link_count_matches_the_link_probability():
    # Links are independent Bernoulli(p) over n_b * n_s pairs: the count is binomial.
    # With 10**6 pairs the tolerance is 0.15% of the pairs, so a link probability off by
    # 0.005 (e.g. 0.105) fails; checked by hand on 2026-11-25.
    n_b, n_s, p = 1000, 1000, 0.1
    trials = n_b * n_s
    links = len(_config(p=p, n_b=n_b, n_s=n_s).build(run_seed=20261125).links)
    assert abs(links - trials * p) < Z_FALSE_FAILURE_1E6 * math.sqrt(trials * p * (1 - p))


def test_probability_zero_and_one_give_the_empty_and_complete_networks():
    assert _config(p=0.0).build(run_seed=1).links == ()
    assert len(_config(p=1.0).build(run_seed=1).links) == 50 * 40


def test_types_lie_within_their_bounds():
    market = _config(v_range=(0.5, 2.0), c_range=(0.0, 0.25)).build(run_seed=3)
    assert all(0.5 <= v <= 2.0 for v in market.v.values())
    assert all(0.0 <= c <= 0.25 for c in market.c.values())


def test_mean_value_matches_the_uniform_distribution():
    # The mean of n uniforms on [lo, hi] has standard deviation (hi - lo) / sqrt(12 n).
    # With n = 50,000 the tolerance is 0.0063, so a mean off by 0.01 (e.g. 0.51) fails;
    # checked by hand on 2026-11-25.
    n, lo, hi = 50_000, 0.0, 1.0
    market = _config(n_b=n, n_s=1, v_range=(lo, hi)).build(run_seed=20261125)
    mean = math.fsum(market.v.values()) / n
    assert abs(mean - (lo + hi) / 2) < Z_FALSE_FAILURE_1E6 * (hi - lo) / math.sqrt(12 * n)


def test_type_draws_do_not_depend_on_the_topology_randomness():
    sparse, dense = _config(p=0.1).build(run_seed=5), _config(p=0.9).build(run_seed=5)
    assert sparse.v == dense.v
    assert sparse.c == dense.c


@pytest.mark.parametrize(
    ("changes", "location"),
    [
        ({"p": 1.5}, r"topology\.link_probability\n"),
        ({"p": -0.1}, r"topology\.link_probability\n"),
        ({"v_range": (1.0, 0.5)}, r"v_range must be finite with low < high, got \(1\.0, 0\.5\)"),
        (
            {"c_range": (0.0, math.inf)},
            r"c_range must be finite with low < high, got \(0\.0, inf\)",
        ),
    ],
)
def test_invalid_probability_or_bounds_are_rejected(changes: dict[str, Any], location: str):
    p = changes.pop("p", 0.1)
    with pytest.raises(ValidationError, match=location):
        _config(p=p, **changes)
