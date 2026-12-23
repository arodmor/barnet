"""The links an erased configuration model drops: counted builds and their share."""

import math
import statistics
from typing import Any

import numpy as np
import pytest

from barnet import CountedNetwork
from barnet.market_config import MarketConfig
from barnet.metrics import Outcome
from barnet.registries import metrics, topologies
from barnet.run_config import RunConfig
from tests.stats import Z_FALSE_FAILURE_1E6 as Z

SEEDS = range(40)

#: Two buyers and two sellers of degree 2: four pairs, at most four distinct links, and
#: a repeat whenever a buyer's two ends meet the same seller.
REPEATING: dict[str, Any] = {
    "kind": "bipartite_configuration",
    "buyer_degrees": {"law": "sequence", "values": [2, 2]},
    "seller_degrees": {"law": "sequence", "values": [2, 2]},
}
#: Three agents of degree 2: three pairs, which erasure often cuts.
TRIANGLE_DEGREES: dict[str, Any] = {
    "kind": "configuration",
    "degrees": {"law": "sequence", "values": [2, 2, 2]},
}


def _counted(data: dict[str, Any], seed: int) -> CountedNetwork:
    return topologies.validate(data).build_counted(np.random.default_rng(seed))


def test_a_two_sided_configuration_counts_the_repeated_pairs_it_erases():
    counts: list[int] = []
    for seed in SEEDS:
        counted = _counted(REPEATING, seed)
        assert counted.erased == 4 - len(counted.network.links)
        counts.append(counted.erased)
    assert 0 in counts
    assert max(counts) > 0


def test_a_configuration_counts_self_pairs_and_repeats():
    counts: list[int] = []
    for seed in SEEDS:
        counted = _counted(TRIANGLE_DEGREES, seed)
        assert counted.erased == 3 - len(counted.network.links)
        counts.append(counted.erased)
    assert 0 in counts
    assert max(counts) > 0


def test_build_and_build_counted_give_the_same_network():
    for data in (REPEATING, TRIANGLE_DEGREES):
        topology = topologies.validate(data)
        for seed in range(5):
            counted = topology.build_counted(np.random.default_rng(seed))
            assert topology.build(np.random.default_rng(seed)) == counted.network


def _expected_distinct_pairs(buyers: list[int], sellers: list[int]) -> float:
    """The expected number of distinct pairs in a uniform pairing of buyer and seller ends.

    Buyer i's ends meet seller j's in a hypergeometric number: of the total ends L, j
    has s_j, and i's b_i ends are a uniform draw of them without replacement. So the
    pair is linked unless all b_i ends miss j's: probability C(L - s_j, b_i) / C(L, b_i).
    """
    total = sum(buyers)
    return math.fsum(
        1 - math.comb(total - s, b) / math.comb(total, b) for b in buyers for s in sellers
    )


def test_the_mean_erased_count_matches_its_exact_expectation():
    buyers = [1, 2, 3, 3, 4, 5, 6, 2, 2, 2]
    sellers = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
    data = {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "sequence", "values": buyers},
        "seller_degrees": {"law": "sequence", "values": sellers},
    }
    expected = sum(buyers) - _expected_distinct_pairs(buyers, sellers)
    counts = [_counted(data, seed).erased for seed in range(2000)]
    mean = statistics.fmean(counts)
    standard_error = statistics.stdev(counts) / math.sqrt(len(counts))
    # The mean of 2000 independent draws is approximately normal around the expectation.
    assert abs(mean - expected) <= Z * standard_error


def test_the_documented_erased_count_at_fifteen_per_side():
    # bipartite_configuration's docstring: Poisson(3) degrees on 15 + 15 agents erase
    # 4.27 pairs on average (20,000 draws, standard error 0.015). The mean of 2,000 more
    # draws is approximately normal around the expectation; the documented value's own
    # standard error adds to the test's.
    data = {
        "kind": "bipartite_configuration",
        "buyer_degrees": {"law": "poisson", "n": 15, "mean": 3},
        "seller_degrees": {"law": "poisson", "n": 15, "mean": 3},
    }
    documented, documented_error = 4.27, 0.015
    counts = [_counted(data, seed).erased for seed in range(20_000, 22_000)]
    standard_error = statistics.stdev(counts) / math.sqrt(len(counts))
    spread = Z * math.hypot(standard_error, documented_error)
    assert abs(statistics.fmean(counts) - documented) <= spread


def test_the_same_seed_records_the_same_erased_share():
    metric = metrics.validate({"kind": "network", "measures": []})
    run = _run(
        {
            "kind": "bipartite_configuration",
            "buyer_degrees": {"law": "poisson", "n": 15, "mean": 3},
            "seller_degrees": {"law": "poisson", "n": 15, "mean": 3},
        }
    )
    shares = [
        metric.values(o, o)["network.erased_link_share"]
        for o in (Outcome.of_run(run, run_seed=5) for _ in range(2))
    ]
    assert shares[0] is not None
    assert shares[0] == shares[1]


def test_families_that_never_erase_count_zero():
    for data in (
        {"kind": "cycle", "m": 4},
        {"kind": "erdos_renyi", "n": 12, "link_probability": 0.3},
        {"kind": "bipartite_small_world", "m": 8, "d": 2, "rewiring_probability": 0.5},
    ):
        assert _counted(data, 3).erased == 0


@pytest.mark.parametrize(
    "transform",
    [
        {"kind": "rewired", "swaps": 20},
        {
            "kind": "targeted",
            "measure": {"kind": "size"},
            "column": "n",
            "target": 4,
            "tolerance": 0.5,
        },
        {"kind": "connected", "mode": "largest_component"},
    ],
    ids=["rewired", "targeted", "largest_component"],
)
def test_transforms_keep_their_base_draws_count(transform: dict[str, Any]):
    for seed in range(10):
        base = _counted(REPEATING, seed)
        counted = _counted(transform | {"base": REPEATING}, seed)
        assert counted.erased == base.erased


def test_a_redrawn_network_keeps_the_count_of_the_draw_it_kept():
    data = {"kind": "connected", "mode": "redraw", "attempts": 50, "base": REPEATING}
    for seed in range(10):
        counted = _counted(data, seed)
        # Connected on 2 + 2 agents means all four links, so nothing was erased.
        assert len(counted.network.links) == 4
        assert counted.erased == 0


def _run(topology: dict[str, Any]) -> RunConfig:
    return RunConfig.model_validate(
        {
            "market": {"topology": topology, "types": {"kind": "uniform"}, "delta": 0.9},
            "population": {"kind": "local_talamas", "depth": 1},
        }
    )


def test_the_market_keeps_the_erased_count():
    for seed in SEEDS:
        market = MarketConfig.model_validate(_run(REPEATING).market.model_dump()).build(seed)
        assert market.erased_links == 4 - len(market.links)


def test_the_network_metric_records_the_erased_share():
    metric = metrics.validate({"kind": "network", "measures": []})
    assert metric.columns()[-1] == "network.erased_link_share"
    shares: list[object] = []
    for seed in range(10):
        outcome = Outcome.of_run(_run(REPEATING), run_seed=seed)
        share = metric.values(outcome, outcome)["network.erased_link_share"]
        assert share == outcome.market.erased_links / 4
        shares.append(share)
    assert any(share for share in shares)


def test_the_erased_share_is_zero_for_a_family_that_never_erases():
    metric = metrics.validate({"kind": "network", "measures": []})
    outcome = Outcome.of_run(_run({"kind": "cycle", "m": 3}), run_seed=0)
    assert metric.values(outcome, outcome)["network.erased_link_share"] == 0


def test_a_negative_erased_count_is_refused():
    network = topologies.validate({"kind": "cycle", "m": 2}).build(np.random.default_rng(0))
    with pytest.raises(ValueError, match="erased"):
        CountedNetwork(network, -1)
