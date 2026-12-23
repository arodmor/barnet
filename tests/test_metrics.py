"""Metrics on outcomes: rates, prices, welfare, surplus, and the submarket decomposition."""

from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.agents import ExplicitStrategies, FullyRational, LocalTalamas
from barnet.evaluator import evaluate_market
from barnet.examples import talamas_w
from barnet.market import BuyerSellerMarket
from barnet.metrics import (
    Outcome,
    agent_surplus,
    decompose,
    dispersion_gap,
    gap_decomposition,
    limit_submarkets,
    price_mean,
    price_variance,
    rates,
    trade_network,
    welfare,
)
from barnet.run_config import RunConfig
from barnet.simulator import EventLog, PeriodEnd, simulate
from tests.approx import assert_close
from tests.markets import hand_market, random_market

F = Fraction
# Prices in Market W are near 50 and carry Algorithm A's rounding (a few ulps of 50),
# and the metrics add five terms: well under 1e-12.
TOL = 1e-12
W = talamas_w(delta=0.98).build(run_seed=0)


def _known(value: float | None) -> float:
    assert value is not None
    return value


def _outcome(market: BuyerSellerMarket, population: Any) -> Outcome:
    return Outcome.of_evaluation(market, evaluate_market(market, population))


def test_the_single_pair_metrics_match_the_hand_calculation():
    # Each proposes with weight 1/2 at the other's cutoff (9/20, 11/20): mean 1/2,
    # variance 1/400; every period a trade of surplus 1; each agent gains 1/2 per period.
    pair = hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),))
    outcome = _outcome(pair, FullyRational())
    assert (rates(outcome).trade, rates(outcome).rejection, rates(outcome).idle) == (1, 0, 0)
    assert_close(_known(price_mean(outcome)), 1 / 2, 1e-15)
    assert_close(_known(price_variance(outcome)), 1 / 400, 1e-15)
    assert_close(welfare(outcome), 1.0, 1e-15)
    surplus = agent_surplus(outcome)
    assert_close(surplus["b0"], 1 / 2, 1e-15)
    assert_close(surplus["s0"], 1 / 2, 1e-15)


def test_a_log_and_an_evaluation_of_the_same_outcome_agree():
    # Two periods of the single pair, one for each proposer, have the same frequencies as
    # the exact masses.
    pair = hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),))
    exact = evaluate_market(pair, FullyRational())
    prices = [o.price for o in (exact.offers["b0"], exact.offers["s0"]) if o is not None]
    log = EventLog(
        agents=pair.agents,
        buyers=frozenset(pair.buyers),
        proposer=np.array([0, 1]),
        receiver=np.array([1, 0]),
        price=np.array(prices),
        outcome=np.array([PeriodEnd.TRADED, PeriodEnd.TRADED], dtype=np.int8),
    )
    from_log, from_exact = Outcome.of_log(pair, log), Outcome.of_evaluation(pair, exact)
    for metric in (price_mean, price_variance, welfare):
        assert_close(_known(metric(from_log)), _known(metric(from_exact)), 1e-15)
    assert rates(from_log) == rates(from_exact)


def test_market_w_metrics_at_full_rationality_and_at_depth_1():
    # Free-pair share 49/103 (delta = 0.98, n = 5). Fully rational: five trades of weight
    # 1/5 at 4900, 5400 (b1-s1) and 4020, 4220, 4020 (b2-s2 and b3-s2), all /103.
    # Welfare (100 + 100 + 40 + 40 + 30)/5 = 62. At depth 1 b3's offer is rejected:
    # rejection rate 1/5, welfare (100 + 100 + 40 + 40)/5 = 56.
    rational, local = _outcome(W, FullyRational()), _outcome(W, LocalTalamas(depth=1))
    assert_close(welfare(rational), 62.0, TOL)
    assert_close(welfare(local), 56.0, TOL)
    assert_close(rates(local).rejection, 1 / 5, 1e-15)
    surplus = agent_surplus(rational)
    assert_close(surplus["b1"], 20.0, TOL)  # (200 - 10300/103) / 5
    assert_close(surplus["s1"], 20.0, TOL)  # (4900 + 5400) / 103 / 5


def test_market_w_decomposition_under_both_partitions():
    # Fully rational, trade network {b1, s1} (share 2/5, mean 50, variance (250/103)^2)
    # and {b2, b3, s2} (share 3/5, mean 12260/309, variance 80000/95481), which are
    # Talamas's limit submarkets: W = 91000/31827, B = 12211320/477405.
    # Depth 1: b3 trades with no one, so the trade network is {b1, s1} and {b2, s2}
    # (shares 1/2, means 50 and 40, variances (250/103)^2 and (100/103)^2):
    # W = 36250/10609, B = 25. The limit partition keeps b3 with b2 and s2, which changes
    # membership but not the trade-weighted statistics.
    rational, local = _outcome(W, FullyRational()), _outcome(W, LocalTalamas(depth=1))
    full = decompose(rational, trade_network)
    assert_close(full.within, float(F(91000, 31827)), TOL)
    assert_close(full.between, float(F(12211320, 477405)), TOL)
    assert {g.agents for g in full.groups if g.share > 0} == {
        frozenset({"b1", "s1"}),
        frozenset({"b2", "b3", "s2"}),
    }
    assert set(trade_network(rational)) == set(limit_submarkets(rational))
    by_trades, by_limit = decompose(local, trade_network), decompose(local, limit_submarkets)
    assert frozenset({"b2", "s2"}) in trade_network(local)
    assert frozenset({"b2", "b3", "s2"}) in limit_submarkets(local)
    for split in (by_trades, by_limit):
        assert_close(split.within, float(F(36250, 10609)), TOL)
        assert_close(split.between, 25.0, TOL)
        assert split.group_count == 2
        assert_close(split.price_range, 10.0, TOL)
    gaps = gap_decomposition(local, rational, trade_network)
    assert_close(gaps.within, float(F(17750, 31827)), TOL)
    assert_close(gaps.between, float(F(-276195, 477405)), TOL)
    # Delta = (36250/10609 + 25) - (91000/31827 + 12211320/477405) = -221/10609.
    assert_close(dispersion_gap(local, rational), float(F(-221, 10609)), TOL)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10**6), n_b=st.integers(1, 5), n_s=st.integers(1, 5))
def test_within_plus_between_is_the_total_variance(seed: int, n_b: int, n_s: int):
    market = random_market(seed, n_b, n_s, delta=0.9)
    for population in (FullyRational(), LocalTalamas(depth=1)):
        outcome = _outcome(market, population)
        for partition in (trade_network, limit_submarkets):
            split = decompose(outcome, partition)
            if rates(outcome).trade == 0:
                assert split.groups == ()
                continue
            # Sums of at most 10 weighted squared prices on [0, 1]: a few ulps.
            assert_close(split.within + split.between, _known(price_variance(outcome)), 1e-12)


def test_metrics_of_a_simulated_log():
    run = RunConfig.model_validate(
        {"market": talamas_w(delta=0.98).model_dump(), "population": {"kind": "fully_rational"}}
    )
    outcome = Outcome.of_log(W, simulate(run, 0, 1000))
    assert rates(outcome).trade == 1
    assert decompose(outcome, trade_network).group_count == 2


def test_a_log_aggregates_into_one_record_per_kind_of_period():
    # The single pair plus an isolated buyer b1: three kinds of period (b0's trade, s0's
    # trade, b1 idle), however long the log. Idle periods carry no price, so they must
    # still share one record.
    market = hand_market({"b0": 1.0, "b1": 0.5}, {"s0": 0.0}, (("b0", "s0"),))
    run = RunConfig.model_validate(
        {
            "market": {
                "topology": {
                    "kind": "explicit",
                    "buyers": ["b0", "b1"],
                    "sellers": ["s0"],
                    "links": [["b0", "s0"]],
                },
                "types": {"kind": "explicit", "v": {"b0": 1.0, "b1": 0.5}, "c": {"s0": 0.0}},
                "delta": 0.9,
            },
            "population": {"kind": "fully_rational"},
        }
    )
    outcome = Outcome.of_log(market, simulate(run, 0, 20_000))
    assert len(outcome.records) == 3


def test_a_log_from_another_market_is_rejected():
    run = RunConfig.model_validate(
        {"market": talamas_w(delta=0.98).model_dump(), "population": {"kind": "fully_rational"}}
    )
    pair = hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),))
    with pytest.raises(ValueError, match="different market"):
        Outcome.of_log(pair, simulate(run, 0, 10))


def test_trades_across_limit_submarkets_are_reported():
    # Explicit strategies in Market W: b3 offers s1 60, which s1 (cutoff 0) accepts;
    # everyone else makes no offer. b3 is in the limit submarket {b2, b3, s2}, s1 in
    # {b1, s1}: under the limit partition the only trade crosses submarkets; under the
    # trade network it cannot.
    strategies = {
        "b1": {"cutoff": 0.0},
        "b2": {"cutoff": 0.0},
        "b3": {"receiver": "s1", "offer": 60.0, "cutoff": 0.0},
        "s1": {"cutoff": 0.0},
        "s2": {"cutoff": 100.0},
    }
    outcome = _outcome(W, ExplicitStrategies.model_validate({"strategies": strategies}))
    assert decompose(outcome, limit_submarkets).cross_share == 1.0
    assert decompose(outcome, trade_network).cross_share == 0.0


def test_without_trades_the_price_metrics_are_undefined():
    # b0's value is below s0's cost: nobody trades, so price moments and the gap are
    # undefined, and an idle period has no trading pair.
    idle = hand_market({"b0": 0.25}, {"s0": 0.5}, (("b0", "s0"),))
    outcome = _outcome(idle, FullyRational())
    assert price_mean(outcome) is None
    assert price_variance(outcome) is None
    assert decompose(outcome, trade_network).groups == ()
    assert decompose(outcome, trade_network).price_range == 0.0
    with pytest.raises(ValueError, match="needs trades in both"):
        dispersion_gap(outcome, outcome)
    with pytest.raises(ValueError, match="needs trades in both"):
        gap_decomposition(outcome, outcome, trade_network)
    with pytest.raises(ValueError, match="no trading pair"):
        outcome.pair(outcome.records[0])
