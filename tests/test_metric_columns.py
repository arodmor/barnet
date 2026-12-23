"""Metric components: named result columns for experiments."""

import json
from fractions import Fraction
from typing import Annotated, Any

import pytest
from pydantic import TypeAdapter, ValidationError

from barnet.agents import FullyRational, LocalTalamas
from barnet.evaluator import evaluate_market
from barnet.examples import talamas_w
from barnet.market import BuyerSellerMarket
from barnet.metric_columns import (
    Decomposition,
    DispersionGap,
    Distance,
    MarketDescriptors,
    Metric,
    PriceMoments,
    Rates,
    Recovery,
    Welfare,
    columns_of,
    default_metrics,
    metrics,
    smooth_columns_of,
)
from barnet.metrics import Outcome, partition_named, register_partition, trade_network
from tests.approx import assert_close
from tests.markets import hand_market
from tests.registry_support import built_in_kinds

F = Fraction
# Prices in Market W are near 50 with a few ulps of Algorithm A's rounding; the metrics
# add at most five terms (as in tests/test_metrics.py).
TOL = 1e-12
W = talamas_w(delta=0.98).build(run_seed=0)
METRIC: TypeAdapter[Metric] = TypeAdapter(Annotated[Metric, metrics])


def _outcome(market: BuyerSellerMarket, population: Any) -> Outcome:
    return Outcome.of_evaluation(market, evaluate_market(market, population))


def _values(outcome: Outcome, reference: Outcome) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for metric in default_metrics():
        values |= metric.values(outcome, reference)
    return values


def test_market_w_columns_at_depth_1_against_full_rationality():
    # Hand values from tests/test_metrics.py: at depth 1 b3's offer is
    # rejected (rate 1/5); welfare 56 against 62; Delta = -221/10609; under the trade
    # network Delta_W = 17750/31827 and Delta_B = -276195/477405.
    local, rational = _outcome(W, LocalTalamas(depth=1)), _outcome(W, FullyRational())
    values = _values(local, rational)
    # One record of weight q = 1/5: the rate is that float, exactly.
    assert values["rejection_rate"] == 1 / 5
    assert_close(_known(values["welfare"]), 56.0, TOL)
    assert_close(_known(values["dispersion_gap"]), float(F(-221, 10609)), TOL)
    assert_close(
        _known(values["decomposition.trade_network.gap_within"]), float(F(17750, 31827)), TOL
    )
    assert_close(
        _known(values["decomposition.trade_network.gap_between"]),
        float(F(-276195, 477405)),
        TOL,
    )
    assert_close(_known(values["decomposition.trade_network.within"]), float(F(36250, 10609)), TOL)
    assert_close(_known(values["decomposition.trade_network.between"]), 25.0, TOL)
    assert values["decomposition.trade_network.group_count"] == 2
    assert_close(_known(values["decomposition.limit_submarkets.price_range"]), 10.0, TOL)
    reference = _values(rational, rational)
    assert_close(_known(reference["welfare"]), 62.0, TOL)


def test_a_reference_against_itself_has_zero_gaps():
    rational = _outcome(W, FullyRational())
    values = _values(rational, rational)
    gaps = [
        name for name in values if name.endswith(("dispersion_gap", "gap_within", "gap_between"))
    ]
    # Delta, |Delta|, and Delta_W and Delta_B under each of the three partitions.
    assert len(gaps) == 8
    assert all(values[name] == 0.0 for name in gaps)


def test_market_descriptors_of_market_w():
    # Market W: buyers b1, b2, b3, sellers s1, s2, links b1-s1, b3-s1, b3-s2, b2-s2.
    # Degrees 1, 1, 2, 2, 2: mean 8/5, variance 14/5 - 64/25 = 6/25. delta = 0.98 and
    # q = 1/5, so chi = 0.196 / 0.216 = 49/54.
    rational = _outcome(W, FullyRational())
    values = MarketDescriptors().values(rational, rational)
    assert values["n_b"] == 3
    assert values["n_s"] == 2
    assert values["n"] == 5
    assert values["links"] == 4
    # 8 / 5 is one correctly rounded division, as is the expected value; the variance
    # sums five squares of numbers below 1, a few ulps (1e-16 each).
    assert values["mean_degree"] == 8 / 5
    assert_close(_known(values["degree_variance"]), 6 / 25, 1e-15)
    assert values["delta"] == 0.98
    # chi takes four float operations on numbers below 1: a few ulps.
    assert_close(_known(values["chi"]), 49 / 54, 1e-15)


def test_without_trades_the_price_columns_are_missing():
    # b0's value is below s0's cost: nobody trades.
    idle = _outcome(hand_market({"b0": 0.25}, {"s0": 0.5}, (("b0", "s0"),)), FullyRational())
    trading = _outcome(hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),)), FullyRational())
    for outcome, reference in ((idle, trading), (trading, idle)):
        values = _values(outcome, reference)
        for name in (
            "dispersion_gap",
            "decomposition.trade_network.gap_within",
            "decomposition.limit_submarkets.gap_between",
        ):
            assert values[name] is None
    values = _values(idle, idle)
    assert values["idle_rate"] == 1.0
    assert values["welfare"] == 0.0
    for name in (
        "price_mean",
        "price_variance",
        "decomposition.trade_network.within",
        "decomposition.trade_network.between",
        "decomposition.trade_network.price_range",
        "decomposition.trade_network.cross_share",
    ):
        assert values[name] is None
    assert values["decomposition.trade_network.group_count"] == 0


def test_every_metric_reports_exactly_its_columns():
    rational = _outcome(W, FullyRational())
    for metric in default_metrics():
        assert tuple(metric.values(rational, rational)) == metric.columns()


def test_column_names_follow_the_metric_and_its_parameters():
    assert Rates().columns() == ("trade_rate", "rejection_rate", "idle_rate")
    assert PriceMoments().columns() == ("price_mean", "price_variance")
    assert Welfare().columns() == ("welfare",)
    assert Decomposition(partition="limit_submarkets").columns()[1] == (
        "decomposition.limit_submarkets.between"
    )
    # 3 rates, 2 moments, welfare, the gap, 2 distances, 7 per partition (three
    # partitions), 11 recovery columns and 8 market descriptors: the table before the
    # network lens, whose `network` metric is opt-in (story 13).
    names = columns_of(default_metrics())
    assert len(names) == len(set(names)) == 49
    assert (names[0], names[-1]) == ("trade_rate", "chi")


def test_the_default_metrics_are_every_kind_but_network_and_breakdown_cost():
    # breakdown_cost is opt-in so that default metric lists, and the run ids keyed by
    # them, stay as they were before breakdown costs.
    kinds = {metric.model_dump()["kind"] for metric in default_metrics()}
    assert kinds == built_in_kinds(metrics) - {"network", "breakdown_cost"}
    partitions = {m.partition for m in default_metrics() if isinstance(m, Decomposition)}
    assert partitions == {"trade_network", "limit_submarkets", "price_clusters"}


@pytest.mark.parametrize("metric", default_metrics(), ids=lambda m: str(m.model_dump()["kind"]))
def test_metrics_round_trip_through_json(metric: Metric):
    data = json.loads(json.dumps(metric.model_dump(mode="json")))
    assert metrics.validate(data) == metric


def test_metrics_export_a_json_schema_of_every_kind():
    schema = METRIC.json_schema()
    kinds = {option["properties"]["kind"]["const"] for option in schema["oneOf"]}
    assert kinds == set(metrics.kinds())


def test_an_unknown_metric_or_partition_is_rejected_naming_the_known_ones():
    with pytest.raises(ValueError, match="known kinds"):
        metrics.validate({"kind": "entropy"})
    with pytest.raises(ValidationError, match="trade_network"):
        metrics.validate({"kind": "decomposition", "partition": "clusters"})


def _known(value: float | None) -> float:
    assert value is not None
    return value


def test_a_partition_name_is_registered_once():
    with pytest.raises(ValueError, match="already registered"):
        register_partition("trade_network")(trade_network)


def test_the_distance_to_the_reference_on_market_w():
    # Depth 1: trades at 4020, 4220, 4900, 5400 (/103), weight 1/4 each. Full rationality:
    # 4020 (2/5), 4220, 4900, 5400 (1/5 each). Between consecutive prices the CDFs differ
    # by 3/20 over 200/103, 1/10 over 680/103 and 1/20 over 500/103:
    # W1 = (30 + 68 + 25)/103 = 123/103. |Delta| = 221/10609.
    local, rational = _outcome(W, LocalTalamas(depth=1)), _outcome(W, FullyRational())
    values = Distance().values(local, rational)
    assert_close(_known(values["w1_to_reference"]), float(F(123, 103)), TOL)
    assert_close(_known(values["abs_dispersion_gap"]), float(F(221, 10609)), TOL)
    assert Distance().values(rational, rational) == {
        "w1_to_reference": 0.0,
        "abs_dispersion_gap": 0.0,
    }


def test_distances_are_missing_without_trades_on_either_side():
    idle = _outcome(hand_market({"b0": 0.25}, {"s0": 0.5}, (("b0", "s0"),)), FullyRational())
    trading = _outcome(hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),)), FullyRational())
    for outcome, reference in ((idle, trading), (trading, idle)):
        assert set(Distance().values(outcome, reference).values()) == {None}


def test_recovery_on_market_w_at_full_rationality():
    # Limit submarkets {b1, s1} (price 50) and {b2, b3, s2} (price 40); trades at 4900,
    # 5400 /103 (b1-s1) and 4020 (twice), 4220 /103 (b2, b3 with s2). Two clusters split
    # them exactly: low mean (2 * 4020 + 4220) / 309 = 12260/309, high 5150/103 = 50.
    # Level error (|12260/309 - 40| + 0) / 2 over the range 10 = 5/309. Between share
    # B / (W + B) from the decomposition in tests/test_metrics.py: 101761/113136.
    # Within the submarkets lies 1 - 101761/113136 = 0.1006 of the variance, so tau = 0.05
    # asks for a third cluster. The best three-way split (weights 2/5, 1/5, 1/5, 1/5 at
    # 4020, 4220, 4900, 5400) is {4020, 4220} {4900} {5400} (cost 5333 against 25000 and
    # 46240 for the other splits, in units of 1/103^2). b1 and s1 trade at 4900 and at
    # 5400 with equal weights, so the tie rule puts both in the lower cluster: the
    # estimated assignment still matches the limit submarkets.
    rational = _outcome(W, FullyRational())
    values = Recovery().values(rational, rational)
    found = (values["recovery.true_k"], values["recovery.k_hat"], values["recovery.k_correct"])
    assert found == (2, 3, False)
    assert_close(_known(values["recovery.level_error"]), float(F(5, 309)), TOL)
    for column in (
        "ari_limit_oracle",
        "ari_limit_estimated",
        "ari_network_oracle",
        "ari_network_estimated",
    ):
        assert values[f"recovery.{column}"] == 1.0
    assert_close(_known(values["recovery.between_share"]), float(F(101761, 113136)), TOL)
    # No dummies; the ranges [4020, 4220] and [4900, 5400] (/103) do not overlap.
    assert (values["recovery.dummy_share"], values["recovery.ranges_overlap"]) == (0.0, False)
    # Above the within share (0.1006), two clusters are enough.
    wider = Recovery(tau=0.11).values(rational, rational)
    assert (wider["recovery_tau0.11.k_hat"], wider["recovery_tau0.11.k_correct"]) == (2, True)


def test_recovery_without_trades_is_missing_and_tau_names_the_columns():
    idle = _outcome(hand_market({"b0": 0.25}, {"s0": 0.5}, (("b0", "s0"),)), FullyRational())
    assert set(Recovery().values(idle, idle).values()) == {None}
    assert Recovery(tau=0.01).columns()[0] == "recovery_tau0.01.true_k"
    with pytest.raises(ValidationError):
        Recovery(tau=1.0)


def test_the_price_cluster_partition_covers_every_agent_once():
    rational = _outcome(W, FullyRational())
    blocks = partition_named("price_clusters")(rational)
    assert sorted(a for block in blocks for a in block) == sorted(W.agents)
    assert set(blocks) == {frozenset({"b1", "s1"}), frozenset({"b2", "b3", "s2"})}
    # At depth 1 b3 trades with no one: she stands alone.
    local = partition_named("price_clusters")(_outcome(W, LocalTalamas(depth=1)))
    assert frozenset({"b3"}) in local


def test_overlapping_submarket_price_ranges_are_flagged():
    # Two separate pairs: b0-s0 (values 1.0 and 0.0) and b1-s1 (0.6 and 0.5). At
    # delta = 0.9 each pair trades at its two cutoffs, 0.45 and 0.55 for the first and
    # 0.545 and 0.555 for the second: the second range lies inside the first. The two
    # clusters are {0.45} and {0.545, 0.55, 0.555}; b0 and s0 split their weight evenly,
    # so the tie rule puts them in the lower cluster, and the agents are still recovered.
    market = hand_market(
        {"b0": 1.0, "b1": 0.6}, {"s0": 0.0, "s1": 0.5}, (("b0", "s0"), ("b1", "s1"))
    )
    values = Recovery().values(
        _outcome(market, FullyRational()), _outcome(market, FullyRational())
    )
    assert values["recovery.true_k"] == 2
    assert values["recovery.ranges_overlap"] is True
    assert values["recovery.ari_limit_oracle"] == 1.0


def test_recovery_with_a_single_submarket_is_counted_apart():
    # The single pair is one limit submarket: nothing to recover. The limit scores and
    # k_correct are missing (not 1 by convention); the network scores remain.
    pair = _outcome(hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),)), FullyRational())
    values = Recovery().values(pair, pair)
    assert values["recovery.true_k"] == 1
    for column in ("k_correct", "level_error", "ari_limit_oracle", "ari_limit_estimated"):
        assert values[f"recovery.{column}"] is None
    assert values["recovery.ari_network_oracle"] == 1.0


def test_smooth_columns_are_the_ones_batch_means_intervals_are_valid_for():
    # Smooth: functions of period frequencies with a derivative at the truth (rates,
    # moments, welfare, signed gaps, a decomposition under a fixed partition). Not
    # smooth: absolute values, distances, partitions or counts built from the outcome.
    for metric in default_metrics():
        assert set(metric.smooth_columns()) <= set(metric.columns())
    assert Rates().smooth_columns() == Rates().columns()
    assert PriceMoments().smooth_columns() == PriceMoments().columns()
    assert Welfare().smooth_columns() == ("welfare",)
    assert DispersionGap().smooth_columns() == ("dispersion_gap",)
    assert Distance().smooth_columns() == ()
    assert Decomposition(partition="trade_network").smooth_columns() == ()
    assert Decomposition(partition="price_clusters").smooth_columns() == ()
    limit = "decomposition.limit_submarkets."
    assert Decomposition(partition="limit_submarkets").smooth_columns() == tuple(
        limit + name for name in ("within", "between", "gap_within", "gap_between", "cross_share")
    )
    assert Recovery().smooth_columns() == ("recovery.between_share",)
    assert MarketDescriptors().smooth_columns() == MarketDescriptors().columns()
    assert "w1_to_reference" not in smooth_columns_of(default_metrics())
    assert "trade_rate" in smooth_columns_of(default_metrics())
