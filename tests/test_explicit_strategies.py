"""Explicit-strategy populations: hand-specified stationary strategies, evaluated exactly."""

from typing import Any

import pytest
from pydantic import ValidationError

from barnet.agents import ExplicitStrategies
from barnet.arithmetic import FLOAT
from barnet.evaluator import Offer, evaluate
from barnet.market_config import MarketConfig
from barnet.run_config import RunConfig
from tests.approx import assert_all_close, assert_close

# Hand-worked masses and moments are short sums of fifths; rounding is a few ulps.
TOL = 1e-15

MARKET: dict[str, Any] = {
    "topology": {
        "kind": "explicit",
        "buyers": ["b0", "b1", "b2"],
        "sellers": ["s0", "s1"],
        "links": [["b0", "s0"], ["b1", "s0"], ["b1", "s1"], ["b2", "s1"]],
    },
    "types": {
        "kind": "explicit",
        "v": {"b0": 1.0, "b1": 0.8, "b2": 0.3},
        "c": {"s0": 0.0, "s1": 0.2},
    },
    "delta": 0.9,
}
STRATEGIES: dict[str, Any] = {
    "b0": {"receiver": "s0", "offer": 0.5, "cutoff": 0.6},
    "b1": {"receiver": "s0", "offer": 0.3, "cutoff": 0.7},
    "b2": {"cutoff": 0.3},
    "s0": {"receiver": "b0", "offer": 0.6, "cutoff": 0.4},
    "s1": {"receiver": "b1", "offer": 0.5, "cutoff": 0.1},
}


def _run(strategies: dict[str, Any], market: dict[str, Any] = MARKET) -> RunConfig:
    return RunConfig.model_validate(
        {"market": market, "population": {"kind": "explicit_strategy", "strategies": strategies}}
    )


def test_hand_worked_market_has_a_rejection_an_idle_period_and_a_merged_price():
    # Each of the five agents proposes with probability 1/5:
    # - b0 offers s0 0.5 >= 0.4: trade at 0.5;
    # - b1 offers s0 0.3 < 0.4: rejected;
    # - b2 makes no offer: idle;
    # - s0 offers b0 0.6 <= 0.6: trade at 0.6 (equality accepts);
    # - s1 offers b1 0.5 <= 0.7: trade at 0.5.
    # Trades at 0.5 have weight 2/3 and at 0.6 weight 1/3: mean 8/15 and variance
    # (2/3)(1/30)**2 + (1/3)(1/15)**2 = 1/450.
    outcome = evaluate(_run(STRATEGIES), 0)
    assert outcome.offers == {
        "b0": Offer("s0", 0.5, accepted=True),
        "b1": Offer("s0", 0.3, accepted=False),
        "b2": None,
        "s0": Offer("b0", 0.6, accepted=True),
        "s1": Offer("b1", 0.5, accepted=True),
    }
    assert_close(outcome.trade_mass, 3 / 5, TOL)
    assert_close(outcome.rejection_mass, 1 / 5, TOL)
    assert_close(outcome.idle_mass, 1 / 5, TOL)
    atoms = {atom.price: atom.weight for atom in outcome.transaction_prices.atoms}
    assert_all_close(atoms, {0.5: 2 / 3, 0.6: 1 / 3}, TOL)
    assert outcome.transaction_prices.mean is not None
    assert outcome.transaction_prices.variance is not None
    assert_close(outcome.transaction_prices.mean, 8 / 15, TOL)
    assert_close(outcome.transaction_prices.variance, 1 / 450, TOL)


PAIR: dict[str, Any] = {
    "topology": {"kind": "explicit", "buyers": ["b0"], "sellers": ["s0"], "links": [["b0", "s0"]]},
    "types": {"kind": "explicit", "v": {"b0": 1.0}, "c": {"s0": 0.0}},
    "delta": 0.9,
}


@pytest.mark.parametrize(
    ("offer", "accepted"), [(0.4, True), (0.4 - 1e-12, False), (0.4 + 1e-12, True)]
)
def test_a_seller_accepts_offers_at_or_above_her_cutoff(offer: float, accepted: bool):
    strategies = {"b0": {"receiver": "s0", "offer": offer, "cutoff": 1.0}, "s0": {"cutoff": 0.4}}
    assert evaluate(_run(strategies, PAIR), 0).offers["b0"] == Offer("s0", offer, accepted)


@pytest.mark.parametrize(
    ("offer", "accepted"), [(0.6, True), (0.6 + 1e-12, False), (0.6 - 1e-12, True)]
)
def test_a_buyer_accepts_offers_at_or_below_her_cutoff(offer: float, accepted: bool):
    strategies = {"b0": {"cutoff": 0.6}, "s0": {"receiver": "b0", "offer": offer, "cutoff": 0.0}}
    assert evaluate(_run(strategies, PAIR), 0).offers["s0"] == Offer("b0", offer, accepted)


@pytest.mark.parametrize(
    ("strategies", "message"),
    [
        (
            {**STRATEGIES, "b2": {"receiver": "s0", "offer": 0.5, "cutoff": 0.3}},
            "not her neighbor",
        ),
        ({k: v for k, v in STRATEGIES.items() if k != "s1"}, "no strategy for 's1'"),
        ({**STRATEGIES, "b9": {"cutoff": 0.5}}, "not an agent of the market: 'b9'"),
    ],
)
def test_strategies_that_do_not_fit_the_market_are_rejected(
    strategies: dict[str, Any], message: str
):
    with pytest.raises(ValueError, match=message):
        evaluate(_run(strategies), 0)


@pytest.mark.parametrize(
    "strategy", [{"receiver": "s0", "cutoff": 0.5}, {"offer": 0.5, "cutoff": 0.5}]
)
def test_an_offer_needs_a_receiver_and_a_receiver_needs_an_offer(strategy: dict[str, Any]):
    with pytest.raises(ValidationError, match="receiver and an offer go together"):
        _run({**STRATEGIES, "b0": strategy})


def test_an_agent_offers_only_to_her_given_receiver():
    market = MarketConfig.model_validate(MARKET).build(run_seed=0)
    agents = ExplicitStrategies.model_validate({"strategies": STRATEGIES}).build(market, FLOAT)
    with pytest.raises(ValueError, match="no offer to 's1'"):
        agents["b1"].offer("s1")
    with pytest.raises(ValueError, match="no offer to 's1'"):
        agents["b2"].offer("s1")


@pytest.mark.parametrize("field", ["offer", "cutoff"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_offers_and_cutoffs_must_be_finite(field: str, value: float):
    # Found by review: a NaN offer validated in floating point (and was then rejected
    # by every receiver) but failed in exact mode.
    strategy = {"receiver": "s0", "offer": 0.5, "cutoff": 0.6, field: value}
    with pytest.raises(ValidationError, match="finite"):
        _run({**STRATEGIES, "b0": strategy})
