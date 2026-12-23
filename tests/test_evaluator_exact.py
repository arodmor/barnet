"""Exact-mode evaluations: fractions throughout, checked against closed forms."""

from fractions import Fraction
from typing import Any

from hypothesis import given, settings

from barnet.agents import FullyRational
from barnet.evaluator import Offer, PriceAtom, evaluate, evaluate_market
from barnet.market import BuyerSellerMarket
from barnet.run_config import RunConfig
from tests.approx import assert_all_close
from tests.markets import random_markets
from tests.test_explicit_strategies import MARKET, STRATEGIES


def _pair(v: float, c: float) -> dict[str, Any]:
    return {
        "topology": {
            "kind": "explicit",
            "buyers": ["b0"],
            "sellers": ["s0"],
            "links": [["b0", "s0"]],
        },
        "types": {"kind": "explicit", "v": {"b0": v}, "c": {"s0": c}},
        "delta": 0.9,
    }


def _exact_run(market: dict[str, Any], population: dict[str, Any]) -> RunConfig:
    return RunConfig.model_validate(
        {"market": market, "population": population, "arithmetic": "exact"}
    )


def test_single_pair_evaluates_to_exact_closed_forms():
    # n = 2, delta = 9/10: trades at the cutoffs 9/20 and 11/20, each with weight 1/2.
    outcome = evaluate(_exact_run(_pair(1.0, 0.0), {"kind": "fully_rational"}), 0)
    masses = (outcome.trade_mass, outcome.rejection_mass, outcome.idle_mass)
    assert masses == (1, 0, 0)
    prices = outcome.transaction_prices
    assert prices.atoms == (
        PriceAtom(Fraction(9, 20), Fraction(1, 2)),
        PriceAtom(Fraction(11, 20), Fraction(1, 2)),
    )
    assert prices.mean == Fraction(1, 2)
    assert prices.variance == Fraction(1, 400)
    # Equal values would also pass in floats: check that every number is a fraction.
    numbers = [*masses, prices.mean, prices.variance]
    numbers += [n for atom in prices.atoms for n in (atom.price, atom.weight)]
    assert all(type(n) is Fraction for n in numbers)


def test_star_evaluates_to_exact_closed_forms():
    # n = 3, alpha = 3/4: b0 and b1 pay s0's cutoff 3/7, s0 receives b0's cutoff 4/7.
    # Weights 2/3 and 1/3: mean 10/21, variance (2/3)(1/21)**2 + (1/3)(2/21)**2 = 2/441.
    market = {
        "topology": {
            "kind": "explicit",
            "buyers": ["b0", "b1"],
            "sellers": ["s0"],
            "links": [["b0", "s0"], ["b1", "s0"]],
        },
        "types": {"kind": "explicit", "v": {"b0": 1.0, "b1": 0.6}, "c": {"s0": 0.0}},
        "delta": 0.9,
    }
    prices = evaluate(_exact_run(market, {"kind": "fully_rational"}), 0).transaction_prices
    assert prices.atoms == (
        PriceAtom(Fraction(3, 7), Fraction(2, 3)),
        PriceAtom(Fraction(4, 7), Fraction(1, 3)),
    )
    assert prices.mean == Fraction(10, 21)
    assert prices.variance == Fraction(2, 441)


def test_explicit_strategies_evaluate_exactly():
    # The hand-worked market of test_explicit_strategies, now with no rounding at all.
    outcome = evaluate(
        _exact_run(MARKET, {"kind": "explicit_strategy", "strategies": STRATEGIES}), 0
    )
    assert (outcome.trade_mass, outcome.rejection_mass, outcome.idle_mass) == (
        Fraction(3, 5),
        Fraction(1, 5),
        Fraction(1, 5),
    )
    prices = outcome.transaction_prices
    assert prices.atoms == (
        PriceAtom(Fraction(1, 2), Fraction(2, 3)),
        PriceAtom(Fraction(3, 5), Fraction(1, 3)),
    )
    assert prices.variance == Fraction(1, 450)


@settings(max_examples=40, deadline=None)
@given(market=random_markets(6))
def test_exact_and_float_evaluations_agree(market: BuyerSellerMarket):
    exact = evaluate_market(market, FullyRational(), arithmetic="exact")
    floating = evaluate_market(market, FullyRational())
    assert exact.trade_mass + exact.rejection_mass + exact.idle_mass == 1
    # The two evaluate slightly different markets: exact mode moves each type and
    # discount factor by at most half an ulp, and q by its renormalization (at most about
    # n ulps, n <= 12). Algorithm A in floats adds a few ulps per step over at most n
    # steps. Errors pass through the cutoff equations amplified by at most
    # 1 / (1 - chi_max) <= 76 here (delta <= 0.99, q <= 0.75 when n = 2), so cutoffs and
    # weights agree to about 76 * 30 ulps of 1, 5e-13, under 1e-12. Generic choices agree.
    exact_prices = {i: float(a.price) for i, a in enumerate(exact.transaction_prices.atoms)}
    float_prices = {i: a.price for i, a in enumerate(floating.transaction_prices.atoms)}
    assert_all_close(exact_prices, float_prices, 1e-12)
    exact_weights = {i: float(a.weight) for i, a in enumerate(exact.transaction_prices.atoms)}
    float_weights = {i: a.weight for i, a in enumerate(floating.transaction_prices.atoms)}
    assert_all_close(exact_weights, float_weights, 1e-12)


def test_an_exact_tie_is_broken_by_agent_id_through_the_evaluator():
    # b0 is linked to two identical sellers: an exact tie, broken toward s0.
    market = {
        "topology": {
            "kind": "explicit",
            "buyers": ["b0"],
            "sellers": ["s0", "s1"],
            "links": [["b0", "s0"], ["b0", "s1"]],
        },
        "types": {"kind": "explicit", "v": {"b0": 1.0}, "c": {"s0": 0.0, "s1": 0.0}},
        "delta": 0.9,
    }
    outcome = evaluate(_exact_run(market, {"kind": "fully_rational"}), 0)
    offer = outcome.offers["b0"]
    assert isinstance(offer, Offer)
    assert offer.receiver == "s0"


def test_arithmetic_round_trips_and_defaults_to_float():
    run = _exact_run(_pair(1.0, 0.0), {"kind": "fully_rational"})
    assert RunConfig.model_validate_json(run.model_dump_json()) == run
    without = RunConfig.model_validate(
        {"market": _pair(1.0, 0.0), "population": {"kind": "fully_rational"}}
    )
    assert without.arithmetic == "float"
