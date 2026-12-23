"""Symbolic mode: closed forms on a structure, with the region where they hold."""

from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.agents import ExplicitStrategies, FullyRational
from barnet.evaluator import evaluate_market
from barnet.examples import talamas_w
from barnet.market import BuyerSellerMarket
from barnet.run_config import RunConfig
from barnet.symbolic import (
    ALPHA,
    DELTA,
    N,
    SymbolicEvaluation,
    in_delta_n,
    symbolic_evaluate,
    symbolic_evaluate_market,
    type_symbol,
)
from barnet.talamas import solve
from tests.markets import hand_market, random_market
from tests.symbolic_support import agrees_at, box_points, same


def _pair_run() -> RunConfig:
    return RunConfig.model_validate(
        {
            "market": {
                "topology": {
                    "kind": "explicit",
                    "buyers": ["b0"],
                    "sellers": ["s0"],
                    "links": [["b0", "s0"]],
                },
                "types": {"kind": "explicit", "v": {"b0": 1.0}, "c": {"s0": 0.0}},
                "delta": 0.9,
            },
            "population": {"kind": "fully_rational"},
        }
    )


def test_single_pair_cutoffs_are_the_rubinstein_closed_forms():
    # design/04 §2.4: rho_b = (v + alpha c) / (1 + alpha), rho_s = (c + alpha v) / (1 + alpha).
    result = symbolic_evaluate(_pair_run(), 0)
    v, c = type_symbol("b0", "buyer"), type_symbol("s0", "seller")
    assert same(result.cutoffs["b0"], (v + ALPHA * c) / (1 + ALPHA))
    assert same(result.cutoffs["s0"], (c + ALPHA * v) / (1 + ALPHA))
    # Each proposes at the other's cutoff, with weight 1/2: mean (v + c)/2, variance
    # ((rho_b - rho_s)/2)**2 = ((1 - alpha)(v - c) / (2 (1 + alpha)))**2.
    assert result.mean is not None
    assert result.variance is not None
    assert same(result.mean, (v + c) / 2)
    assert same(result.variance, ((1 - ALPHA) * (v - c) / (2 * (1 + ALPHA))) ** 2)
    assert (result.trade_mass, result.rejection_mass, result.idle_mass) == (1, 0, 0)


def test_alpha_in_terms_of_delta_and_n():
    # alpha = delta / (delta + (1 - delta) n), so rho_b = (v + alpha c) / (1 + alpha)
    # becomes (v (delta + (1 - delta) n) + delta c) / (2 delta + (1 - delta) n).
    result = symbolic_evaluate(_pair_run(), 0)
    v, c = type_symbol("b0", "buyer"), type_symbol("s0", "seller")
    expected = (v * (DELTA + (1 - DELTA) * N) + DELTA * c) / (2 * DELTA + (1 - DELTA) * N)
    assert same(in_delta_n(result.cutoffs["b0"]), expected)


def test_star_cutoffs_are_the_hand_worked_closed_forms():
    # Seller s0 linked to b0 and b1, with b0-s0 mutual: rho_b0 = (v0 + a c) / (1 + a),
    # rho_s0 = (c + a v0) / (1 + a), and b1 proposes to s0, so
    # rho_b1 = v1 - a (v1 - rho_s0) = (1 - a) v1 + a rho_s0. At v0 = 1, v1 = 0.6, c = 0
    # and a = 3/4 these are 4/7, 3/7 and 33/70 (tests/test_talamas_equilibrium.py).
    market = hand_market({"b0": 1.0, "b1": 0.6}, {"s0": 0.0}, (("b0", "s0"), ("b1", "s0")))
    result = _evaluate(market)
    v0, v1 = type_symbol("b0", "buyer"), type_symbol("b1", "buyer")
    c = type_symbol("s0", "seller")
    rho_s0 = (c + ALPHA * v0) / (1 + ALPHA)
    assert same(result.cutoffs["b0"], (v0 + ALPHA * c) / (1 + ALPHA))
    assert same(result.cutoffs["s0"], rho_s0)
    assert same(result.cutoffs["b1"], (1 - ALPHA) * v1 + ALPHA * rho_s0)
    assert {a: result.at(e) for a, e in result.cutoffs.items()} == {
        "b0": Fraction(4, 7),
        "s0": Fraction(3, 7),
        "b1": Fraction(33, 70),
    }


def _evaluate(market: BuyerSellerMarket) -> SymbolicEvaluation:
    return symbolic_evaluate_market(market, FullyRational())


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10**6), n_b=st.integers(1, 4), n_s=st.integers(1, 4))
def test_at_the_configured_point_symbolic_equals_exact(seed: int, n_b: int, n_s: int):
    market = random_market(seed, n_b, n_s, delta=0.9)
    result = _evaluate(market)
    exact = evaluate_market(market, FullyRational(), arithmetic="exact")
    rho = solve(market, arithmetic="exact").rho
    assert {a: result.at(e) for a, e in result.cutoffs.items()} == dict(rho)
    for agent, offer in exact.offers.items():
        symbolic = result.offers[agent]
        if offer is None:
            assert symbolic is None
        else:
            assert symbolic is not None
            assert (symbolic.receiver, result.at(symbolic.price), symbolic.accepted) == (
                offer.receiver,
                offer.price,
                offer.accepted,
            )
    assert (result.trade_mass, result.rejection_mass, result.idle_mass) == (
        exact.trade_mass,
        exact.rejection_mass,
        exact.idle_mass,
    )
    if exact.transaction_prices.variance is not None:
        assert result.mean is not None
        assert result.variance is not None
        assert result.at(result.mean) == exact.transaction_prices.mean
        assert result.at(result.variance) == exact.transaction_prices.variance


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10**6), n_b=st.integers(1, 3), n_s=st.integers(1, 3))
def test_inside_the_region_the_formulas_are_the_exact_evaluation(seed: int, n_b: int, n_s: int):
    # Points drawn from the whole type box [0, 1] (steps of 1/100, so ties occur); every
    # point the region contains must give the exact evaluation's offers, masses and moments.
    market = random_market(seed, n_b, n_s, delta=0.9)
    result = _evaluate(market)
    for types in box_points(market, seed, 40):
        assert agrees_at(result, market, FullyRational(), types) is not False


def test_a_gain_of_zero_is_outside_the_region_of_a_trade():
    # At the point b0 trades with s0. With v = c the gain is 0 and the solver prefers not
    # trading (tie order), so that point is outside the region: the trade needs a strict
    # gain.
    market = hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),))
    result = _evaluate(market)
    half = Fraction(1, 2)
    v, c = type_symbol("b0", "buyer"), type_symbol("s0", "seller")
    assert not result.in_region({v: half, c: half})
    assert agrees_at(result, market, FullyRational(), {"b0": 0.5, "s0": 0.5}) is None


def test_equal_types_where_the_tie_order_flips_the_choice_are_outside_the_region():
    # s0 prefers b1 (0.8) to b0 (0.6). At equal values the solver takes b0, first in id
    # order, so beating b0 needs a strict margin and that point is outside the region.
    market = hand_market({"b0": 0.6, "b1": 0.8}, {"s0": 0.0}, (("b0", "s0"), ("b1", "s0")))
    result = _evaluate(market)
    assert agrees_at(result, market, FullyRational(), {"b0": 0.8, "b1": 0.8, "s0": 0.0}) is None
    assert agrees_at(result, market, FullyRational(), {"b0": 0.7, "b1": 0.8, "s0": 0.1}) is True


def test_ties_at_the_point_are_the_tight_conditions():
    # b0 is linked to two sellers of equal cost: an exact tie, which she breaks toward s0.
    market = hand_market({"b0": 1.0}, {"s0": 0.0, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")))
    result = _evaluate(market)
    assert [c.reason for c in result.tight] == ["b0 prefers s0 to s1"]


def test_heterogeneous_frictions_and_explicit_strategies_are_rejected():
    market = talamas_w(delta=0.98).build(run_seed=0)
    skewed = BuyerSellerMarket(market.network, market.v, market.c, {**market.delta, "b1": 0.9})
    with pytest.raises(ValueError, match="common discount factor and uniform proposer"):
        symbolic_evaluate_market(skewed, FullyRational())
    explicit = ExplicitStrategies.model_validate(
        {"strategies": {a: {"cutoff": 0.0} for a in market.agents}}
    )
    with pytest.raises(ValueError, match="no symbolic form"):
        symbolic_evaluate_market(market, explicit)
