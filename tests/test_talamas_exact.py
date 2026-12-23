"""Exact mode of the finite-δ solver: Algorithm A in fractions, exact ties."""

import math
import sys
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.exact import simplest_fraction
from barnet.market import BuyerSellerMarket
from barnet.talamas import NearTie, solve
from tests.approx import assert_all_close
from tests.markets import hand_market, random_markets


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0.9, Fraction(9, 10)),
        (0.98, Fraction(49, 50)),
        (1 / 3, Fraction(1, 3)),
        (1 / 7, Fraction(1, 7)),
        (100.0, Fraction(100)),
        (0.0, Fraction(0)),
        (-0.25, Fraction(-1, 4)),
        (1e-13, Fraction(1, 10**13)),
    ],
)
def test_floats_are_read_as_the_simplest_fraction_that_rounds_to_them(
    x: float, expected: Fraction
):
    assert simplest_fraction(x) == expected


def test_the_largest_float_has_an_exact_reading():
    # Found by review: the neighbor above the largest float is infinite. Its simplest
    # reading is the smallest integer in its rounding interval, not its exact value.
    reading = simplest_fraction(sys.float_info.max)
    assert float(reading) == sys.float_info.max
    assert reading.denominator == 1


@pytest.mark.parametrize("x", [math.inf, -math.inf, math.nan])
def test_only_finite_numbers_have_an_exact_reading(x: float):
    with pytest.raises(ValueError, match="only finite numbers"):
        simplest_fraction(x)


@settings(max_examples=500, deadline=None)
@given(x=st.floats(allow_nan=False, allow_infinity=False, min_value=-1e12, max_value=1e12))
def test_the_simplest_fraction_rounds_back_to_the_float(x: float):
    assert float(simplest_fraction(x)) == x


def test_single_pair_is_solved_exactly():
    # n = 2, delta = 9/10: alpha = 9/11, rho_b = (v + alpha c) / (1 + alpha) = 11/20.
    equilibrium = solve(hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),)), arithmetic="exact")
    assert dict(equilibrium.rho) == {"b0": Fraction(11, 20), "s0": Fraction(9, 20)}
    assert dict(equilibrium.chi) == {"b0": Fraction(9, 11), "s0": Fraction(9, 11)}
    assert equilibrium.proposals["b0"].price == Fraction(9, 20)


def test_star_is_solved_exactly():
    # Seller s0 (cost 0) linked to b0 (value 1) and b1 (value 0.6); n = 3, alpha = 3/4.
    market = hand_market({"b0": 1.0, "b1": 0.6}, {"s0": 0.0}, (("b0", "s0"), ("b1", "s0")))
    equilibrium = solve(market, arithmetic="exact")
    assert dict(equilibrium.rho) == {
        "b0": Fraction(4, 7),
        "b1": Fraction(33, 70),
        "s0": Fraction(3, 7),
    }


def test_an_exact_tie_is_reported_and_broken_by_agent_id():
    market = hand_market({"b0": 1.0}, {"s0": 0.0, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")))
    equilibrium = solve(market, arithmetic="exact")
    assert equilibrium.ties == (NearTie("b0", ("s0", "s1")),)
    assert equilibrium.pp["b0"] == "s0"


def test_a_margin_below_the_float_resolution_is_decided_exactly():
    # b0's gains from s0 (cost 1e-13) and s1 (cost 0) differ by (1 - chi) 1e-13 = 2.5e-14:
    # below the float resolution, where id breaks the tie toward s0 and reports it.
    market = hand_market({"b0": 1.0}, {"s0": 1e-13, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")))
    floating = solve(market)
    assert floating.pp["b0"] == "s0"
    assert floating.ties == (NearTie("b0", ("s0", "s1")),)
    exact = solve(market, arithmetic="exact")
    assert exact.pp["b0"] == "s1"
    assert exact.ties == ()


@settings(max_examples=60, deadline=None)
@given(market=random_markets(6))
def test_exact_and_float_solutions_agree(market: BuyerSellerMarket):
    exact, floating = solve(market, arithmetic="exact"), solve(market)
    # Exact mode solves a market whose inputs differ by at most half an ulp (types, delta)
    # or n ulps (q, renormalized); see test_evaluator_exact for the bound of 1e-12.
    assert_all_close({i: float(r) for i, r in exact.rho.items()}, dict(floating.rho), 1e-12)
    assert exact.pp == floating.pp
    assert all(type(r) is Fraction for r in exact.rho.values())


def test_value_iteration_has_no_exact_mode():
    market = hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),))
    with pytest.raises(ValueError, match="value iteration has no exact mode"):
        solve(market, method="value_iteration", arithmetic="exact")
