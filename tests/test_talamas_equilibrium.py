"""Finite-δ equilibrium of Talamàs (2019): cutoffs, preferred partners, proposals."""

import pytest
from hypothesis import given, settings

from barnet.examples import talamas_w
from barnet.market import BuyerSellerMarket
from barnet.talamas import Method, NearTie, Proposal, solve
from tests.approx import assert_all_close
from tests.markets import hand_market as _market
from tests.markets import random_markets

# Value iteration's error bound is 1e-12 times the type scale (1 in these markets);
# doubling it covers the rounding it accumulates, about eps / (1 - chi) per surplus.
# Algorithm A is exact up to a few ulps. Expected values are exact rationals compared
# in floating point: exact rational solving is tested elsewhere.
TOL = 2e-12
METHODS: tuple[Method, ...] = ("algorithm_a", "value_iteration")


@pytest.mark.parametrize("method", METHODS)
def test_single_pair_matches_corollary_2_1(method: Method):
    # n = 2, delta = 0.9: alpha = 0.9 / (0.9 + 0.1 * 2) = 9/11, so the buyer's cutoff is
    # (v + alpha c) / (1 + alpha) = 11/20 and the seller's (c + alpha v) / (1 + alpha) = 9/20.
    equilibrium = solve(
        _market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),), delta=0.9), method=method
    )
    assert_all_close(equilibrium.rho, {"b0": 11 / 20, "s0": 9 / 20}, TOL)
    assert_all_close(equilibrium.z, {"b0": 9 / 20, "s0": 9 / 20}, TOL)
    assert_all_close(equilibrium.chi, {"b0": 9 / 11, "s0": 9 / 11}, TOL)
    assert dict(equilibrium.pp) == {"b0": "s0", "s0": "b0"}


@pytest.mark.parametrize("method", METHODS)
def test_star_matches_the_hand_worked_equilibrium(method: Method):
    # Seller s0 (cost 0) linked to b0 (value 1) and b1 (value 0.6); n = 3, delta = 0.9, so
    # alpha = 0.9 / 1.2 = 3/4. b0 and s0 are mutually preferred: rho_b0 = 1 / (7/4) = 4/7
    # and rho_s0 = (3/4) / (7/4) = 3/7. b1 proposes to s0: rho_b1 = (1/4) 0.6 + (3/4)(3/7)
    # = 33/70, below rho_b0, so s0 prefers b0.
    market = _market({"b0": 1.0, "b1": 0.6}, {"s0": 0.0}, (("b0", "s0"), ("b1", "s0")), delta=0.9)
    equilibrium = solve(market, method=method)
    assert_all_close(equilibrium.rho, {"b0": 4 / 7, "b1": 33 / 70, "s0": 3 / 7}, TOL)
    assert dict(equilibrium.pp) == {"b0": "s0", "b1": "s0", "s0": "b0"}
    assert equilibrium.proposals["b1"].receiver == "s0"
    assert abs(equilibrium.proposals["b1"].price - 3 / 7) <= TOL
    assert abs(equilibrium.proposals["s0"].price - 4 / 7) <= TOL


@pytest.mark.parametrize("method", METHODS)
def test_agents_without_gains_from_trade_are_dummies_at_their_own_type(method: Method):
    # b0 (value 0.25) and s0 (cost 0.5) cannot trade profitably. b1-s1 is a separate pair:
    # n = 4, alpha = 0.9 / (0.9 + 0.4) = 9/13, so rho_b1 = 13/22 and rho_s1 = 9/22.
    market = _market(
        {"b0": 0.25, "b1": 1.0}, {"s0": 0.5, "s1": 0.0}, (("b0", "s0"), ("b1", "s1")), delta=0.9
    )
    equilibrium = solve(market, method=method)
    assert_all_close(equilibrium.rho, {"b0": 0.25, "s0": 0.5, "b1": 13 / 22, "s1": 9 / 22}, TOL)
    assert equilibrium.pp["b0"] is None
    assert equilibrium.pp["s0"] is None
    assert equilibrium.dummies == ("b0", "s0")
    assert set(equilibrium.proposals) == {"b1", "s1"}


@pytest.mark.parametrize("method", METHODS)
def test_market_w_matches_talamas_figure_3(method: Method):
    # Figure 3 prints prices rounded to integers, so they are good to 0.5.
    equilibrium = solve(talamas_w(delta=0.98).build(run_seed=0), method=method)
    assert_all_close(
        {a: equilibrium.rho[a] for a in ("b1", "s1", "b2", "s2")},
        {"b1": 52.0, "s1": 48.0, "b2": 41.0, "s2": 39.0},
        0.5,
    )
    assert dict(equilibrium.pp) == {"b1": "s1", "s1": "b1", "b2": "s2", "s2": "b2", "b3": "s2"}
    assert equilibrium.proposals["b3"] == Proposal(receiver="s2", price=equilibrium.rho["s2"])


@pytest.mark.parametrize("method", METHODS)
def test_market_without_gains_from_trade_has_only_dummies(method: Method):
    market = _market({"b0": 0.25}, {"s0": 0.5}, (("b0", "s0"),), delta=0.9)
    equilibrium = solve(market, method=method)
    assert dict(equilibrium.rho) == {"b0": 0.25, "s0": 0.5}
    assert equilibrium.dummies == ("b0", "s0")
    assert not equilibrium.proposals


@settings(max_examples=150, deadline=None)
@given(market=random_markets(7, link_probability=0.6))
def test_algorithm_a_agrees_with_value_iteration(market: BuyerSellerMarket):
    exact = solve(market, method="algorithm_a")
    iterated = solve(market, method="value_iteration")
    assert_all_close(exact.z, iterated.z, TOL)
    assert exact.pp == iterated.pp


def test_algorithm_a_is_the_default_method():
    market = talamas_w(delta=0.98).build(run_seed=0)
    assert solve(market) == solve(market, method="algorithm_a")


def test_value_iteration_refuses_a_discount_factor_too_close_to_one():
    # 1 - chi = (1 - delta) / (1 - delta + delta / 2) is about 2e-9, so reaching the
    # 1e-12 bound takes about 1.4e10 sweeps.
    market = _market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),), delta=1 - 1e-9)
    with pytest.raises(ValueError, match="use method='algorithm_a'"):
        solve(market, method="value_iteration")


@pytest.mark.parametrize("method", METHODS)
def test_a_gain_indistinguishable_from_zero_is_no_reason_to_trade(method: Method):
    # Found by review: at delta = 0.9, n = 9 (chi = 1/2), b4 and s3 are mutually preferred
    # with z_b4 = z_s3 = (1/2)(0.6 - 0.2) = 0.2. That leaves b0 (with s3), s0 and s2 (with
    # b4) exactly zero gains, and b2's links have zero surplus. Ties broken toward a
    # trading partner once made s0 propose to the dummy b2.
    market = _market(
        {"b0": 0.4, "b1": 1.0, "b2": 0.6, "b3": 0.2, "b4": 0.8},
        {"s0": 0.6, "s1": 0.2, "s2": 0.6, "s3": 0.2},
        (
            ("b0", "s2"),
            ("b0", "s3"),
            ("b2", "s0"),
            ("b2", "s2"),
            ("b3", "s2"),
            ("b3", "s3"),
            ("b4", "s0"),
            ("b4", "s2"),
            ("b4", "s3"),
        ),
    )
    equilibrium = solve(market, method=method)
    assert {i: j for i, j in equilibrium.pp.items() if j is not None} == {"b4": "s3", "s3": "b4"}
    assert equilibrium.components == (("b4", "s3"),)
    assert_all_close(
        equilibrium.rho,
        {**{a: market.type_of(a) for a in market.agents}, "b4": 0.6, "s3": 0.4},
        TOL,
    )
    assert equilibrium.ties == (
        NearTie("b0", (None, "s3")),
        NearTie("b2", (None, "s0", "s2")),
        NearTie("s0", (None, "b2", "b4")),
        NearTie("s2", (None, "b2", "b4")),
    )


@pytest.mark.parametrize("method", METHODS)
def test_a_small_true_margin_decides_against_the_smaller_id(method: Method):
    # b0 (value 1) can sell to s0 (cost 1e-10) or s1 (cost 0). Each seller's only partner is
    # b0, so b0's gains differ by (1 - chi)(Sigma_1 - Sigma_0) = 2.5e-11 (chi = 3/4): above
    # the resolution, below the report margin.
    market = _market(
        {"b0": 1.0}, {"s0": 1e-10, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")), delta=0.9
    )
    equilibrium = solve(market, method=method)
    assert equilibrium.pp["b0"] == "s1"
    assert equilibrium.ties == (NearTie("b0", ("s0", "s1")),)
