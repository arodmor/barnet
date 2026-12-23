"""Limit decomposition of Talamàs (2019, §3): submarkets as frictions vanish."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.examples import talamas_m_double_prime, talamas_m_prime, talamas_w
from barnet.market import BuyerSellerMarket
from barnet.talamas import LimitDecomposition, LimitSide, LimitTie, solve_limit
from tests.markets import hand_market as _hand_market
from tests.markets import random_market

# Limit prices are Nash prices (v + c) / 2 of the given types, correct to an ulp. Two
# equal limit best prices come from the same pair and are bitwise equal, so any
# tolerance between rounding and the solver's resolution (4e-12) gives the same verdict.
TOL = 1e-12


def _submarkets(
    decomposition: LimitDecomposition,
) -> list[tuple[set[str], float, tuple[str, str]]]:
    return [(set(s.agents), s.price, s.pair) for s in decomposition.submarkets]


@pytest.mark.parametrize("side", ["buyers", "sellers"])
def test_market_w_splits_into_two_submarkets(side: LimitSide):
    # Talamàs §3.1: {b1, s1} at (100 + 0)/2 = 50 and {b2, b3, s2} at (60 + 20)/2 = 40.
    decomposition = solve_limit(talamas_w(delta=0.98).build(run_seed=0), side=side)
    assert _submarkets(decomposition) == [
        ({"b1", "s1"}, 50.0, ("b1", "s1")),
        ({"b2", "b3", "s2"}, 40.0, ("b2", "s2")),
    ]
    assert not decomposition.law_of_one_price
    assert decomposition.dummies == ()


@pytest.mark.parametrize("side", ["buyers", "sellers"])
def test_market_m_prime_splits_into_two_submarkets(side: LimitSide):
    # Talamàs Figure 5 (left): {s0, b0} at 65 and {s1, b1, s2, b2, s3} at 55.
    decomposition = solve_limit(talamas_m_prime(delta=0.9).build(run_seed=0), side=side)
    assert _submarkets(decomposition) == [
        ({"b0", "s0"}, 65.0, ("b0", "s0")),
        ({"b1", "b2", "s1", "s2", "s3"}, 55.0, ("b1", "s1")),
    ]


@pytest.mark.parametrize("side", ["buyers", "sellers"])
def test_adding_b0_s1_creates_a_third_submarket(side: LimitSide):
    # Talamàs Figure 5 (right): {s0, b0, s1} at 65, {b1, s2} at 60 and {b2, s3} at 56.
    decomposition = solve_limit(talamas_m_double_prime(delta=0.9).build(run_seed=0), side=side)
    assert _submarkets(decomposition) == [
        ({"b0", "s0", "s1"}, 65.0, ("b0", "s0")),
        ({"b1", "s2"}, 60.0, ("b1", "s2")),
        ({"b2", "s3"}, 56.0, ("b2", "s3")),
    ]


def test_best_partners_and_limit_best_prices_follow_definition_3_2():
    decomposition = solve_limit(talamas_w(delta=0.98).build(run_seed=0))
    assert dict(decomposition.bp) == {"b1": "s1", "b2": "s2", "b3": "s1", "s1": "b1", "s2": "b2"}
    assert dict(decomposition.limit_best_price) == {
        "b1": 50.0,
        "b2": 40.0,
        "b3": 25.0,
        "s1": 50.0,
        "s2": 40.0,
    }


MARKETS = st.builds(
    random_market, seed=st.integers(0, 10**6), n_b=st.integers(1, 8), n_s=st.integers(1, 8)
)


@settings(max_examples=200, deadline=None)
@given(market=MARKETS)
def test_buyer_side_and_seller_side_give_the_same_decomposition(market: BuyerSellerMarket):
    # Talamàs footnote 8: the seller-side algorithm finds the same submarkets bottom up.
    from_buyers = solve_limit(market, side="buyers")
    from_sellers = solve_limit(market, side="sellers")
    assert from_buyers.submarkets == from_sellers.submarkets
    assert from_buyers.dummies == from_sellers.dummies


@settings(max_examples=200, deadline=None)
@given(market=MARKETS)
def test_law_of_one_price_matches_corollary_3_3(market: BuyerSellerMarket):
    # Cor. 3.3: one price iff the highest buyer limit best price equals the lowest seller
    # limit best price, over agents with a profitable neighbor.
    decomposition = solve_limit(market)
    buyers = [decomposition.limit_best_price[b] for b in market.buyers if decomposition.bp[b]]
    sellers = [decomposition.limit_best_price[s] for s in market.sellers if decomposition.bp[s]]
    if not buyers:
        assert decomposition.submarkets == ()
        return
    criterion = abs(max(buyers) - min(sellers)) <= TOL
    assert decomposition.law_of_one_price == criterion


def test_heterogeneous_discount_factors_are_rejected():
    market = talamas_w(delta=0.98).build(run_seed=0)
    delta = {**market.delta, "b1": 0.9}
    heterogeneous = BuyerSellerMarket(market.network, market.v, market.c, delta)
    with pytest.raises(ValueError, match="common discount factor and uniform proposer"):
        solve_limit(heterogeneous)


def test_non_uniform_proposer_probabilities_are_rejected():
    market = talamas_w(delta=0.98).build(run_seed=0)
    q = {a: (0.4 if a == "b1" else 0.15) for a in market.agents}
    skewed = BuyerSellerMarket(market.network, market.v, market.c, market.delta, q)
    with pytest.raises(ValueError, match="common discount factor and uniform proposer"):
        solve_limit(skewed)


def test_buyers_tied_to_open_a_submarket_are_reported_and_split_by_id():
    # b0 and b1 both have limit best price (1 + 0) / 2 = 0.5 with s0.
    market = _hand_market({"b0": 1.0, "b1": 1.0}, {"s0": 0.0}, (("b0", "s0"), ("b1", "s0")))
    decomposition = solve_limit(market)
    assert LimitTie("extreme-agent", ("b0", "b1")) in decomposition.ties
    assert decomposition.submarkets[0].pair == ("b0", "s0")


def test_cost_equal_to_the_submarket_price_is_reported_and_left_out():
    # The submarket {b0, s0} trades at 0.5; s1's cost is exactly 0.5, so it cannot join.
    market = _hand_market({"b0": 1.0}, {"s0": 0.0, "s1": 0.5}, (("b0", "s0"), ("b0", "s1")))
    decomposition = solve_limit(market)
    assert LimitTie("threshold", ("s1", "b0", "s0")) in decomposition.ties
    assert decomposition.dummies == ("s1",)


def test_equally_good_best_partners_are_reported_and_split_by_id():
    market = _hand_market({"b0": 1.0}, {"s0": 0.0, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")))
    decomposition = solve_limit(market)
    assert LimitTie("best-partner", ("b0", "s0", "s1")) in decomposition.ties
    assert decomposition.bp["b0"] == "s0"
    assert decomposition.submarkets[0].pair == ("b0", "s0")


@pytest.mark.parametrize("side", ["buyers", "sellers"])
def test_a_small_true_margin_decides_which_buyer_opens(side: LimitSide):
    # b1's value exceeds b0's by 2e-10: above the resolution, so b1 opens the submarket,
    # and within the report margin, so the comparison is reported.
    market = _hand_market(
        {"b0": 1.0, "b1": 1.0 + 2e-10}, {"s0": 0.0}, (("b0", "s0"), ("b1", "s0"))
    )
    decomposition = solve_limit(market, side=side)
    assert decomposition.submarkets[0].pair == ("b1", "s0")
    assert decomposition.ties


def test_each_close_comparison_is_reported_once():
    market = _hand_market({"b0": 1.0}, {"s0": 0.0, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")))
    ties = solve_limit(market).ties
    assert len(ties) == len(set(ties))


@pytest.mark.parametrize("side", ["buyers", "sellers"])
def test_a_buyer_joins_only_a_submarket_she_is_linked_to(side: LimitSide):
    # Every agent has a profitable neighbor. b0 (0.92) is linked only to s1, whose
    # submarket with b1 trades at 0.95, above her value. Def. 3.3 read literally would put
    # her into {b2, s2} (price 0.5), since her limit best price there is her own type; she
    # has no link to it, and the finite-delta equilibrium makes her a dummy.
    market = _hand_market(
        {"b0": 0.92, "b1": 1.0, "b2": 0.6},
        {"s1": 0.9, "s2": 0.4},
        (("b0", "s1"), ("b1", "s1"), ("b2", "s2")),
    )
    decomposition = solve_limit(market, side=side)
    assert _submarkets(decomposition) == [
        ({"b1", "s1"}, 0.95, ("b1", "s1")),
        ({"b2", "s2"}, 0.5, ("b2", "s2")),
    ]
    assert decomposition.dummies == ("b0",)
