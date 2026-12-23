"""Finite-δ and limit solvers agree, and the paper's comparative statics hold (§3)."""

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from barnet.market import BipartiteNetwork, BuyerSellerMarket
from barnet.talamas import LimitDecomposition, NearTie, solve, solve_limit
from tests.markets import hand_market, market_with_profitable_neighbors, random_market

# Close enough to 1 for the limit structure (Prop. 3.1) on these small markets, and far
# enough that its margins, which shrink like 1 - alpha, stay above the solver's
# resolution: probing 400 markets of 10-24 agents, the first finite-delta choices left
# to agent ids appear at 1 - 1e-11.
NEAR_ONE = (1 - 1e-7, 1 - 1e-9)
# Rounding slack for comparing prices computed by different routes, at type scale 1.
ROUNDING = 1e-12


def _random_market(seed: int, n_b: int, n_s: int, delta: float = 0.95) -> BuyerSellerMarket:
    return random_market(seed, n_b, n_s, delta=delta)


SIZES = {"seed": st.integers(0, 10**6), "n_b": st.integers(1, 8), "n_s": st.integers(1, 8)}


@pytest.mark.parametrize("delta", NEAR_ONE)
@settings(max_examples=200, deadline=None)
@given(**SIZES)
def test_components_near_delta_one_are_the_limit_submarkets(
    delta: float, seed: int, n_b: int, n_s: int
):
    market = _random_market(seed, n_b, n_s, delta=delta)
    equilibrium, limit = solve(market), solve_limit(market)
    assert set(equilibrium.components) == {s.agents for s in limit.submarkets}
    assert set(equilibrium.dummies) == set(limit.dummies)
    assert set(equilibrium.mutual_pairs) == {s.pair for s in limit.submarkets}


@pytest.mark.parametrize("delta", NEAR_ONE)
@settings(max_examples=200, deadline=None)
@given(**SIZES)
def test_cutoffs_near_delta_one_lie_close_to_their_submarket_price(
    delta: float, seed: int, n_b: int, n_s: int
):
    # rho_i - p = (1 - alpha)(t_i - p) + alpha (rho_pp(i) - p) along a preferred-partner
    # chain, so |rho_i - p| <= (1 - alpha**(d + 1)) R <= n (1 - alpha) R, where R is the
    # largest gap between a member's type t and the submarket price p.
    market = _random_market(seed, n_b, n_s, delta=delta)
    equilibrium, limit = solve(market), solve_limit(market)
    alpha = delta / (delta + (1 - delta) * market.n)
    for submarket in limit.submarkets:
        gap = max(abs(market.type_of(a) - submarket.price) for a in submarket.agents)
        bound = market.n * (1 - alpha) * gap + ROUNDING
        for agent in submarket.agents:
            assert abs(equilibrium.rho[agent] - submarket.price) <= bound


def _with_link(market: BuyerSellerMarket, link: tuple[str, str]) -> BuyerSellerMarket:
    network = BipartiteNetwork(market.buyers, market.sellers, (*market.links, link))
    return BuyerSellerMarket(network, market.v, market.c, market.delta)


def _limit_cutoff(limit: LimitDecomposition, market: BuyerSellerMarket, agent: str) -> float:
    """An agent's cutoff as δ → 1: her submarket's price, or her own type as a dummy."""
    for submarket in limit.submarkets:
        if agent in submarket.agents:
            return submarket.price
    return market.type_of(agent)


def _price_range(limit: LimitDecomposition) -> float:
    prices = [s.price for s in limit.submarkets]
    return max(prices) - min(prices) if prices else 0.0


@settings(max_examples=200, deadline=None)
@given(**SIZES, pick=st.integers(0, 10**6))
def test_adding_a_link_never_widens_the_price_range(seed: int, n_b: int, n_s: int, pick: int):
    # Talamàs Cor. 3.2, under his standing assumption that every agent has a profitable
    # neighbor. Without it the corollary fails: linking two dummies can open a new
    # submarket (e.g. seed 209, 3 x 3 random bipartite: the range grows from 0 to 0.35).
    market = market_with_profitable_neighbors(seed, n_b, n_s)
    missing = [(b, s) for b in market.buyers for s in market.sellers if (b, s) not in market.links]
    assume(missing)
    denser = _with_link(market, missing[pick % len(missing)])
    assert _price_range(solve_limit(denser)) <= _price_range(solve_limit(market)) + ROUNDING


@settings(max_examples=200, deadline=None)
@given(**SIZES, pick=st.integers(0, 10**6))
def test_a_new_link_never_hurts_the_agents_it_links(seed: int, n_b: int, n_s: int, pick: int):
    # Talamàs Cor. 3.6: a buyer's limit cutoff never rises, a seller's never falls.
    market = _random_market(seed, n_b, n_s)
    missing = [(b, s) for b in market.buyers for s in market.sellers if (b, s) not in market.links]
    assume(missing)
    buyer, seller = missing[pick % len(missing)]
    denser = _with_link(market, (buyer, seller))
    before, after = solve_limit(market), solve_limit(denser)
    assert _limit_cutoff(after, denser, buyer) <= _limit_cutoff(before, market, buyer) + ROUNDING
    assert _limit_cutoff(after, denser, seller) >= _limit_cutoff(before, market, seller) - ROUNDING


def test_a_margin_below_the_report_margin_still_decides_near_delta_one():
    # Found by review: at delta = 1 - 1e-7, s4's gains from b3 and b4 differ by 8.4e-10.
    # An absolute tie tolerance of 1e-9 once sent s4 to b3 by id, splitting the limit
    # submarket {b3, b4, b10, s4, s5}.
    market = hand_market(
        {
            "b0": 0.20677273612287106,
            "b1": 0.5790024714143083,
            "b2": 0.06065187457164556,
            "b3": 0.8301413123113954,
            "b4": 0.9286113605654648,
            "b5": 0.7159222116069985,
            "b6": 0.28864314970473703,
            "b7": 0.4432172590129989,
            "b8": 0.1526103165853776,
            "b9": 0.7054413508224567,
            "b10": 0.7757080904859652,
        },
        {
            "s0": 0.8167946442358617,
            "s1": 0.664018784359078,
            "s2": 0.45608297536491627,
            "s3": 0.09590295080118971,
            "s4": 0.3310942543898142,
            "s5": 0.2331172279592636,
        },
        (
            ("b0", "s0"),
            ("b0", "s4"),
            ("b1", "s0"),
            ("b1", "s2"),
            ("b1", "s3"),
            ("b1", "s4"),
            ("b1", "s5"),
            ("b2", "s0"),
            ("b2", "s1"),
            ("b2", "s5"),
            ("b3", "s1"),
            ("b3", "s4"),
            ("b4", "s4"),
            ("b4", "s5"),
            ("b5", "s3"),
            ("b5", "s4"),
            ("b6", "s1"),
            ("b6", "s2"),
            ("b6", "s3"),
            ("b7", "s0"),
            ("b7", "s1"),
            ("b7", "s2"),
            ("b7", "s3"),
            ("b8", "s0"),
            ("b9", "s1"),
            ("b9", "s2"),
            ("b9", "s3"),
            ("b10", "s1"),
            ("b10", "s5"),
        ),
        delta=1 - 1e-7,
    )
    equilibrium, limit = solve(market), solve_limit(market)
    assert equilibrium.pp["s4"] == "b4"
    assert NearTie("s4", ("b3", "b4")) in equilibrium.ties
    assert set(equilibrium.components) == {s.agents for s in limit.submarkets}
