"""Structure of the finite-δ equilibrium (Talamàs 2019, Props 2.3-2.5) and its ties."""

from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.market import BuyerSellerMarket
from barnet.talamas import Equilibrium, NearTie, solve
from tests.markets import hand_market, market_with_profitable_neighbors, random_market

# Algorithm A's cutoffs are exact up to a few ulps at type scale 1.
TOL = 1e-12
DELTA = 0.95


def _random_market(seed: int, n_b: int, n_s: int) -> BuyerSellerMarket:
    return random_market(seed, n_b, n_s, delta=DELTA, link_probability=0.6)


def _alpha(market: BuyerSellerMarket) -> float:
    return DELTA / (DELTA + (1 - DELTA) * market.n)


def _best_partner(market: BuyerSellerMarket, agent: str) -> str | None:
    """Talamàs Def. 2.1: a buyer's lowest-cost neighbor, a seller's highest-value one."""
    neighbors = market.neighbors(agent)
    if not neighbors:
        return None
    if market.side(agent) == "buyer":
        return min(neighbors, key=lambda s: market.c[s])
    return max(neighbors, key=lambda b: market.v[b])


def _best_price(market: BuyerSellerMarket, agent: str) -> float | None:
    """The agent's cutoff if she bargained alone with her best partner (Cor. 2.1)."""
    partner = _best_partner(market, agent)
    if partner is None or market.surplus(agent, partner) <= 0:
        return None
    alpha = _alpha(market)
    own = market.v[agent] if market.side(agent) == "buyer" else market.c[agent]
    other = market.c[partner] if market.side(agent) == "buyer" else market.v[partner]
    return (own + alpha * other) / (1 + alpha)


MARKETS = st.builds(
    _random_market, seed=st.integers(0, 10**6), n_b=st.integers(1, 7), n_s=st.integers(1, 7)
)


@settings(max_examples=150, deadline=None)
@given(market=MARKETS)
def test_each_component_has_exactly_one_mutually_preferred_pair(market: BuyerSellerMarket):
    equilibrium = solve(market)
    for component in equilibrium.components:
        pairs = [pair for pair in equilibrium.mutual_pairs if pair[0] in component]
        assert len(pairs) == 1, f"component {component} has pairs {pairs}"


@settings(max_examples=150, deadline=None)
@given(market=MARKETS)
def test_best_prices_bound_cutoffs(market: BuyerSellerMarket):
    equilibrium = solve(market)
    for agent in market.agents:
        best = _best_price(market, agent)
        if best is None:
            continue
        if market.side(agent) == "buyer":
            assert best <= equilibrium.rho[agent] + TOL
        else:
            assert best >= equilibrium.rho[agent] - TOL


@settings(max_examples=150, deadline=None)
@given(
    market=st.builds(
        market_with_profitable_neighbors,
        seed=st.integers(0, 10**6),
        n_b=st.integers(1, 7),
        n_s=st.integers(1, 7),
    )
)
def test_extreme_best_prices_are_the_extreme_cutoffs(market: BuyerSellerMarket):
    # Prop. 2.5 and Cor. 2.2, under Talamàs's standing assumption (§1.1) that every agent
    # has a neighbor she can trade with profitably.
    equilibrium = solve(market)
    top_buyer_best = max(p for b in market.buyers if (p := _best_price(market, b)) is not None)
    bottom_seller_best = min(
        p for s in market.sellers if (p := _best_price(market, s)) is not None
    )
    assert abs(max(equilibrium.rho[b] for b in market.buyers) - top_buyer_best) <= TOL
    assert abs(min(equilibrium.rho[s] for s in market.sellers) - bottom_seller_best) <= TOL


def _symmetric_market() -> BuyerSellerMarket:
    return hand_market({"b0": 1.0}, {"s0": 0.0, "s1": 0.0}, (("b0", "s0"), ("b0", "s1")))


def test_symmetric_choice_is_reported_and_broken_by_agent_id():
    first, second = (
        solve(_symmetric_market()),
        solve(_symmetric_market(), method="value_iteration"),
    )
    for equilibrium in (first, second):
        assert equilibrium.ties == (NearTie("b0", ("s0", "s1")),)
        assert equilibrium.pp["b0"] == "s0"
        assert equilibrium.mutual_pairs == (("b0", "s0"),)
        assert equilibrium.components == (("b0", "s0", "s1"),)


def test_dummies_belong_to_no_component():
    market = hand_market(
        {"b0": 0.25, "b1": 1.0}, {"s0": 0.5, "s1": 0.0}, (("b0", "s0"), ("b1", "s1"))
    )
    equilibrium: Equilibrium[float] = solve(market)
    assert equilibrium.components == (("b1", "s1"),)
    assert equilibrium.ties == ()
