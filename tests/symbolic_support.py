"""Shared checks for the symbolic-mode tests: points in the type box and exact comparisons."""

from fractions import Fraction

from sympy import Expr, cancel

from barnet.agents import Population
from barnet.evaluator import evaluate_market
from barnet.market import BuyerSellerMarket
from barnet.rng import stream
from barnet.symbolic import SymbolicEvaluation, type_symbol
from tests.markets import hand_market


def same(a: Expr, b: Expr) -> bool:
    """Whether two expressions are equal as rational functions."""
    return cancel(a - b) == 0


def box_points(market: BuyerSellerMarket, seed: int, count: int) -> list[dict[str, float]]:
    """Types drawn uniformly from [0, 1] in steps of 1/100: short decimals, read exactly
    in exact mode, and on a grid coarse enough that type ties occur."""
    rng = stream(seed, "type-box")
    return [{a: float(rng.integers(0, 101)) / 100 for a in market.agents} for _ in range(count)]


def agrees_at(
    result: SymbolicEvaluation,
    market: BuyerSellerMarket,
    population: Population,
    types: dict[str, float],
) -> bool | None:
    """Compare the symbolic evaluation at ``types`` with an exact evaluation there.

    Returns ``None`` when the point is outside the region (nothing is claimed there).
    Compares offers (receiver, price, answer), the three masses, and the mean and
    variance of transaction prices.
    """
    values = {type_symbol(a, market.side(a)): Fraction(str(t)) for a, t in types.items()}
    if not result.in_region(values):
        return None
    moved = hand_market(
        {b: types[b] for b in market.buyers},
        {s: types[s] for s in market.sellers},
        market.links,
        delta=market.delta[market.agents[0]],
    )
    exact = evaluate_market(moved, population, arithmetic="exact")
    for agent, offer in exact.offers.items():
        symbolic = result.offers[agent]
        if (offer is None) != (symbolic is None):
            return False
        if (
            offer is not None
            and symbolic is not None
            and (
                symbolic.receiver != offer.receiver
                or result.at(symbolic.price, values) != offer.price
                or symbolic.accepted != offer.accepted
            )
        ):
            return False
    masses = (result.trade_mass, result.rejection_mass, result.idle_mass)
    if masses != (exact.trade_mass, exact.rejection_mass, exact.idle_mass):
        return False
    prices = exact.transaction_prices
    if result.mean is None or prices.mean is None:
        return result.mean is None and prices.mean is None
    assert result.variance is not None
    return (result.at(result.mean, values), result.at(result.variance, values)) == (
        prices.mean,
        prices.variance,
    )
