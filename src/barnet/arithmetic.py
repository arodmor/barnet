"""The arithmetic of a run: floating point, or exact fractions (``barnet.exact``).

A :class:`Numbers` bundles what agents and the evaluator need to work in one arithmetic:
reading a float input, adding numbers up, solving the market, and the proposer
probabilities. Code written against ``Numbers[N]`` runs unchanged in both.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from barnet.exact import exact_q, simplest_fraction
from barnet.market import BuyerSellerMarket
from barnet.talamas import CutoffSystem, Equilibrium, market_system, solve


@dataclass(frozen=True)
class Numbers[N: (float, Fraction)]:
    """The operations of one arithmetic.

    ``read`` turns a float input into a number, ``total`` adds numbers up (correctly
    rounded in floating point), ``solve`` computes the market's equilibrium, ``system``
    gives the market's cutoff system, and ``proposer_probabilities`` gives its q.

    Parameters
    ----------
    read
        Turns a float input into a number of this arithmetic.
    total
        Adds numbers up (correctly rounded in floating point).
    solve
        Computes a market's equilibrium in this arithmetic.
    system
        Gives a market's cutoff system in this arithmetic.
    proposer_probabilities
        Gives a market's proposer probabilities q in this arithmetic.
    """

    read: Callable[[float], N]
    total: Callable[[Iterable[N]], N]
    solve: Callable[[BuyerSellerMarket], Equilibrium[N]]
    system: Callable[[BuyerSellerMarket], CutoffSystem[N]]
    proposer_probabilities: Callable[[BuyerSellerMarket], Mapping[str, N]]


def _exact_total(numbers: Iterable[Fraction]) -> Fraction:
    return sum(numbers, Fraction(0))


def _solve_exact(market: BuyerSellerMarket) -> Equilibrium[Fraction]:
    return solve(market, arithmetic="exact")


def _market_q(market: BuyerSellerMarket) -> Mapping[str, float]:
    return market.q


def _float_system(market: BuyerSellerMarket) -> CutoffSystem[float]:
    return market_system(market)


def _exact_system(market: BuyerSellerMarket) -> CutoffSystem[Fraction]:
    return market_system(market, "exact")


FLOAT: Numbers[float] = Numbers(
    read=float,
    total=math.fsum,
    solve=solve,
    system=_float_system,
    proposer_probabilities=_market_q,
)
EXACT: Numbers[Fraction] = Numbers(
    read=simplest_fraction,
    total=_exact_total,
    solve=_solve_exact,
    system=_exact_system,
    proposer_probabilities=exact_q,
)
