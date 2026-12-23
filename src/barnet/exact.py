"""Exact mode: reading floating-point inputs as fractions.

A float stands for every real that rounds to it. Exact mode reads it as the simplest of
those, the fraction with the smallest denominator (Stern-Brocot), so that 0.9 is 9/10,
0.98 is 49/50 and the uniform proposer probability 1/3 is 1/3. Short decimals keep
their decimal value: for a decimal with at most 6 digits after the point and magnitude
below 100, any other fraction with a denominator up to 10**6 is at least 1e-12 away,
farther than the float's rounding interval there.
"""

import math
from fractions import Fraction
from typing import Literal

from barnet.market import BuyerSellerMarket

type Arithmetic = Literal["float", "exact"]


def simplest_fraction(x: float) -> Fraction:
    """Return the fraction with the smallest denominator that rounds to ``x``.

    Raises
    ------
    ValueError
        If ``x`` is not finite.
    """
    if not math.isfinite(x):
        raise ValueError(f"only finite numbers have an exact reading, got {x}")
    if x < 0:
        return -simplest_fraction(-x)
    if x == 0:
        return Fraction(0)
    # The reals that round to x lie between the midpoints to its neighbors. x itself has
    # a smaller denominator than either midpoint, so the simplest one is strictly inside.
    # The gap above x is ulp(x), which stays finite for the largest float.
    exact = Fraction(x)
    below = (exact + Fraction(math.nextafter(x, 0.0))) / 2
    above = exact + Fraction(math.ulp(x)) / 2
    return _simplest_between(below, above)


def _simplest_between(low: Fraction, high: Fraction | None) -> Fraction:
    """Return the simplest fraction in the open interval (low, high), 0 <= low < high.

    ``high = None`` means no upper bound.
    """
    whole = math.floor(low)
    if high is None or whole + 1 < high:
        return Fraction(whole + 1)
    # low and high share their integer part: recurse on the reciprocals of the remainders.
    remainder_high = high - whole
    remainder_low = low - whole
    upper = None if remainder_low == 0 else 1 / remainder_low
    return whole + 1 / _simplest_between(1 / remainder_high, upper)


def exact_q(market: BuyerSellerMarket) -> dict[str, Fraction]:
    """Return the proposer probabilities in exact mode, summing to exactly 1.

    Each is read as its simplest fraction, then all are divided by their exact sum: a
    no-op for uniform probabilities, and otherwise a correction below the 1e-9 that the
    market's validation allows.
    """
    read = {i: simplest_fraction(market.q[i]) for i in market.agents}
    total = sum(read.values(), Fraction(0))
    return {i: p / total for i, p in read.items()}
