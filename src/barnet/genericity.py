"""Genericity report: the ties in a market that break Talamàs's Assumption 1.1.

Talamàs (2019, Assumption 1.1) requires that buyers' values are distinct, sellers' costs
are distinct, the Nash prices (v_b + c_s) / 2 of different buyer-seller pairs are
distinct, and no Nash price equals any value or cost. Pairs are all buyer-seller pairs,
linked or not, as in the paper. Under it, preferred partners are unique and each
component of the preferred-partner network has one mutually preferred pair. The report
lists every violation within a tolerance, and separately the isolated agents. It never
repairs them (decision D-T5).
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from barnet.market import BuyerSellerMarket

type TieKind = Literal[
    "equal-values", "equal-costs", "equal-nash-prices", "nash-price-equals-type"
]


@dataclass(frozen=True)
class Tie:
    """One violation of genericity and the agents involved.

    ``agents`` is two buyers or two sellers for equal values or costs; ``(b, s, b', s')``
    for equal Nash prices; ``(b, s, agent)`` for a Nash price equal to an agent's type.

    Parameters
    ----------
    kind
        Which genericity condition the tie breaks.
    agents
        The agents involved, as described above.
    """

    kind: TieKind
    agents: tuple[str, ...]


@dataclass(frozen=True)
class GenericityReport:
    """The ties breaking Assumption 1.1 in a market, and its agents without links.

    Parameters
    ----------
    ties
        Every tie found; empty if the market is generic.
    isolated
        The agents without links.
    """

    ties: tuple[Tie, ...]
    isolated: tuple[str, ...]

    @property
    def is_generic(self) -> bool:
        """Whether the market has no ties (isolated agents do not break genericity)."""
        return not self.ties


def genericity_report(market: BuyerSellerMarket, atol: float = 1e-9) -> GenericityReport:
    """Report every tie in ``market`` that breaks Assumption 1.1, and its isolated agents.

    Two numbers tie when they differ by at most ``atol``. The default suits types
    normalized to [0, 1] (``docs/notation.md``): it is far above the rounding error
    of a sum of two such floats (about 1e-16) and far below the gaps between
    continuously drawn types. Scale it with the types otherwise. Integer-valued types,
    as in Talamàs's examples, give exact floating-point Nash prices, so their ties are
    found exactly. Cost grows with the number of buyer-seller pairs, ``n_b * n_s``.

    Parameters
    ----------
    market
        The market to check.
    atol
        The absolute tolerance within which two numbers tie.

    Returns
    -------
    GenericityReport
        The ties and the isolated agents.
    """
    ties: list[Tie] = []
    by_side: tuple[tuple[TieKind, Mapping[str, float]], ...] = (
        ("equal-values", market.v),
        ("equal-costs", market.c),
    )
    for kind, types in by_side:
        entries = sorted((x, (agent,)) for agent, x in types.items())
        ties += [Tie(kind, pair) for pair in _close(entries, atol)]
    prices = sorted(
        ((market.v[b] + market.c[s]) / 2, (b, s)) for b in market.buyers for s in market.sellers
    )
    ties += [Tie("equal-nash-prices", pair) for pair in _close(prices, atol)]
    types = sorted((x, (a,)) for a, x in (*market.v.items(), *market.c.items()))
    ties += [Tie("nash-price-equals-type", pair) for pair in _cross(prices, types, atol)]
    isolated = tuple(a for a in market.agents if not market.neighbors(a))
    return GenericityReport(ties=tuple(ties), isolated=isolated)


type Entry = tuple[float, tuple[str, ...]]


def _close(entries: Sequence[Entry], atol: float) -> Iterator[tuple[str, ...]]:
    """Yield the agents of every two entries within ``atol``; ``entries`` must be sorted."""
    for i, (x, first) in enumerate(entries):
        for j in range(i + 1, len(entries)):
            y, second = entries[j]
            if y - x > atol:
                break
            yield first + second if first <= second else second + first


def _cross(
    left: Sequence[Entry], right: Sequence[Entry], atol: float
) -> Iterator[tuple[str, ...]]:
    """Yield the agents of every left entry within ``atol`` of a right entry (both sorted)."""
    start = 0
    for x, first in left:
        while start < len(right) and right[start][0] < x - atol:
            start += 1
        for j in range(start, len(right)):
            y, second = right[j]
            if y - x > atol:
                break
            yield first + second
