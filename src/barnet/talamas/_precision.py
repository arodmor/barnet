"""How the Talamàs solvers decide close comparisons, and which ones they report (D-T5).

Two margins, both relative to the market's type scale (its largest absolute value or
cost), are kept apart:

- the **resolution**: options whose scores differ by at most this are indistinguishable
  at the solvers' accuracy. Among them, the smallest agent id wins, with not trading
  before any partner. Otherwise the truly best option wins, however small its lead.
- the **report margin**: options within this of the best are reported as near-ties, so
  that a result resting on a close comparison is visible. Reporting never changes the
  decision.

The resolution follows from the accuracy of the surpluses z. Value iteration stops when
every z is within ``VALUE_ITERATION_TOLERANCE`` of the fixed point; a gain
Sigma(i, j) - z_j inherits that error, a difference of two gains twice it, and the
resolution doubles that again for rounding. Algorithm A is exact to a few ulps per
step over at most n steps, provided 1 - chi is computed without cancellation (it is).

Near delta = 1 the true margins between options shrink like 1 - chi, about n(1 - delta).
Once they fall below the resolution (from about 1 - delta = 1e-11 in markets of 10-25
agents), choices are left to agent ids, and all of them fall within the report margin.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Self

from barnet.market import BuyerSellerMarket

VALUE_ITERATION_TOLERANCE = 1e-12
RESOLUTION = 4 * VALUE_ITERATION_TOLERANCE
REPORT_MARGIN = 1e-9


def type_scale(types: Iterable[float | Fraction]) -> float:
    """Return the largest absolute value or cost among ``types`` (1 if all are 0)."""
    largest = float(max(abs(t) for t in types))
    # All types zero means every surplus is zero, and any positive scale will do.
    return largest if largest > 0 else 1.0


@dataclass(frozen=True)
class Precision:
    """The absolute resolution and report margin of one solve."""

    resolution: float | Fraction
    report_margin: float | Fraction

    @classmethod
    def of(cls, market: BuyerSellerMarket) -> Self:
        """Return the floating-point margins, scaled to ``market``'s types."""
        return cls.for_scale(type_scale(market.type_of(a) for a in market.agents))

    @classmethod
    def for_scale(cls, scale: float) -> Self:
        """Return the floating-point margins for types of size ``scale``."""
        return cls(resolution=RESOLUTION * scale, report_margin=REPORT_MARGIN * scale)

    @classmethod
    def exact(cls) -> Self:
        """Exact mode: only equal scores are indistinguishable, and only they are reported.

        The margins are the fraction 0: subtracting a float 0.0 would turn fractions
        back into floats.
        """
        return cls(resolution=Fraction(0), report_margin=Fraction(0))

    def best[O: str | None, N: (float, Fraction)](
        self, scores: Mapping[O, N]
    ) -> tuple[O, tuple[O, ...]]:
        """Return the best option and the options near it, in id order.

        The best option is the one with the highest score, or, among options
        indistinguishable from it, the first in id order (``None`` first). The near
        options are those within the report margin of the highest score.
        """
        top = max(scores.values())
        ordered = sorted(scores, key=_id_order)
        chosen = next(o for o in ordered if scores[o] >= top - self.resolution)
        near = tuple(o for o in ordered if scores[o] >= top - self.report_margin)
        return chosen, near

    def exceeds(self, x: float, y: float) -> bool:
        """Whether ``x`` is above ``y`` by more than the resolution."""
        return x - y > self.resolution

    def near(self, x: float, y: float) -> bool:
        """Whether ``x`` and ``y`` are within the report margin of each other."""
        return abs(x - y) <= self.report_margin


def _id_order(option: str | None) -> tuple[bool, str]:
    return (option is not None, option or "")
