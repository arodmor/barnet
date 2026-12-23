"""Clustering prices: exact 1-D weighted k-means and the adjusted Rand index.

**k-means in one dimension is solved exactly.** An optimal clustering of points on the
line into K groups is a segmentation of the sorted points into K contiguous runs, so a
dynamic program over the runs finds the global optimum of the weighted within-cluster
sum of squares (Wang and Song 2011, "Ckmeans.1d.dp", The R Journal 3/2, 29-33), not a
local optimum of an iterative heuristic.

**The number of clusters** is estimated as the smallest K whose within-cluster variance
is at most a share τ of the total. Ties are decided with ``barnet.rounding``.

**The adjusted Rand index** (Hubert and Arabie 1985, J. Classification 2, 193-218)
scores the agreement of two partitions, corrected for chance: 1 for identical
partitions, about 0 for independent ones.
"""

import itertools
import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from barnet.rounding import tie_tolerance


@dataclass(frozen=True)
class Segmentation:
    """A clustering of sorted atoms into contiguous runs.

    ``groups`` are half-open index ranges ``(start, stop)`` of the atoms; ``means`` their
    weighted mean prices; ``within`` the weighted within-cluster variance (weights
    normalized to sum to 1).
    """

    groups: tuple[tuple[int, int], ...]
    means: tuple[float, ...]
    within: float


def _check(prices: Sequence[float], weights: Sequence[float]) -> None:
    if len(prices) != len(weights) or not prices:
        raise ValueError("prices and weights must be non-empty and of the same length")
    if any(b <= a for a, b in itertools.pairwise(prices)):
        raise ValueError("prices must be strictly increasing (distinct atoms, sorted)")
    if any(w <= 0 for w in weights):
        raise ValueError("weights must be positive")


class _Program:
    """The dynamic program of 1-D k-means over sorted weighted atoms, one row per K.

    Row c holds, for every prefix of j atoms, the least cost of c clusters and where the
    last one starts. Rows are computed on demand, each from the previous in O(m^2).
    """

    def __init__(self, prices: Sequence[float], weights: Sequence[float]) -> None:
        _check(prices, weights)
        total = math.fsum(weights)
        self.m = len(prices)
        self._w = [0.0]
        self._wp = [0.0]
        self._wpp = [0.0]
        for wi, pi in zip((x / total for x in weights), prices, strict=True):
            self._w.append(self._w[-1] + wi)
            self._wp.append(self._wp[-1] + wi * pi)
            self._wpp.append(self._wpp[-1] + wi * pi * pi)
        # Costs equal in exact arithmetic can differ in the last bits; a candidate must
        # beat the best so far by more than rounding, so ties keep the leftmost split.
        self._tolerance = tie_tolerance(self._wpp[-1])
        self.best: list[list[float]] = [[0.0] + [math.inf] * self.m]
        self.split: list[list[int]] = [[0] * (self.m + 1)]

    def cost(self, start: int, stop: int) -> float:
        """Return the weighted sum of squared deviations of atoms ``start:stop``."""
        mass = self._w[stop] - self._w[start]
        moment = self._wp[stop] - self._wp[start]
        square = self._wpp[stop] - self._wpp[start]
        return max(0.0, square - moment * moment / mass)

    def mean(self, start: int, stop: int) -> float:
        """Return the weighted mean price of atoms ``start:stop``."""
        return (self._wp[stop] - self._wp[start]) / (self._w[stop] - self._w[start])

    def within(self, k: int) -> float:
        """Return the least within-cluster variance with ``k`` clusters."""
        while len(self.best) <= k:
            self._extend()
        return self.best[k][self.m]

    def _extend(self) -> None:
        c, previous = len(self.best), self.best[-1]
        row, split = [math.inf] * (self.m + 1), [0] * (self.m + 1)
        for j in range(c, self.m + 1):
            for start in range(c - 1, j):
                candidate = previous[start] + self.cost(start, j)
                if candidate < row[j] - self._tolerance:
                    row[j], split[j] = candidate, start
        self.best.append(row)
        self.split.append(split)

    def segmentation(self, k: int) -> "Segmentation":
        """Return the optimal segmentation into ``k`` clusters."""
        self.within(k)
        groups: list[tuple[int, int]] = []
        stop = self.m
        for c in range(k, 0, -1):
            start = self.split[c][stop]
            groups.append((start, stop))
            stop = start
        groups.reverse()
        return Segmentation(
            tuple(groups),
            tuple(self.mean(a, b) for a, b in groups),
            math.fsum(self.cost(a, b) for a, b in groups),
        )


def optimal_segmentation(
    prices: Sequence[float], weights: Sequence[float], clusters: int
) -> Segmentation:
    """Return the optimal segmentation of the weighted atoms into ``clusters`` clusters.

    The cost of a run is its weighted sum of squared deviations from its weighted mean,
    from prefix sums; the dynamic program over (clusters, last atom) is O(K m^2) for m
    atoms. Among segmentations equal up to rounding, each cluster's start is the
    smallest that attains the optimum for its prefix, so ties resolve toward earlier
    splits.

    Raises
    ------
    ValueError
        If the atoms are not sorted and distinct, a weight is not positive, or
        ``clusters`` is not between 1 and the number of atoms.
    """
    program = _Program(prices, weights)
    if not 1 <= clusters <= program.m:
        raise ValueError(
            f"the number of clusters must be between 1 and the number of atoms "
            f"({program.m}), got {clusters}"
        )
    return program.segmentation(clusters)


def estimated_k(prices: Sequence[float], weights: Sequence[float], tau: float) -> int:
    """Return the smallest K whose within-cluster variance is at most ``tau`` of the total.

    If no K below the number of atoms qualifies, the number of atoms (zero within
    variance) is returned. One dynamic program serves every K, computed only as far as
    the answer.

    Raises
    ------
    ValueError
        If ``tau`` is not in (0, 1), or the atoms are not sorted, distinct and
        positively weighted.
    """
    if not 0 < tau < 1:
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    program = _Program(prices, weights)
    total = program.within(1)
    for clusters in range(1, program.m):
        if program.within(clusters) <= tau * total + tie_tolerance(total):
            return clusters
    return program.m


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def adjusted_rand_index(first: Sequence[Hashable], second: Sequence[Hashable]) -> float:
    """Return the adjusted Rand index of two labelings of the same items.

    When the chance-corrected maximum equals the expectation (both partitions a single
    block, or both all singletons), the partitions are identical and the index is 1.

    Raises
    ------
    ValueError
        If the labelings have different lengths.
    """
    if len(first) != len(second):
        raise ValueError("both labelings must cover the same items")
    table = Counter(zip(first, second, strict=True))
    index = sum(_pairs(n) for n in table.values())
    rows = sum(_pairs(n) for n in Counter(first).values())
    columns = sum(_pairs(n) for n in Counter(second).values())
    expected = rows * columns / _pairs(len(first)) if len(first) > 1 else 0.0
    maximum = (rows + columns) / 2
    if maximum == expected:
        return 1.0
    return (index - expected) / (maximum - expected)
