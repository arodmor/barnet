"""Estimators for simulated runs: batch means, MSER-5 warm-up, and split-R-hat.

History-dependent agents make a run's periods autocorrelated and its start transient,
so a metric's interval cannot treat periods as independent, and a run cannot be
trusted from one chain. Three standard tools handle that:

- **Batch means** (Schmeiser 1982, Oper. Res. 30, 556-568; Law 2015, Simulation
  Modeling and Analysis, ch. 9): the post-warm-up periods of each chain are cut into
  equal batches; batches long against the correlation time are nearly independent, so
  a Student t interval over the batch estimates of all chains is honest.
- **MSER-5** (White 1997, Simulation 69, 323-334; White, Cobb and Spratt 2000): the
  warm-up truncation that minimizes the standard error of the remaining mean, over
  block means of 5 periods, searched within the first half of the run.
- **Rank-normalized split-R-hat** (Vehtari, Gelman, Simpson, Carpenter and Bürkner
  2021, Bayesian Anal. 16, 667-718): chains split in halves, values replaced by normal
  scores of their pooled ranks, then the classic potential scale reduction; the larger
  of the bulk and the folded (tail) versions.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

LEVEL = 0.95
#: Block length of MSER-5.
MSER_BLOCK = 5
#: An interval needs at least two batches; R-hat at least two chains of two halves.
MIN_BATCHES = 2
#: Split-R-hat halves each chain, and each half needs ``MIN_BATCHES`` values.
MIN_SPLIT_BATCHES = 2 * MIN_BATCHES


@dataclass(frozen=True)
class BatchEstimate:
    """A metric's estimate from batch estimates pooled across chains.

    ``low`` and ``high`` bound the 95% Student t interval over the ``batches`` batch
    estimates (``None`` with fewer than two); ``effective_batches`` corrects their
    number for lag-1 autocorrelation between successive batches, as a diagnostic.
    """

    estimate: float
    low: float | None
    high: float | None
    batches: int
    effective_batches: float

    @property
    def half_width(self) -> float:
        """Half the interval's width (infinite without an interval)."""
        if self.low is None or self.high is None:
            return math.inf
        return (self.high - self.low) / 2

    @property
    def standard_error(self) -> float:
        """The standard error behind the interval: its half-width over the t quantile.

        Infinite without an interval.
        """
        if self.low is None or self.high is None:
            return math.inf
        return self.half_width / float(student_t.ppf((1 + LEVEL) / 2, self.batches - 1))


def batch_series(series: Sequence[float] | npt.NDArray[np.float64], batches: int) -> list[float]:
    """Return the means of ``batches`` equal consecutive batches of ``series``.

    The last ``len(series) % batches`` periods are dropped, so every batch has the same
    length.

    Raises
    ------
    ValueError
        If there are fewer periods than batches.
    """
    values = np.asarray(series, dtype=np.float64)
    length = values.size // batches
    if length < 1:
        raise ValueError(f"need at least one period per batch: {values.size} for {batches}")
    return [float(x) for x in values[: length * batches].reshape(batches, length).mean(axis=1)]


def _lag1(chain: Sequence[float]) -> float | None:
    if len(chain) < MIN_BATCHES + 1:
        return None
    values = np.asarray(chain, dtype=np.float64)
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator == 0:
        return None
    return float(centered[:-1] @ centered[1:]) / denominator


def batch_estimate(chains: Sequence[Sequence[float]]) -> BatchEstimate:
    """Return the estimate and 95% t interval from per-chain batch estimates.

    Chains are independent, so all batch estimates are pooled. The effective number of
    batches is n (1 - r) / (1 + r), with r the mean lag-1 autocorrelation of the
    chains' batch series clipped to [0, 0.99] (the AR(1) approximation), and n otherwise.
    """
    pooled = [x for chain in chains for x in chain]
    n = len(pooled)
    if n == 0:
        raise ValueError("no batch estimates")
    mean = math.fsum(pooled) / n
    correlations = [r for chain in chains if (r := _lag1(chain)) is not None]
    r = min(max(statistics.fmean(correlations), 0.0), 0.99) if correlations else 0.0
    effective = n * (1 - r) / (1 + r)
    if n < MIN_BATCHES:
        return BatchEstimate(mean, None, None, n, effective)
    half = float(student_t.ppf((1 + LEVEL) / 2, n - 1)) * statistics.stdev(pooled) / math.sqrt(n)
    return BatchEstimate(mean, mean - half, mean + half, n, effective)


def mser5(series: Sequence[float] | npt.NDArray[np.float64]) -> int:
    """Return the MSER-5 warm-up truncation of ``series``, in periods.

    On the means of consecutive blocks of 5 periods, the truncation d minimizes the
    squared standard error of the mean of the remaining blocks,
    sum((y_i - mean)^2) / (n - d)^2, over d up to half the blocks. Ties go to the
    smallest d.
    """
    values = np.asarray(series, dtype=np.float64)
    blocks = values[: values.size // MSER_BLOCK * MSER_BLOCK].reshape(-1, MSER_BLOCK).mean(axis=1)
    n = blocks.size
    if n < MIN_BATCHES:
        return 0
    # Sums over the tail i >= d, for every d, from reversed cumulative sums.
    tail_sum = np.cumsum(blocks[::-1])[::-1]
    tail_square = np.cumsum((blocks**2)[::-1])[::-1]
    counts = n - np.arange(n)
    squared_deviations = tail_square - tail_sum**2 / counts
    criterion = squared_deviations / counts**2
    best = int(np.argmin(criterion[: n // 2 + 1]))
    return best * MSER_BLOCK


def classic_rhat(chains: Sequence[Sequence[float]]) -> float:
    """Return the potential scale reduction factor of equal-length chains.

    With n draws per chain, B = n Var(chain means), W = mean within-chain variance,
    var+ = (n - 1)/n W + B/n and R-hat = sqrt(var+ / W). Constant chains give 1 if they
    agree and infinity otherwise.

    Raises
    ------
    ValueError
        With fewer than two chains, chains of unequal length or of fewer than two draws.
    """
    if len(chains) < MIN_BATCHES:
        raise ValueError("R-hat needs at least two chains")
    lengths = {len(chain) for chain in chains}
    if len(lengths) != 1 or min(lengths) < MIN_BATCHES:
        raise ValueError("R-hat needs chains of equal length, at least two draws each")
    n = lengths.pop()
    means = [statistics.fmean(chain) for chain in chains]
    within = statistics.fmean(statistics.variance(chain) for chain in chains)
    between = n * statistics.variance(means)
    if within == 0:
        return 1.0 if between == 0 else math.inf
    pooled = (n - 1) / n * within + between / n
    return math.sqrt(pooled / within)


def _normal_scores(chains: list[list[float]]) -> list[list[float]]:
    pooled = [x for chain in chains for x in chain]
    ranks = rankdata(pooled, method="average")
    scores = norm.ppf((ranks - 3 / 8) / (len(pooled) + 1 / 4))
    out: list[list[float]] = []
    start = 0
    for chain in chains:
        out.append([float(z) for z in scores[start : start + len(chain)]])
        start += len(chain)
    return out


def split_rhat(chains: Sequence[Sequence[float]]) -> float:
    """Return rank-normalized split-R-hat: the larger of its bulk and folded versions.

    Each chain is split in two halves (an odd middle draw dropped), so that a trend
    within chains shows; values are replaced by normal scores of their pooled ranks
    (bulk), or of their distance from the pooled median (folded), and the classic
    R-hat is applied to the halves (Vehtari et al. 2021, §4.3). Chains of identical
    constants give 1; constant chains that differ give infinity.

    Raises
    ------
    ValueError
        With fewer than two chains, or chains of unequal length or under four draws.
    """
    if len(chains) < MIN_BATCHES:
        raise ValueError("R-hat needs at least two chains")
    lengths = {len(chain) for chain in chains}
    if len(lengths) != 1 or min(lengths) < MIN_SPLIT_BATCHES:
        raise ValueError("split-R-hat needs chains of equal length, at least four draws each")
    half = lengths.pop() // 2
    halves = [list(c[:half]) for c in chains] + [list(c[len(c) - half :]) for c in chains]
    pooled = [x for h in halves for x in h]
    if len(set(pooled)) == 1:
        return 1.0
    if all(len(set(chain)) == 1 for chain in chains):
        return math.inf
    median = statistics.median(pooled)
    folded = [[abs(x - median) for x in h] for h in halves]
    return max(classic_rhat(_normal_scores(halves)), classic_rhat(_normal_scores(folded)))
