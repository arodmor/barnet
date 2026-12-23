"""Simulation estimators: batch means, MSER-5 warm-up, split-R-hat.

Expected values come from processes with known answers: AR(1) series, whose mean and
long-run variance are known, and series with a known transient. Statistical checks use
fixed seeds and binomial bounds at a false-failure probability of 1e-6
(tests/stats.py).
"""

import math

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.stats import t as student_t

from barnet.estimators import (
    BatchEstimate,
    batch_estimate,
    batch_series,
    classic_rhat,
    mser5,
    split_rhat,
)
from tests.approx import assert_close
from tests.stats import Z_FALSE_FAILURE_1E6 as Z


def _ar1(rng: np.random.Generator, n: int, phi: float, mean: float = 0.0) -> np.ndarray:
    """An AR(1) series x_t = phi x_(t-1) + e_t (unit noise), started at stationarity."""
    noise = rng.standard_normal(n)
    noise[0] /= math.sqrt(1 - phi**2)
    return mean + lfilter([1.0], [1.0, -phi], noise)


SERIES = 400


def test_batch_means_intervals_cover_the_mean_of_an_ar1_process():
    # phi = 0.9: the correlation time is about 19 periods, so batches of 1,000 periods
    # are nearly independent. Over 400 series the number of intervals covering 0 is
    # Binomial(400, 0.95): within z sqrt(400 * 0.95 * 0.05) = 21.3 of 380.
    rng = np.random.default_rng(20261128)
    covered = 0
    for _ in range(SERIES):
        chains = [batch_series(_ar1(rng, 5_000, 0.9), 5) for _ in range(4)]
        estimate = batch_estimate(chains)
        assert estimate.low is not None
        assert estimate.high is not None
        covered += estimate.low <= 0.0 <= estimate.high
    assert abs(covered - 0.95 * SERIES) <= Z * math.sqrt(SERIES * 0.95 * 0.05)


def test_naive_intervals_under_cover_an_ar1_process():
    # Treating the 20,000 periods as independent understates the standard error by
    # sqrt((1 + phi) / (1 - phi)) = 4.36, so the coverage is about 2 Phi(1.96 / 4.36) - 1
    # = 0.35, far outside the binomial bound around 0.95: the check has power.
    rng = np.random.default_rng(20261129)
    covered = 0
    for _ in range(SERIES):
        series = _ar1(rng, 20_000, 0.9)
        half = 1.96 * series.std(ddof=1) / math.sqrt(series.size)
        covered += abs(series.mean()) <= half
    assert covered < 0.95 * SERIES - Z * math.sqrt(SERIES * 0.95 * 0.05)


def test_batch_series_averages_equal_batches_and_drops_the_remainder():
    assert batch_series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 3) == [1.5, 3.5, 5.5]
    with pytest.raises(ValueError, match="at least one period per batch"):
        batch_series([1.0, 2.0], 3)


def test_the_batch_estimate_of_a_hand_case():
    # Two chains of batch estimates {1, 2, 3} and {2, 3, 4}: six values, mean 2.5, sd
    # sqrt(1.1); t(0.975; 5) = 2.5706 from the table: half-width 2.5706 sqrt(1.1 / 6)
    # = 1.1006.
    estimate = batch_estimate([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    assert estimate.batches == 6
    assert_close(estimate.estimate, 2.5, 1e-15)
    assert_close(estimate.half_width, 1.1006, 1e-4)


def test_effective_batches_fall_with_autocorrelated_batches():
    rng = np.random.default_rng(3)
    independent = batch_estimate([list(rng.standard_normal(40)) for _ in range(4)])
    correlated = batch_estimate([list(_ar1(rng, 40, 0.8)) for _ in range(4)])
    # 160 values: about 160 effective when independent, and about 160 (1 - 0.8) / 1.8 =
    # 18 for phi = 0.8 (29 in practice: lag-1 correlation is biased down in chains of 40).
    # Over 2,000 fresh seeds the independent minimum was 103 and the correlated maximum
    # 66, so the ordering fails with probability below 1 / 2,000.
    assert correlated.effective_batches < independent.effective_batches
    assert independent.effective_batches <= independent.batches


def test_mser5_truncates_after_a_known_transient():
    # x_t = 5 exp(-t / 200) + noise. Truncating at d leaves a mean bias of about
    # 1000 exp(-d / 200) / (10,000 - d), which exceeds the standard error 0.01 for
    # d < 470; MSER-5 trades that bias against variance and lands near it. Over 500
    # fresh seeds it truncated at 305-665, so [250, 5,000] (the upper end is the first
    # half, by construction) fails with probability below 1 / 500.
    rng = np.random.default_rng(7)
    t = np.arange(10_000)
    series = 5 * np.exp(-t / 200) + rng.standard_normal(t.size)
    truncation = mser5(series)
    assert truncation % 5 == 0
    assert 250 <= truncation <= 5_000


def test_mser5_keeps_most_of_a_stationary_series():
    rng = np.random.default_rng(8)
    truncations = [mser5(rng.standard_normal(10_000)) for _ in range(20)]
    # No transient: over 2,000 fresh seeds no truncation exceeded 1,000 (90% quantile
    # 15), so a median below 1,000 fails with probability far below 1 / 2,000. The
    # first half is the bound by construction.
    assert np.median(truncations) < 1_000
    assert max(truncations) <= 5_000


def test_classic_rhat_of_a_hand_case():
    # Two chains of three: means 2 and 3, grand mean 2.5; B = 3 * ((2 - 2.5)^2 +
    # (3 - 2.5)^2) / 1 = 1.5; W = (1 + 1) / 2 = 1; var+ = (2/3) 1 + 1.5 / 3 = 7/6;
    # R-hat = sqrt(7/6).
    assert_close(classic_rhat([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]), math.sqrt(7 / 6), 1e-15)


def test_split_rhat_is_near_one_for_one_process_and_large_for_different_means():
    rng = np.random.default_rng(9)
    # Same process: over 2,000 fresh seeds the 99.9% quantile was 1.005, so 1.01 fails
    # with probability below 1e-3. One chain shifted by one standard deviation: two of
    # the eight halves at mean 1 give R-hat about sqrt(1 + (8/7) 0.1875) = 1.10, and
    # rank normalization lowers it; over 500 fresh seeds the minimum was 1.075, so 1.05
    # fails with probability below 1 / 500.
    same = [list(rng.standard_normal(500)) for _ in range(4)]
    assert split_rhat(same) < 1.01
    shifted = [list(rng.standard_normal(500) + offset) for offset in (0.0, 0.0, 0.0, 1.0)]
    assert split_rhat(shifted) > 1.05


def test_split_rhat_detects_a_trend_within_chains():
    # Each chain drifts: its halves disagree, which split-R-hat sees and the classic
    # R-hat of whole chains does not. Over 500 fresh seeds the classic maximum was 1.002
    # and the split minimum 1.18.
    rng = np.random.default_rng(10)
    drifting = [list(np.linspace(0, 3, 400) + rng.standard_normal(400)) for _ in range(4)]
    assert classic_rhat(drifting) < 1.01
    assert split_rhat(drifting) > 1.1


def test_rhat_of_constant_chains():
    assert split_rhat([[1.0] * 10, [1.0] * 10]) == 1.0
    assert split_rhat([[1.0] * 10, [2.0] * 10]) == math.inf
    with pytest.raises(ValueError, match="at least two chains"):
        split_rhat([[1.0, 2.0, 3.0, 4.0]])


def test_edge_cases_of_the_estimators():
    # One batch: no interval, an infinite half-width; constant batches: no correlation.
    single = batch_estimate([[2.0]])
    assert (single.low, single.half_width) == (None, math.inf)
    assert batch_estimate([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]).effective_batches == 6
    with pytest.raises(ValueError, match="no batch estimates"):
        batch_estimate([[]])
    # Under two blocks of 5 periods there is nothing to truncate.
    assert mser5([1.0, 2.0, 3.0]) == 0
    assert classic_rhat([[1.0, 1.0], [2.0, 2.0]]) == math.inf
    for chains in ([[1.0, 2.0]], [[1.0, 2.0], [1.0, 2.0, 3.0]]):
        with pytest.raises(ValueError, match="R-hat needs"):
            classic_rhat(chains)
    with pytest.raises(ValueError, match="at least four draws"):
        split_rhat([[1.0, 2.0], [1.0, 2.0]])


def test_the_standard_error_is_the_half_width_over_the_t_quantile():
    estimate = batch_estimate([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    quantile = float(student_t.ppf(0.975, estimate.batches - 1))
    assert math.isclose(estimate.standard_error * quantile, estimate.half_width)
    assert BatchEstimate(1.0, None, None, 1, 1.0).standard_error == math.inf
