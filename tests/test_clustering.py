"""Exact 1-D weighted k-means, the estimated number of clusters, and the ARI."""

import itertools
import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from barnet.clustering import adjusted_rand_index, estimated_k, optimal_segmentation
from tests.approx import assert_close


def _cost(prices: list[float], weights: list[float], groups: list[tuple[int, int]]) -> float:
    """Weighted within-cluster variance of a segmentation, computed directly."""
    total = sum(weights)
    cost = 0.0
    for start, stop in groups:
        w = weights[start:stop]
        p = prices[start:stop]
        mean = sum(wi * pi for wi, pi in zip(w, p, strict=True)) / sum(w)
        cost += sum(wi * (pi - mean) ** 2 for wi, pi in zip(w, p, strict=True))
    return cost / total


def _brute_force(prices: list[float], weights: list[float], k: int) -> float:
    m = len(prices)
    best = math.inf
    for cuts in itertools.combinations(range(1, m), k - 1):
        bounds = [0, *cuts, m]
        groups = list(itertools.pairwise(bounds))
        best = min(best, _cost(prices, weights, groups))
    return best


@settings(max_examples=60, deadline=None)
@given(
    data=st.lists(
        st.tuples(st.floats(0, 1, allow_nan=False), st.floats(0.01, 1, allow_nan=False)),
        min_size=1,
        max_size=8,
        unique_by=lambda pair: pair[0],
    ),
    k=st.integers(1, 8),
)
def test_the_segmentation_is_optimal_against_brute_force(data: list[tuple[float, float]], k: int):
    data.sort()
    prices, weights = [p for p, _ in data], [w for _, w in data]
    k = min(k, len(prices))
    segmentation = optimal_segmentation(prices, weights, k)
    # Sums of at most 8 weighted squares of numbers in [0, 1]: a few ulps.
    assert_close(segmentation.within, _brute_force(prices, weights, k), 1e-12)
    assert len(segmentation.groups) == k
    assert_close(segmentation.within, _cost(prices, weights, list(segmentation.groups)), 1e-12)


def test_two_separated_groups_split_where_expected():
    prices = [1.0, 1.1, 1.2, 5.0, 5.1]
    segmentation = optimal_segmentation(prices, [1.0] * 5, 2)
    assert segmentation.groups == ((0, 3), (3, 5))
    # Means from prefix-sum differences of numbers up to 25: a few ulps of 5 (1e-15).
    assert_close(segmentation.means[0], 1.1, 1e-14)
    assert_close(segmentation.means[1], 5.05, 1e-14)


def test_a_tie_between_segmentations_splits_leftmost():
    # Three equally spaced, equally weighted prices: {0} {1, 2} and {0, 1} {2} cost the
    # same (1/6 each); the leftmost split wins.
    segmentation = optimal_segmentation([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], 2)
    assert segmentation.groups == ((0, 1), (1, 3))


def test_one_cluster_per_atom_has_no_within_variance():
    segmentation = optimal_segmentation([0.0, 0.5, 2.0], [1.0, 2.0, 1.0], 3)
    assert segmentation.within == 0.0


def test_invalid_segmentations_are_rejected():
    with pytest.raises(ValueError, match="between 1 and the number of atoms"):
        optimal_segmentation([0.0, 1.0], [1.0, 1.0], 3)
    with pytest.raises(ValueError, match="strictly increasing"):
        optimal_segmentation([1.0, 0.0], [1.0, 1.0], 1)
    with pytest.raises(ValueError, match="positive"):
        optimal_segmentation([0.0, 1.0], [1.0, 0.0], 1)


def test_the_estimated_number_of_clusters():
    # Two levels, 1.0-1.2 and 5.0-5.2, equal weights. Total variance about 4.0; with two
    # clusters the within-cluster variance is 0.00667 (0.17% of it), with one it is all.
    prices = [1.0, 1.1, 1.2, 5.0, 5.1, 5.2]
    weights = [1.0] * 6
    assert estimated_k(prices, weights, 0.05) == 2
    # A threshold below the two-cluster share asks for more clusters.
    assert estimated_k(prices, weights, 0.001) > 2
    # One cluster keeps all the variance, so no tau below 1 accepts it here.
    assert estimated_k(prices, weights, 0.99) == 2
    # A single atom is one cluster; no K below the atoms meeting tau caps at the atoms.
    assert estimated_k([3.0], [1.0], 0.05) == 1
    assert estimated_k([0.0, 1.0], [1.0, 1.0], 1e-9) == 2
    with pytest.raises(ValueError, match="tau"):
        estimated_k(prices, weights, 0.0)


def _pair_counting_ari(a: list[int], b: list[int]) -> float:
    """ARI from pair counts (TP, FP, FN, TN), a formula independent of the contingency one."""
    tp = fp = fn = tn = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        same_a, same_b = a[i] == a[j], b[i] == b[j]
        tp += same_a and same_b
        fp += (not same_a) and same_b
        fn += same_a and not same_b
        tn += (not same_a) and not same_b
    numerator = 2 * (tp * tn - fn * fp)
    denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return numerator / denominator


def test_the_ari_of_identical_partitions_is_one_whatever_the_labels():
    assert adjusted_rand_index(["x", "x", "y"], [1, 1, 2]) == 1.0


def test_the_ari_of_a_hand_worked_case():
    # a = {0, 1, 2} {3, 4}, b = {0, 1} {2, 3, 4}: contingency [[2, 1], [0, 2]].
    # Index = C(2,2) + C(2,2) = 2; row and column sums C(3,2) + C(2,2) = 4 each;
    # expected 4 * 4 / C(5,2) = 1.6; maximum 4; ARI = (2 - 1.6) / (4 - 1.6) = 1/6.
    # (2 - 1.6) / (4 - 1.6) in floats: three roundings of numbers below 4.
    assert_close(adjusted_rand_index([0, 0, 0, 1, 1], [0, 0, 1, 1, 1]), 1 / 6, 1e-15)


@settings(max_examples=60, deadline=None)
@given(labels=st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=3, max_size=12))
def test_the_ari_agrees_with_pair_counting(labels: list[tuple[int, int]]):
    a, b = [x for x, _ in labels], [y for _, y in labels]
    assume(not (len(set(a)) in (1, len(a)) and len(set(b)) in (1, len(b))))
    # Ratios of integer pair counts below C(12, 2)^2: rounding of a few ulps.
    assert_close(adjusted_rand_index(a, b), _pair_counting_ari(a, b), 1e-12)


def test_the_single_block_conventions():
    # Both partitions a single block: identical, ARI 1 by convention.
    assert adjusted_rand_index([0, 0, 0], ["a", "a", "a"]) == 1.0
    # One single block against a finer partition: computed as usual (0 here).
    assert adjusted_rand_index([0, 0, 0, 0], [0, 0, 1, 1]) == 0.0
    with pytest.raises(ValueError, match="same items"):
        adjusted_rand_index([0, 1], [0])
