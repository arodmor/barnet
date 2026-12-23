"""Shared constants for statistical tests (scientific-code skill)."""

# Two-sided tail of N(0, 1) with probability 1e-6. A statistic that is approximately
# standard normal under the hypothesis exceeds this in absolute value with probability
# about 1e-6, so a test bounding |statistic| by it fails spuriously about once in a
# million random seeds. Seeds are fixed in the tests, so outcomes are deterministic.
Z_FALSE_FAILURE_1E6 = 4.892
