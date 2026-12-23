"""Analysis: paired summaries across replications.

Expected intervals are worked out by hand with t quantiles from a printed table:
t(0.975; 2) = 4.3027 and t(0.975; 4) = 2.7764, to the table's four decimals, so values
are compared to within 1e-4.
"""

import math
from datetime import date
from typing import Any

import pandas as pd
import pytest

from barnet.analysis import AnalysisError, Interval, summarize, welch_interval
from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, StoredExperiment
from tests.approx import assert_close

TABLE_TOL = 1e-4


def _bounds(interval: Interval) -> tuple[float, float]:
    assert interval.low is not None
    assert interval.high is not None
    return interval.low, interval.high


VERSIONS = {
    "python": "3.12.3",
    **{
        f"version.{p}": "1"
        for p in ("barnet", "numpy", "networkx", "pydantic", "sympy", "pandas", "pyarrow")
    },
}


def _config(pairing: str = "common") -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "hand",
            "base": {
                "market": talamas_w(delta=0.98).model_dump(mode="json"),
                "population": {"kind": "local_talamas", "depth": 1},
            },
            "axes": [{"path": "population.depth", "values": [1, 2]}],
            "replications": 3,
            "seed": 4,
            "pairing": pairing,
        }
    )


def _experiment(
    depth_1: list[float | None], depth_2: list[float | None], pairing: str = "common"
) -> StoredExperiment:
    rows: list[dict[str, Any]] = [
        {
            "replication": r,
            "run_seed": 10 + r,
            "reference": False,
            "population.depth": depth,
            "welfare": value,
            "commit": "b" * 40,
            "dirty": False,
            "code_fingerprint": "f" * 64,
            **VERSIONS,
        }
        for depth, values in ((1, depth_1), (2, depth_2))
        for r, value in enumerate(values)
    ]
    return StoredExperiment(_config(pairing), pd.DataFrame(rows), pd.DataFrame())


def test_arm_means_and_the_paired_difference_match_hand_values():
    # Depth 1: 1, 2, 3 (mean 2, sd 1). Depth 2: 2, 4, 7. Differences 1, 2, 4: mean 7/3,
    # sd sqrt(7/3) = 1.5275, half-width 4.3027 * 1.5275 / sqrt(3) = 3.7946.
    summary = summarize(_experiment([1, 2, 3], [2, 4, 7]), "welfare", baseline=1)
    first = summary.arms[0].mean
    assert first.units == 3
    assert_close(first.estimate, 2.0, 1e-15)
    assert_close(_bounds(first)[1] - first.estimate, 4.3027 * 1 / 3**0.5, TABLE_TOL)
    (contrast,) = summary.contrasts
    assert contrast.arm == 2
    assert contrast.difference.method == "paired t"
    assert_close(contrast.difference.estimate, 7 / 3, 1e-15)
    low, high = _bounds(contrast.difference)
    assert_close(high - contrast.difference.estimate, 3.7946, TABLE_TOL)
    assert_close(contrast.difference.estimate - low, 3.7946, TABLE_TOL)


def test_the_paired_interval_is_narrower_on_correlated_arms():
    # Depth 2 = depth 1 + about 1: strongly correlated across replications.
    paired = summarize(_experiment([1, 5, 9], [2, 6.5, 9.5]), "welfare", baseline=1)
    unpaired = summarize(
        _experiment([1, 5, 9], [2, 6.5, 9.5], pairing="independent"), "welfare", baseline=1
    )
    paired_width = paired.contrasts[0].difference.width
    assert paired_width < unpaired.contrasts[0].difference.width


def test_independent_pairing_uses_welch_and_says_so():
    # Equal sizes (3) and variances (1): Welch's df is 2 (n - 1) = 4, the standard error
    # sqrt(2/3) = 0.8165, the half-width 2.7764 * 0.8165 = 2.2670; difference 2.
    summary = summarize(
        _experiment([1, 2, 3], [3, 4, 5], pairing="independent"), "welfare", baseline=1
    )
    difference = summary.contrasts[0].difference
    assert difference.method == "Welch"
    assert_close(difference.estimate, 2.0, 1e-15)
    assert_close(_bounds(difference)[1] - difference.estimate, 2.2670, TABLE_TOL)


def test_missing_values_are_excluded_per_instance_and_counted():
    summary = summarize(_experiment([1, None, 3], [2, 4, 7]), "welfare", baseline=1)
    assert summary.arms[0].mean.units == 2
    assert summary.arms[0].missing == 1
    assert summary.contrasts[0].difference.units == 2
    assert summary.contrasts[0].missing == 1


def test_a_single_unit_has_no_interval():
    summary = summarize(_experiment([1, None, None], [2, 4, 7]), "welfare", baseline=1)
    mean = summary.arms[0].mean
    assert (mean.estimate, mean.units) == (1.0, 1)
    assert mean.low is None
    assert mean.high is None


def test_the_contrast_formats_as_an_evidence_line():
    summary = summarize(_experiment([1, 2, 3], [2, 4, 7]), "welfare", baseline=1)
    line = summary.evidence_line(
        date(2026, 11, 28), "analytical/experiments/hand.json", "welfare by depth"
    )
    assert line == (
        "2026-11-28 · simulation · welfare by depth: welfare, population.depth 2 minus 1: "
        "mean 2.33, 95% CI [-1.46, 6.13] (paired t, 3 replications) "
        "(`barnet run analytical/experiments/hand.json`, R = 3, seed 4, commit bbbbbbb, "
        "Python 3.12.3, barnet 1, numpy 1, networkx 1, pydantic 1, sympy 1, pandas 1, "
        "pyarrow 1)"
    )


def test_summaries_group_by_the_other_axes_and_compare_with_infinity():
    config = ExperimentConfig.model_validate(
        _config().model_dump()
        | {
            "axes": [
                {"path": "population.depth", "values": [1, None]},
                {"path": "market.delta", "values": [0.9, 0.98]},
            ],
            "replications": 2,
        }
    )
    rows = [
        {
            "replication": r,
            "run_seed": r,
            "reference": False,
            "population.depth": depth,
            "market.delta": delta,
            "welfare": 1.0 + r + (depth or 10) + delta,
            "commit": "b" * 40,
            "dirty": False,
            "code_fingerprint": "f" * 64,
            **VERSIONS,
        }
        for depth in (1, None)
        for delta in (0.9, 0.98)
        for r in range(2)
    ]
    table = pd.DataFrame(rows)
    table["population.depth"] = table["population.depth"].astype("Int64")
    summary = summarize(StoredExperiment(config, table, pd.DataFrame()), "welfare", baseline=None)
    # Depth 1 minus infinity (10): 1 - 10 = -9 in every replication, for each delta.
    assert [(c.fixed["market.delta"], c.arm, c.baseline) for c in summary.contrasts] == [
        (0.9, 1, None),
        (0.98, 1, None),
    ]
    for contrast in summary.contrasts:
        assert_close(contrast.difference.estimate, -9.0, 1e-12)
        assert contrast.difference.width == 0.0
    line = summary.evidence_line(date(2026, 11, 28), "e.json", "welfare", summary.contrasts[:1])
    assert "population.depth 1 minus infinity, market.delta 0.9: mean -9" in line


def test_an_infinite_depth_in_the_fixed_axes_prints_as_infinity():
    # Depth is fixed and delta swept: the arm at depth infinity is grouped under a
    # missing value of the Int64 column, which must read as infinity (archive issue #12).
    config = ExperimentConfig.model_validate(
        _config().model_dump()
        | {
            "axes": [
                {"path": "population.depth", "values": [1, None]},
                {"path": "market.delta", "values": [0.9, 0.98]},
            ],
            "replications": 2,
        }
    )
    rows = [
        {
            "replication": r,
            "run_seed": r,
            "reference": False,
            "population.depth": depth,
            "market.delta": delta,
            "welfare": 1.0 + r + (depth or 10) + 10 * delta,
            "commit": "b" * 40,
            "dirty": False,
            "code_fingerprint": "f" * 64,
            **VERSIONS,
        }
        for depth in (1, None)
        for delta in (0.9, 0.98)
        for r in range(2)
    ]
    table = pd.DataFrame(rows)
    table["population.depth"] = table["population.depth"].astype("Int64")
    experiment = StoredExperiment(config, table, pd.DataFrame())
    summary = summarize(experiment, "welfare", swept="market.delta", baseline=0.9)
    assert [c.fixed["population.depth"] for c in summary.contrasts] == [1, None]
    assert [a.fixed["population.depth"] for a in summary.arms] == [1, 1, None, None]
    line = summary.evidence_line(date(2026, 12, 23), "e.json", "welfare", summary.contrasts)
    assert "market.delta 0.98 minus 0.9, population.depth infinity: mean 0.8" in line
    assert "population.depth 1: mean 0.8" in line
    assert "<NA>" not in line
    assert "nan" not in line


def test_welch_with_identical_constant_arms_has_a_point_interval():
    interval = welch_interval([2.0, 2.0], [1.0, 1.0])
    assert (interval.estimate, interval.low, interval.high) == (1.0, 1.0, 1.0)


def test_welch_needs_two_units_in_each_arm():
    assert welch_interval([2.0], [1.0, 3.0]).low is None


def test_welch_with_unequal_sizes_and_variances():
    # Arm: -1, 0, 1 (n = 3, variance 1, a = 1/3). Baseline: five values with variance
    # 5/6 (m = 5, b = 1/6). Welch's df = (1/2)^2 / ((1/9)/2 + (1/36)/4) = 4 exactly, so
    # t(0.975; 4) = 2.7764 from the table; se = sqrt(1/2) = 0.70711; half-width 1.9632.
    root = (2 / 3) ** 0.5
    interval = welch_interval([-1.0, 0.0, 1.0], [-1.0, -root, 0.0, root, 1.0])
    assert interval.units == 8
    assert_close(interval.estimate, 0.0, 1e-15)
    assert_close(_bounds(interval)[1], 1.9632, TABLE_TOL)


def test_an_interval_without_bounds_is_infinitely_wide():
    assert Interval(1.0, None, None, 1, "t").width == math.inf


def test_a_summary_needs_a_known_axis():
    with pytest.raises(AnalysisError, match="not an axis"):
        summarize(_experiment([1, 2, 3], [2, 4, 7]), "welfare", swept="market.delta")


def test_labeled_arms_contrast_with_a_labeled_baseline_and_skip_empty_arms():
    config = ExperimentConfig.model_validate(
        _config().model_dump()
        | {
            "axes": [
                {
                    "path": "population.boundary",
                    "values": [{"kind": "truncation"}, {"kind": "prior"}, {"kind": "pessimistic"}],
                    "labels": ["truncation", "prior", "pessimistic"],
                }
            ]
        }
    )
    values = {"truncation": [1.0, 2.0, 3.0], "prior": [2.0, 3.0, 5.0], "pessimistic": [None] * 3}
    rows = [
        {
            "replication": r,
            "run_seed": r,
            "reference": False,
            "population.boundary": rule,
            "welfare": value,
            "commit": "b" * 40,
            "dirty": False,
            "code_fingerprint": "f" * 64,
            **VERSIONS,
        }
        for rule, series in values.items()
        for r, value in enumerate(series)
    ]
    for pairing in ("common", "independent"):
        experiment = StoredExperiment(
            config.model_copy(update={"pairing": pairing}), pd.DataFrame(rows), pd.DataFrame()
        )
        summary = summarize(
            experiment, "welfare", swept="population.boundary", baseline="truncation"
        )
        # Arms in grid order; the all-missing arm has no mean and no contrast.
        assert [a.arm for a in summary.arms] == ["truncation", "prior"]
        assert [(c.arm, c.baseline) for c in summary.contrasts] == [("prior", "truncation")]


def test_pooled_axes_are_averaged_within_each_replication():
    # Two market cells (delta 0.9 and 0.98) per replication. Depth 1 - depth 2 per cell:
    # replication 0: (1 - 0) and (3 - 1) -> mean 1.5; replication 1: (2 - 1) and (4 - 2)
    # -> mean 1.5; replication 2: (3 - 0) and (5 - 4) -> mean 2. Paired over the three
    # replications: mean 5/3.
    config = ExperimentConfig.model_validate(
        _config().model_dump()
        | {
            "axes": [
                {"path": "population.depth", "values": [1, 2]},
                {"path": "market.delta", "values": [0.9, 0.98]},
            ]
        }
    )
    values = {(1, 0.9): [1, 2, 3], (2, 0.9): [0, 1, 0], (1, 0.98): [3, 4, 5], (2, 0.98): [1, 2, 4]}
    rows = [
        {
            "replication": r,
            "run_seed": r,
            "reference": False,
            "population.depth": depth,
            "market.delta": delta,
            "welfare": float(value),
            "commit": "b" * 40,
            "dirty": False,
            "code_fingerprint": "f" * 64,
            **VERSIONS,
        }
        for (depth, delta), series in values.items()
        for r, value in enumerate(series)
    ]
    experiment = StoredExperiment(config, pd.DataFrame(rows), pd.DataFrame())
    summary = summarize(experiment, "welfare", baseline=2, pooled=["market.delta"])
    assert [a.fixed for a in summary.arms] == [{}, {}]
    assert_close(summary.arms[0].mean.estimate, 3.0, 1e-15)  # (2 + 3 + 4) / 3
    (contrast,) = summary.contrasts
    assert contrast.difference.units == 3
    assert_close(contrast.difference.estimate, 5 / 3, 1e-15)
    with pytest.raises(AnalysisError, match="not an axis"):
        summarize(experiment, "welfare", pooled=["market.topology"])
