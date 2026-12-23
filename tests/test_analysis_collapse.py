"""Analysis: the collapse test and the arithmetic spot-check."""

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from barnet.analysis import (
    AnalysisError,
    collapse_test,
    compare_arithmetic,
    holm,
    paired_p_value,
)
from barnet.examples import talamas_w
from barnet.experiments import (
    Axis,
    ExperimentConfig,
    StoredExperiment,
    load_results,
    run_experiment,
)
from tests.approx import assert_close

VERSIONS = {
    "python": "3.12.3",
    **{
        f"version.{p}": "1"
        for p in ("barnet", "numpy", "networkx", "pydantic", "sympy", "pandas", "pyarrow")
    },
}


def test_holm_rejects_in_order_until_the_first_failure():
    # Sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, then 0.03 > 0.05/2 stops the procedure,
    # so 0.04 is not rejected either.
    assert holm([0.01, 0.04, 0.03, 0.005]) == [True, False, False, True]
    assert holm([]) == []


def test_the_paired_p_value_with_two_degrees_of_freedom():
    # Differences 1, 2, 4: mean 7/3, sd sqrt(7/3), t = (7/3) / (sd / sqrt 3) = sqrt 7.
    # With 2 degrees of freedom, P(|T| > t) = 1 - t / sqrt(t^2 + 2) = 1 - sqrt(7)/3.
    assert_close(paired_p_value([1.0, 2.0, 4.0]), 1 - math.sqrt(7) / 3, 1e-12)
    assert paired_p_value([0.0, 0.0]) == 1.0
    assert paired_p_value([1.0, 1.0]) == 0.0


def test_a_paired_test_needs_two_replications():
    with pytest.raises(ValueError, match="at least 2 differences"):
        paired_p_value([1.0])


# Combinations (k, delta, n): x = k (1 - delta) n. The first two share x = 1.6 (computed
# as 1.5999999999999996 and 1.6000000000000014 in floats), the next two x = 3.2, the
# fifth (x = 4.8) is alone, and depth infinity has no x.
COMBINATIONS: list[tuple[int | None, float, int]] = [
    (1, 0.9, 16),
    (2, 0.95, 16),
    (2, 0.9, 16),
    (4, 0.95, 16),
    (3, 0.9, 16),
    (None, 0.9, 16),
]


def _experiment(value: Any, replications: int = 6) -> StoredExperiment:
    config = ExperimentConfig.model_validate(
        {
            "name": "hand",
            "base": {
                "market": talamas_w(delta=0.98).model_dump(mode="json"),
                "population": {"kind": "local_talamas", "depth": 1},
            },
            "replications": replications,
            "seed": 0,
        }
    )
    rows = [
        {
            "replication": r,
            "run_seed": r,
            "reference": False,
            "population.depth": k,
            "delta": delta,
            "n": n,
            "chi": 0.5,
            "w1_to_reference": value(k, delta, n, r),
            "commit": "c" * 40,
            "dirty": False,
            "code_fingerprint": "f" * 64,
            **VERSIONS,
        }
        for k, delta, n in COMBINATIONS
        for r in range(replications)
    ]
    table = pd.DataFrame(rows)
    table["population.depth"] = table["population.depth"].astype("Int64")
    return StoredExperiment(config, table, pd.DataFrame())


def _by_x(k: int | None, delta: float, n: int, r: int) -> float:
    """A metric of x alone, plus a replication effect that pairing removes."""
    x = 0.0 if k is None else k * (1 - delta) * n
    return math.exp(-x) + 0.1 * r


def test_a_metric_of_x_alone_shows_no_rejection():
    report = collapse_test(_experiment(_by_x), "w1_to_reference")
    # Two groups of two combinations each: two contrasts; x = 4.8 is alone.
    assert [round(c.x, 6) for c in report.contrasts] == [1.6, 3.2]
    assert report.rejected == 0
    assert report.largest_within is not None
    assert report.largest_within < 1e-12
    assert set(report.means["x"].round(6)) == {1.6, 3.2, 4.8}
    assert_close(report.across_range or 0.0, math.exp(-1.6) - math.exp(-4.8), 1e-12)
    first = report.means.iloc[0]
    assert (first["chi^k"], first["exp(-x)"]) == (0.5, math.exp(-1.6))


def test_noise_without_an_effect_is_not_rejected_by_the_p_value():
    # Paired differences of +-0.01 that average to zero in every group: the t statistic is
    # 0 and p = 1, through the test itself (the values are far from ties).
    def noisy(k: int | None, delta: float, n: int, r: int) -> float:
        sign = 1 if (r + (k or 0)) % 2 == 0 else -1
        return _by_x(k, delta, n, r) + 0.01 * sign

    report = collapse_test(_experiment(noisy), "w1_to_reference")
    assert report.rejected == 0
    assert all(c.p_value > 0.05 for c in report.contrasts)
    assert report.largest_within is not None
    assert report.largest_within < 1e-12


def test_a_depth_effect_is_rejected():
    # The same metric plus 0.05 k, with replication noise of its own: a k effect within
    # each iso-x group, which the paired contrasts detect.
    def with_k(k: int | None, delta: float, n: int, r: int) -> float:
        noise = 0.001 * ((r * 7 + (k or 0) * 3) % 5)
        return _by_x(k, delta, n, r) + 0.05 * (k or 0) + noise

    report = collapse_test(_experiment(with_k, replications=8), "w1_to_reference")
    assert report.rejected == 2


def test_a_repeated_combination_or_a_missing_column_is_an_error():
    experiment = _experiment(_by_x)
    doubled = pd.concat([experiment.table, experiment.table.iloc[:1]], ignore_index=True)
    with pytest.raises(AnalysisError, match="repeats within replication"):
        collapse_test(replace(experiment, table=doubled), "w1_to_reference")
    with pytest.raises(AnalysisError, match="needs the column 'chi'"):
        collapse_test(
            replace(experiment, table=experiment.table.drop(columns="chi")), "w1_to_reference"
        )


W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")


def _twin(name: str, arithmetic: str, replications: int) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": name,
            "base": {
                "market": W_MARKET,
                "population": {"kind": "local_talamas", "depth": 1},
                "arithmetic": arithmetic,
            },
            "axes": [{"path": "population.depth", "values": [1, 2]}],
            "replications": replications,
            "seed": 3,
        }
    )


def test_float_runs_agree_with_their_exact_twin(tmp_path: Path):
    run_experiment(_twin("floats", "float", 2), tmp_path)
    run_experiment(_twin("exact", "exact", 1), tmp_path)
    floats, exact = load_results(tmp_path, "floats"), load_results(tmp_path, "exact")
    comparison = compare_arithmetic(floats, exact)
    # The twin's one replication: two grid points and one reference run.
    assert comparison.compared == 3
    assert comparison.flagged == ()
    assert max(comparison.largest.values()) < 1e-9
    # An injected difference of 1e-6 in one welfare value (about 56) is flagged.
    table = exact.table.copy()
    welfare = table["welfare"].to_numpy(dtype=float, copy=True)
    welfare[0] += 1e-6
    table["welfare"] = welfare
    injected = compare_arithmetic(floats, replace(exact, table=table))
    assert [f.column for f in injected.flagged] == ["welfare"]


def test_the_spot_check_refuses_mismatched_designs(tmp_path: Path):
    run_experiment(_twin("floats", "float", 1), tmp_path)
    other = _twin("exact", "exact", 1).model_copy(update={"seed": 4})
    run_experiment(other, tmp_path)
    floats, exact = load_results(tmp_path, "floats"), load_results(tmp_path, "exact")
    with pytest.raises(AnalysisError, match="differ in more than arithmetic"):
        compare_arithmetic(floats, exact)
    with pytest.raises(AnalysisError, match="float experiment with an exact one"):
        compare_arithmetic(exact, floats)


def test_reference_runs_of_several_markets_are_matched_by_their_market(tmp_path: Path):
    # Two discount factors: two reference runs per replication, told apart by delta.
    def twin(name: str, arithmetic: str) -> ExperimentConfig:
        return _twin(name, arithmetic, 2).model_copy(
            update={
                "axes": (
                    *_twin(name, arithmetic, 2).axes,
                    Axis(path="market.delta", values=(0.9, 0.98)),
                )
            }
        )

    run_experiment(twin("floats", "float"), tmp_path)
    run_experiment(twin("exact", "exact"), tmp_path)
    comparison = compare_arithmetic(
        load_results(tmp_path, "floats"), load_results(tmp_path, "exact")
    )
    # 2 depths x 2 deltas x 2 replications, plus 2 x 2 reference runs.
    assert comparison.compared == 12
    assert comparison.flagged == ()


def test_the_spot_check_refuses_matched_runs_with_different_seeds(tmp_path: Path):
    # Matching on grid point and replication assumes both sides drew the same markets;
    # a run seed that differs means they did not, and the comparison is refused.
    run_experiment(_twin("floats", "float", 1), tmp_path)
    run_experiment(_twin("exact", "exact", 1), tmp_path)
    floats, exact = load_results(tmp_path, "floats"), load_results(tmp_path, "exact")
    table = exact.table.copy()
    table["run_seed"] = table["run_seed"] + 1
    with pytest.raises(AnalysisError, match="different run seeds"):
        compare_arithmetic(floats, replace(exact, table=table))
