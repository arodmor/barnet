"""A metric against a network measure: CR1 OLS, binned means, studies."""

import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy.stats import t as student_t

from barnet.analysis import (
    AnalysisError,
    CovariateFigure,
    CovariateSpec,
    Study,
    analyze,
    cluster_ols,
    covariate_figure,
    covariate_summary,
    register_study,
)
from barnet.analysis.plots import BINNED, POINTS
from barnet.experiments import ExperimentConfig, StoredExperiment, load_results, run_experiment
from tests.approx import assert_all_close, assert_close
from tests.stats import Z_FALSE_FAILURE_1E6

SPECTRAL = "network.spectral_radius"

# --- cluster-robust OLS ----------------------------------------------------------------


def test_cr1_matches_hand_computed_values():
    # y = 1.1 + 1.1 x exactly by least squares; residuals (-0.1, 0.8, -1.3, 0.6). Cluster
    # scores: a (0.7, 0.8), b (-0.7, -0.8); meat [[0.98, 1.12], [1.12, 1.28]];
    # (X'X)^-1 = [[0.7, -0.3], [-0.3, 0.2]]; CR1 factor G/(G-1) (N-1)/(N-K) = 3. So the
    # slope's variance is 3 * 0.005 and the intercept's 3 * 0.125.
    fit = cluster_ols([1.0, 3.0, 2.0, 5.0], [[0.0, 1.0, 2.0, 3.0]], ["a", "a", "b", "b"])
    assert_close(fit.coefficients[0], 1.1, 1e-12)
    assert_close(fit.coefficients[1], 1.1, 1e-12)
    intercept, slope = fit.standard_errors
    assert intercept is not None
    assert slope is not None
    assert_close(slope, math.sqrt(0.015), 1e-12)
    assert_close(intercept, math.sqrt(0.375), 1e-12)
    interval = fit.interval(1)
    half = float(student_t.ppf(0.975, 1)) * math.sqrt(0.015)
    assert interval.low is not None
    assert interval.high is not None
    assert_close(interval.low, 1.1 - half, 1e-9)
    assert_close(interval.high, 1.1 + half, 1e-9)
    assert (interval.units, interval.method) == (2, "CR1")


def test_cr1_intervals_cover_a_known_slope_at_about_the_nominal_rate():
    # 2000 simulated data sets: 40 clusters of 4, a regressor and errors correlated
    # within clusters, heteroskedastic noise. Coverage is binomial around its true value,
    # within Z * sqrt(0.95 * 0.05 / 2000) with probability 1 - 1e-6. CR1 with t(G - 1)
    # under-covers slightly at finite G (0.938 at G = 30 in a probe of 4000); 0.015 is
    # allowed for that. Without clustering, coverage here falls far below 0.9.
    rng = np.random.default_rng(12)
    reps, groups = 2000, 40
    hits = 0
    for _ in range(reps):
        g = np.repeat(np.arange(groups), 4)
        x = rng.normal(size=groups)[g] + rng.normal(size=g.size)
        noise = rng.normal(size=groups)[g] + rng.normal(size=g.size) * (1 + 0.5 * np.abs(x))
        y = 1 + 0.5 * x + noise
        interval = cluster_ols(y.tolist(), [x.tolist()], g.tolist()).interval(1)
        assert interval.low is not None
        assert interval.high is not None
        hits += interval.low <= 0.5 <= interval.high
    tolerance = Z_FALSE_FAILURE_1E6 * math.sqrt(0.95 * 0.05 / reps) + 0.015
    assert abs(hits / reps - 0.95) <= tolerance


def test_a_constant_regressor_is_refused():
    with pytest.raises(AnalysisError, match="collinear"):
        cluster_ols([1.0, 2.0, 3.0], [[1.0, 1.0, 1.0]], [0, 1, 2])


def test_one_cluster_gives_no_interval():
    interval = cluster_ols([1.0, 2.0, 2.5], [[0.0, 1.0, 2.0]], [0, 0, 0]).interval(1)
    assert (interval.low, interval.high, interval.units) == (None, None, 1)


# --- on a stored experiment ------------------------------------------------------------


def _config(name: str = "covariates", **extra: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": name,
        "seed": 7,
        "base": {
            "market": {
                "topology": {
                    "kind": "random_bipartite",
                    "n_b": 6,
                    "n_s": 6,
                    "link_probability": 0.4,
                },
                "types": {"kind": "uniform"},
                "delta": 0.9,
            },
            "population": {"kind": "local_talamas", "depth": 1},
        },
        "axes": [
            {"path": "market.topology.link_probability", "values": [0.3, 0.6]},
            {"path": "population.depth", "values": [1, None]},
        ],
        "replications": 6,
        "metrics": [
            {"kind": "rates"},
            {"kind": "welfare"},
            {"kind": "network", "measures": [{"kind": "spectral_radius"}]},
        ],
    }
    return ExperimentConfig.model_validate(data | extra)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory: pytest.TempPathFactory) -> StoredExperiment:
    store = tmp_path_factory.mktemp("store")
    run_experiment(_config(), store)
    return load_results(store, "covariates")


def _arm_rows(experiment: StoredExperiment, depth: int | None) -> pd.DataFrame:
    table = experiment.table[~experiment.table["reference"]]
    if depth is None:
        return table[table["population.depth"].isna()]
    return table[table["population.depth"] == depth]


def test_binned_means_match_direct_computation(experiment: StoredExperiment):
    summary = covariate_summary(experiment, "trade_rate", SPECTRAL, bins=3, allow_mixed=True)
    assert [arm.arm for arm in summary.arms] == [
        {"population.depth": 1},
        {"population.depth": None},
    ]
    for arm, depth in zip(summary.arms, (1, None), strict=True):
        rows = _arm_rows(experiment, depth)
        x: npt.NDArray[np.float64] = rows[SPECTRAL].to_numpy(dtype=float)
        y: npt.NDArray[np.float64] = rows["trade_rate"].to_numpy(dtype=float)
        edges: npt.NDArray[np.float64] = np.unique(np.quantile(x, [0, 1 / 3, 2 / 3, 1]))
        which: npt.NDArray[np.intp] = np.searchsorted(edges[1:-1], x, side="right")
        expected = {b: float(y[which == b].mean()) for b in range(len(edges) - 1)}
        got = dict(enumerate(b.mean.estimate for b in arm.bins))
        assert_all_close(got, expected, 1e-12)
        assert sum(b.mean.units for b in arm.bins) == len(rows) == arm.observations
        fit = cluster_ols(y.tolist(), [x.tolist()], rows["replication"].tolist())
        assert arm.slope == fit.interval(1)
        assert arm.slope.units == 6


def test_the_paired_difference_matches_direct_computation(experiment: StoredExperiment):
    summary = covariate_summary(
        experiment, "welfare", SPECTRAL, bins=2, difference=(1, None), allow_mixed=True
    )
    (difference,) = summary.differences
    assert difference.arm == {}
    keys = ["replication", "market.topology.link_probability"]
    deep = _arm_rows(experiment, 1)[[*keys, "welfare", SPECTRAL]]
    full = _arm_rows(experiment, None)[[*keys, "welfare"]]
    merged = deep.merge(full, on=keys, suffixes=("", ".full"))
    y = (merged["welfare"] - merged["welfare.full"]).to_numpy(dtype=float)
    x = merged[SPECTRAL].to_numpy(dtype=float)
    fit = cluster_ols(y.tolist(), [x.tolist()], merged["replication"].tolist())
    assert_close(difference.slope.estimate, fit.coefficients[1], 1e-12)
    assert difference.observations == len(merged) == 12
    total = sum(b.mean.estimate * b.mean.units for b in difference.bins)
    assert_close(total, float(y.sum()), 1e-12)


def test_controls_enter_the_regression(experiment: StoredExperiment):
    summary = covariate_summary(
        experiment,
        "trade_rate",
        SPECTRAL,
        controls=("market.topology.link_probability",),
        allow_mixed=True,
    )
    rows = _arm_rows(experiment, 1)
    fit = cluster_ols(
        rows["trade_rate"].tolist(),
        [rows[SPECTRAL].tolist(), rows["market.topology.link_probability"].tolist()],
        rows["replication"].tolist(),
    )
    assert summary.arms[0].slope == fit.interval(1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"measure": "network.diameter"}, "no column network.diameter"),
        ({"difference": (1, None), "swept": "market.delta"}, "not a population axis"),
        ({"difference": (3, None)}, "no arm 3"),
        ({"bins": 0}, "at least 1"),
        ({"measure": "market.topology.link_probability", "difference": None}, None),
    ],
)
def test_covariate_errors(
    experiment: StoredExperiment, kwargs: dict[str, Any], message: str | None
) -> None:
    arguments: dict[str, Any] = {"measure": SPECTRAL} | kwargs
    measure = arguments.pop("measure")
    if message is None:  # an axis is a valid covariate too
        covariate_summary(experiment, "trade_rate", measure, allow_mixed=True, **arguments)
        return
    with pytest.raises(AnalysisError, match=message):
        covariate_summary(experiment, "trade_rate", measure, allow_mixed=True, **arguments)


def test_the_figure_draws_points_and_binned_means(experiment: StoredExperiment):
    figure = covariate_figure(experiment, "trade_rate", SPECTRAL, bins=3, allow_mixed=True)
    (axes,) = figure.axes
    points = [c for c in axes.collections if c.get_gid() == POINTS]
    assert len(points) == 2
    assert sum(len(c.get_offsets()) for c in points) == 24  # pyright: ignore[reportArgumentType]  reason: matplotlib stubs
    assert sum(1 for line in axes.lines if line.get_gid() == BINNED) == 2
    paired = covariate_figure(
        experiment, "welfare", SPECTRAL, difference=(1, None), allow_mixed=True
    )
    assert "minus" in paired.axes[0].get_ylabel()


def test_analyze_reports_and_draws_covariate_specs(tmp_path: Path):
    register_study(
        Study(
            "covariate-test",
            "Trade against the spectral radius",
            covariates=(
                CovariateSpec(
                    "Trade rate and spectral radius",
                    "trade_rate",
                    SPECTRAL,
                    bins=3,
                    difference=(1, None),
                ),
                CovariateSpec("Absent column", "trade_rate", "network.girth"),
            ),
            figures=(
                CovariateFigure("trade_rate", SPECTRAL, bins=3),
                CovariateFigure("trade_rate", "network.girth"),
            ),
        )
    )
    store = tmp_path / "store"
    run_experiment(_config(study="covariate-test"), store)
    report = analyze(
        load_results(store, "covariates"),
        day=date(2026, 12, 3),
        config_path="configs/covariates.json",
        allow_mixed=True,
        figures_dir=tmp_path / "figures",
    )
    assert "## Trade rate and spectral radius" in report.markdown
    assert "95% CI (CR1)" in report.markdown
    assert "population.depth 1 minus infinity (paired by market)" in report.markdown
    assert "(the column is not in this experiment)" in report.markdown
    (line,) = report.evidence
    assert line.startswith(
        "2026-12-03 · simulation · Trade rate and spectral radius: slope of trade_rate at "
        "population.depth 1 minus infinity on network.spectral_radius: "
    )
    assert "CR1, 6 clusters" in line
    drawn, skipped = report.figures
    assert {p.suffix for p in drawn.files} == {".pdf", ".png"}
    assert skipped.files == ()
    assert "no column network.girth" in skipped.caption
