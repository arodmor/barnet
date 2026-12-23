"""Sensitivity analysis of sampled experiments, and the `sensitivity` study (6b, 02)."""

import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from barnet.analysis import AnalysisError, analyze
from barnet.analysis.sensitivity import (
    ParameterIndex,
    indices,
    noise_share,
    noise_variance,
    sensitivity,
)
from barnet.experiments import SampleSettings, load_results, run_experiment
from barnet.experiments.cli import main
from tests.sensitivity_support import market_w_sampled, random_sampled

DAY = date(2026, 11, 29)


def _by(found: tuple[ParameterIndex, ...]) -> dict[tuple[str, str], ParameterIndex]:
    return {(i.parameter, i.index): i for i in found}


def _ishigami(x1: float, x2: float, x3: float) -> float:
    return math.sin(x1) + 7 * math.sin(x2) ** 2 + 0.1 * x3**4 * math.sin(x1)


def test_sobol_indices_of_the_ishigami_function():
    # Ishigami (a = 7, b = 0.1) on [-pi, pi]^3: S1 = (0.3139, 0.4424, 0), ST = (0.5576,
    # 0.4424, 0.2437) (Saltelli et al. 2008, §3). Each estimate must lie within 2.5 of
    # its 95% bootstrap half-widths (about 4.9 standard errors) of the truth, so a false
    # failure has probability below 1e-5 for the six indices together.
    names = ["x1", "x2", "x3"]
    settings = SampleSettings.model_validate(
        {
            "method": "saltelli",
            "size": 1024,
            "parameters": [{"path": n, "low": -math.pi, "high": math.pi} for n in names],
        }
    )
    sample = settings.draw(seed=4)
    values = np.array([_ishigami(*(p[n] for n in names)) for p in sample.values])
    found = _by(indices(settings, sample.unit, values, seed=1))
    truth = {
        ("x1", "S1"): 0.3139,
        ("x2", "S1"): 0.4424,
        ("x3", "S1"): 0.0,
        ("x1", "ST"): 0.5576,
        ("x2", "ST"): 0.4424,
        ("x3", "ST"): 0.2437,
    }
    for key, expected in truth.items():
        index = found[key]
        assert index.low is not None
        assert index.high is not None
        half = (index.high - index.low) / 2
        assert abs(index.estimate - expected) <= 2.5 * half, (key, index)


def test_linear_functions_have_known_sobol_and_morris_indices():
    # Y = 1 x + 2 y + 0 z on unit ranges: S1 = ST = a_i^2 / sum a_j^2 = (0.2, 0.8, 0),
    # and every elementary effect of a linear function is a_i (high - low) exactly.
    names = ["x", "y", "z"]
    weights = (1.0, 2.0, 0.0)

    def settings(method: str, size: int) -> SampleSettings:
        parameters = [{"path": n, "low": 0, "high": 1} for n in names]
        return SampleSettings.model_validate(
            {"method": method, "size": size, "parameters": parameters}
        )

    def linear(values: dict[str, float | int]) -> float:
        return sum(w * values[n] for w, n in zip(weights, names, strict=True))

    sobol = settings("saltelli", 1024)
    sample = sobol.draw(seed=8)
    found = _by(indices(sobol, sample.unit, np.array([linear(p) for p in sample.values]), seed=2))
    for name, share in zip(names, (0.2, 0.8, 0.0), strict=True):
        for kind in ("S1", "ST"):
            index = found[name, kind]
            assert index.low is not None
            assert index.high is not None
            # z has no effect, so its interval can have width 0: 1e-9 absorbs rounding.
            assert abs(index.estimate - share) <= 2.5 * (index.high - index.low) / 2 + 1e-9
    morris = settings("morris", 10)
    sample = morris.draw(seed=8)
    found = _by(indices(morris, sample.unit, np.array([linear(p) for p in sample.values]), seed=2))
    for name, weight in zip(names, weights, strict=True):
        assert abs(found[name, "mu_star"].estimate - weight) < 1e-12
        assert abs(found[name, "sigma"].estimate) < 1e-12


def test_a_parameter_the_metric_ignores_has_no_effect_and_delta_has_one(tmp_path: Path):
    run_experiment(market_w_sampled(), tmp_path)
    report = sensitivity(
        load_results(tmp_path, "w-sensitivity"), "price_variance", allow_mixed=True
    )
    (arm,) = report.arms
    assert arm.status == "defined"
    found = _by(arm.indices)
    # Exact runs on a fixed market: the depth has no effect at all, so its total index
    # is 0 exactly but for rounding in the estimator (sums of about 128 products of
    # prices near 40: 1e-9 is far above that and far below any real effect). Delta
    # drives all the variance, so its true S_T is 1; 0.5 leaves its bootstrap interval
    # half its width (a deterministic function: the only error is the estimator's).
    assert abs(found["population.depth", "ST"].estimate) < 1e-9
    delta = found["market.delta", "ST"]
    assert delta.low is not None
    assert delta.low > 0.5
    # No noise: every replication of a point is the same exact run of the same market.
    assert arm.noise_share == 0.0
    assert not arm.flagged


def test_a_constant_metric_is_reported_as_constant(tmp_path: Path):
    # At depth >= 2 on Market W nothing is rejected, whatever delta.
    run_experiment(market_w_sampled(), tmp_path)
    report = sensitivity(
        load_results(tmp_path, "w-sensitivity"), "rejection_rate", allow_mixed=True
    )
    assert [arm.status for arm in report.arms] == ["constant"]
    assert report.arms[0].indices == ()


def test_morris_indices_rank_delta_above_the_depth(tmp_path: Path):
    run_experiment(market_w_sampled(method="morris", size=8), tmp_path)
    report = sensitivity(load_results(tmp_path, "w-sensitivity"), "price_mean", allow_mixed=True)
    found = _by(report.arms[0].indices)
    # Exact runs: the depth's elementary effects are 0 but for rounding. The mean price
    # rises from 42.2 to 43.9 as delta goes from 0.8 to 0.99 (monotone), so delta's
    # effects per unit of its range are 1.5 to 1.8: above 1 with no noise to allow for.
    assert abs(found["population.depth", "mu_star"].estimate) < 1e-9
    assert found["market.delta", "mu_star"].estimate > 1.0


def test_the_noise_share_cancels_common_offsets_and_measures_the_rest():
    # Y_r(x) = f(x) + c_r + e_r(x) at 400 points, R = 10: var f = 0.09, e ~ N(0, 1), so
    # the noise of a mean is 0.1 and the true share 0.1 / 0.19 = 0.526. The common
    # offset c_r ~ N(0, 10^2) is the same at every point (common seeds) and must cancel.
    # With 400 points each variance has a relative standard error of about 7%, the
    # ratio about 10%: 0.2 is about 4 standard errors (false failure below 1e-4).
    rng = np.random.default_rng(11)
    f = rng.uniform(0, 1, 400) * math.sqrt(12) * 0.3
    offsets = rng.normal(0, 10, 10)
    points = [{r: float(fx + offsets[r] + rng.normal()) for r in range(10)} for fx in f]
    share = noise_share(points)
    assert share is not None
    assert abs(share - 0.1 / 0.19) < 0.2


def test_without_noise_the_share_is_zero_whatever_the_common_offsets():
    rng = np.random.default_rng(12)
    f = rng.uniform(0, 1, 50)
    offsets = rng.normal(0, 10, 10)
    share = noise_share([{r: float(fx + offsets[r]) for r in range(10)} for fx in f])
    assert share is not None
    # Exact cancellation but for rounding of means of values near 10.
    assert abs(share) < 1e-12


def test_a_point_without_a_value_in_one_half_leaves_the_share_unknown():
    assert noise_share([{0: 1.0, 2: 2.0}, {0: 1.0, 1: 3.0}]) is None


def test_a_noise_share_needs_points_whose_means_vary():
    with pytest.raises(ValueError, match="needs at least 2 sample points"):
        noise_share([{0: 1.0, 1: 2.0}])
    with pytest.raises(ValueError, match="do not vary"):
        noise_share([{0: 1.0, 1: 2.0}, {0: 2.0, 1: 1.0}])


def test_with_one_replication_the_noise_is_unknown_and_flagged(tmp_path: Path):
    run_experiment(random_sampled(1), tmp_path)
    report = sensitivity(
        load_results(tmp_path, "random-sensitivity"), "trade_rate", allow_mixed=True
    )
    assert all(arm.noise_share is None and arm.flagged for arm in report.arms)


def test_a_metric_missing_at_some_point_leaves_the_arm_undefined(tmp_path: Path):
    # Sparse markets: at some sample points no replication trades, so the mean price is
    # missing there and the indices are not computed (the trade rate, defined everywhere,
    # still has them).
    run_experiment(random_sampled(1, link=(0.0, 0.8)), tmp_path)
    stored = load_results(tmp_path, "random-sensitivity")
    report = sensitivity(stored, "price_mean", allow_mixed=True)
    for arm in report.arms:
        assert arm.status == "undefined"
        assert 0 < arm.missing_points < report.points
        assert arm.indices == ()
    rates = sensitivity(stored, "trade_rate", allow_mixed=True)
    assert all(arm.status == "defined" for arm in rates.arms)


def test_sensitivity_needs_a_morris_or_saltelli_sample(tmp_path: Path):
    run_experiment(market_w_sampled(method="random", size=5), tmp_path)
    with pytest.raises(AnalysisError, match="no sensitivity indices"):
        sensitivity(load_results(tmp_path, "w-sensitivity"), "price_mean", allow_mixed=True)


def test_sensitivity_needs_a_column_of_the_experiment(tmp_path: Path):
    run_experiment(market_w_sampled(), tmp_path / "s")
    with pytest.raises(AnalysisError, match="not a column"):
        sensitivity(load_results(tmp_path / "s", "w-sensitivity"), "welfare", allow_mixed=True)


def test_the_sensitivity_study_reports_every_metric(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    config = market_w_sampled(size=16)
    run_experiment(config, tmp_path)
    report = analyze(
        load_results(tmp_path, "w-sensitivity"), day=DAY, config_path="w.json", allow_mixed=True
    )
    assert "## sensitivity of price_variance (Sobol, 64 points, R = 2)" in report.markdown
    assert "| arm | parameter | S1 | S1 95% CI | ST | ST 95% CI |" in report.markdown
    assert "rejection_rate: constant in every arm" in report.markdown
    assert any(
        line.startswith(
            "2026-11-29 · simulation · sensitivity of price_variance "
            "(Sobol, 64 points, 1000 bootstrap resamples)"
        )
        for line in report.evidence
    )
    path = tmp_path / "w.json"
    path.write_text(config.model_dump_json())
    assert main(["analyze", str(path), "--store", str(tmp_path), "--allow-mixed"]) == 0
    assert "noise share" in capsys.readouterr().out


def test_the_study_reports_morris_indices(tmp_path: Path):
    run_experiment(market_w_sampled(method="morris", size=4), tmp_path / "w")
    morris_report = analyze(
        load_results(tmp_path / "w", "w-sensitivity"),
        day=DAY,
        config_path="w.json",
        allow_mixed=True,
    )
    assert "| arm | parameter | mu* | mu* 95% CI | sigma |" in morris_report.markdown


def test_the_study_reports_undefined_arms_and_unknown_noise(tmp_path: Path):
    run_experiment(random_sampled(1, link=(0.0, 0.8)), tmp_path / "r")
    sparse = analyze(
        load_results(tmp_path / "r", "random-sensitivity"),
        day=DAY,
        config_path="r.json",
        allow_mixed=True,
    )
    assert "population.depth=1: undefined (missing at" in sparse.markdown
    assert "noise share unknown (one replication) (flagged" in sparse.markdown
    price = next(line for line in sparse.evidence if "sensitivity of price_mean" in line)
    assert "population.depth=1: undefined" in price


def test_the_noise_variance_is_that_of_one_point_mean():
    # The process of the noise-share test: e ~ N(0, 1) over R = 10, so one point mean
    # has noise variance 0.1, whatever the common offsets. Over 400 points the estimate
    # has a relative standard error of about sqrt(2 / 399) = 7%: 0.03 is 4 of them, a
    # false failure with probability about 6e-5 (two-sided normal).
    rng = np.random.default_rng(13)
    f = rng.uniform(0, 1, 400)
    offsets = rng.normal(0, 10, 10)
    points = [{r: float(fx + offsets[r] + rng.normal()) for r in range(10)} for fx in f]
    variance = noise_variance(points)
    assert variance is not None
    assert abs(variance - 0.1) < 0.03


def test_an_arm_carries_its_point_means(tmp_path: Path):
    run_experiment(market_w_sampled(), tmp_path)
    stored = load_results(tmp_path, "w-sensitivity")
    (arm,) = sensitivity(stored, "price_mean", allow_mixed=True).arms
    # 32 x (2 + 2) = 128 Saltelli points, in sample order.
    assert len(arm.means) == 128
    table = stored.table[~stored.table["reference"]]
    assert arm.means[0] == table[table["sample_point"] == 0]["price_mean"].mean()


def test_exact_runs_have_no_noise_variance(tmp_path: Path):
    # Every replication of a point is the same exact run of the same market.
    run_experiment(market_w_sampled(), tmp_path)
    (arm,) = sensitivity(
        load_results(tmp_path, "w-sensitivity"), "price_mean", allow_mixed=True
    ).arms
    assert arm.noise_variance == 0.0
