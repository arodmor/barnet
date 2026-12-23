"""Coverage of simulated intervals by exact values, and the `simulation` study (5b, 04).

Stationary populations are evaluated exactly by the twin, so the exact metric values are
the truth the simulated 95% batch-means intervals must cover about 95% of the time.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from barnet.analysis import AnalysisError, analyze, coverage
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from barnet.experiments.cli import main
from tests.experiment_support import RANDOM_3X3

DAY = date(2026, 11, 28)
SIMULATION: dict[str, Any] = {
    "chains": 4,
    "initial_periods": 2_000,
    "max_periods": 2_000,
    "batches": 20,
    "target": {"metric": "trade_rate", "half_width": 1.0},
}


def _pair(tmp_path: Path, replications: int = 15) -> tuple[ExperimentConfig, ExperimentConfig]:
    base: dict[str, Any] = {
        "name": "stationary",
        "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, None]}],
        "replications": replications,
        "seed": 12,
        "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "distance"}],
        "study": "simulation",
    }
    simulated = ExperimentConfig.model_validate(base | {"simulation": SIMULATION})
    exact = ExperimentConfig.model_validate(base | {"name": "stationary-exact"})
    run_experiment(simulated, tmp_path)
    run_experiment(exact, tmp_path)
    return simulated, exact


def test_simulated_intervals_cover_the_exact_values(tmp_path: Path):
    # 30 runs (two depths x 15 replications) on random 3 x 3 markets: each metric's
    # coverage is checked against 0.95 with a 99.9% Clopper-Pearson interval, so a
    # false flag has probability about 5e-4 per metric for a fresh seed (fixed here).
    _pair(tmp_path)
    report = coverage(
        load_results(tmp_path, "stationary"),
        load_results(tmp_path, "stationary-exact"),
        allow_mixed=True,
    )
    names = {m.metric for m in report.metrics}
    assert {"trade_rate", "rejection_rate", "idle_rate", "price_mean"} <= names
    # Columns that are not smooth have no intervals to check, and are listed apart.
    assert report.without_intervals == ("abs_dispersion_gap", "w1_to_reference")
    assert not names & set(report.without_intervals)
    for metric in report.metrics:
        assert metric.compared + metric.missing == 30
        assert not metric.flagged, metric


def test_intervals_that_are_too_narrow_are_flagged(tmp_path: Path):
    # The same runs with every interval shifted off its estimate by its own width: no
    # interval covers the truth, and coverage is flagged (power). Zero-width intervals
    # are widened to 1e-3 (far above the 1e-12 tie tolerance) so that they move too; a
    # metric needs 5 runs for 0/5 to fall below 0.95 at 99.9% confidence (upper bound
    # 0.75).
    _pair(tmp_path, replications=5)
    simulated = load_results(tmp_path, "stationary")
    shifted = simulated.intervals.copy()
    width = (shifted["high"] - shifted["low"]).clip(lower=1e-3)
    shifted["low"] = shifted["high"] + width
    shifted["high"] = shifted["low"] + width
    report = coverage(
        replace(simulated, intervals=shifted),
        load_results(tmp_path, "stationary-exact"),
        allow_mixed=True,
    )
    assert all(m.flagged for m in report.metrics if m.compared >= 5)


def test_coverage_needs_a_simulated_and_an_exact_experiment(tmp_path: Path):
    _pair(tmp_path, replications=2)
    simulated, exact = (
        load_results(tmp_path, "stationary"),
        load_results(tmp_path, "stationary-exact"),
    )
    with pytest.raises(AnalysisError, match="simulated experiment with an exact one"):
        coverage(exact, simulated)


def test_coverage_refuses_experiments_of_different_designs(tmp_path: Path):
    _pair(tmp_path, replications=2)
    simulated, exact = (
        load_results(tmp_path, "stationary"),
        load_results(tmp_path, "stationary-exact"),
    )
    other = replace(exact, config=exact.config.model_copy(update={"seed": 13}))
    with pytest.raises(AnalysisError, match="differ in more than simulation"):
        coverage(simulated, other)


def test_the_simulation_study_needs_its_twin_and_reports_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    simulated_config, _ = _pair(tmp_path, replications=3)
    simulated = load_results(tmp_path, "stationary")
    with pytest.raises(AnalysisError, match="needs the exact twin"):
        analyze(simulated, day=DAY, config_path="s.json", allow_mixed=True)
    path = tmp_path / "stationary.json"
    path.write_text(simulated_config.model_dump_json())
    assert main(["analyze", str(path), "--store", str(tmp_path), "--allow-mixed"]) == 0
    output = capsys.readouterr().out
    assert "## coverage of 95% batch-means intervals" in output
    assert "share of runs that met the target: 1.000" in output
    assert "no intervals (not smooth): abs_dispersion_gap, w1_to_reference" in output
    assert "· simulation · coverage of 95% batch-means intervals: " in output


def test_coverage_refuses_matched_runs_with_different_seeds(tmp_path: Path):
    _pair(tmp_path, replications=2)
    simulated, exact = (
        load_results(tmp_path, "stationary"),
        load_results(tmp_path, "stationary-exact"),
    )
    table = exact.table.copy()
    table["run_seed"] = table["run_seed"] + 1
    with pytest.raises(AnalysisError, match="different run seeds"):
        coverage(simulated, replace(exact, table=table), allow_mixed=True)


def test_the_twin_can_be_named_on_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    simulated_config, exact_config = _pair(tmp_path, replications=3)
    renamed = exact_config.model_copy(update={"name": "truth"})
    run_experiment(renamed, tmp_path)
    path = tmp_path / "stationary.json"
    path.write_text(simulated_config.model_dump_json())
    store = ["--store", str(tmp_path), "--allow-mixed"]
    assert main(["analyze", str(path), *store, "--twin", "truth"]) == 0
    assert "## coverage of 95% batch-means intervals" in capsys.readouterr().out
    assert main(["analyze", str(path), *store, "--twin", "missing"]) == 1
