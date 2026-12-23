"""The study machinery: registering studies, `analyze` and `barnet analyze`.

Research studies live in the projects that declare them; these tests exercise the
machinery with the test-only studies of ``tests/study_support.py``.
The Market W values are the hand values of tests/test_metrics.py.
"""

from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from barnet.analysis import AnalysisError, Study, analyze, register_study, sign_counts, study_named
from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from barnet.experiments.cli import main
from tests.study_support import GAP_CLAIM, SWEEP_STUDY

DAY = date(2026, 11, 28)
W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")


def _w_experiment(**fields: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "w_sweep",
        "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
        "seed": 0,
        "study": SWEEP_STUDY.name,
    }
    return ExperimentConfig.model_validate(data | fields)


def test_a_study_on_market_w_reports_its_claim_summary_and_signs(tmp_path: Path):
    # Delta(1) = -221/10609: "Delta(k) >= 0" has one counterexample.
    run_experiment(_w_experiment(), tmp_path)
    report = analyze(
        load_results(tmp_path, "w_sweep"), day=DAY, config_path="w.json", allow_mixed=True
    )
    (line,) = report.evidence[:1]
    assert GAP_CLAIM in line
    assert "1 counterexample" in line
    assert f"worst measure {float(Fraction(221, 10609)):.3g}" in line
    assert "(`barnet run w.json`" in line
    assert "## mean Delta(k) by depth" in report.markdown
    assert "## markets by the sign of Delta(k)" in report.markdown


def test_sign_counts_pool_replications_per_arm(tmp_path: Path):
    run_experiment(_w_experiment(), tmp_path)
    counts = sign_counts(load_results(tmp_path, "w_sweep"), "dispersion_gap")
    at_1 = counts[counts["population.depth"] == 1].iloc[0]
    assert (at_1["positive"], at_1["zero"], at_1["negative"]) == (0, 0, 1)
    assert counts[counts["population.depth"].isna()].iloc[0]["zero"] == 1


def test_an_experiment_without_a_study_or_with_an_unknown_one_is_an_error(tmp_path: Path):
    run_experiment(_w_experiment(study=None, name="plain"), tmp_path)
    with pytest.raises(AnalysisError, match="names no study"):
        analyze(load_results(tmp_path, "plain"), day=DAY, config_path="p.json", allow_mixed=True)
    with pytest.raises(AnalysisError, match="unknown study 'other'"):
        study_named("other")


def test_a_study_name_can_be_registered_once():
    with pytest.raises(ValueError, match="already registered"):
        register_study(Study(SWEEP_STUDY.name, "a second study under the same name"))
    assert study_named(SWEEP_STUDY.name) is SWEEP_STUDY


def test_the_study_field_round_trips_and_changes_no_run(tmp_path: Path):
    with_study = run_experiment(_w_experiment(), tmp_path / "a").table
    without = run_experiment(_w_experiment(study=None), tmp_path / "b").table
    assert list(with_study["run_id"]) == list(without["run_id"])
    config = _w_experiment()
    assert ExperimentConfig.model_validate_json(config.model_dump_json()) == config


def test_barnet_analyze_prints_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    path = tmp_path / "w.json"
    path.write_text(_w_experiment().model_dump_json())
    store = str(tmp_path / "store")
    assert main(["analyze", str(path), "--store", store]) == 1
    assert "no experiment 'w_sweep'" in capsys.readouterr().err
    assert main(["run", str(path), "--store", store]) == 0
    capsys.readouterr()
    assert main(["analyze", str(path), "--store", store, "--allow-mixed"]) == 0
    output = capsys.readouterr().out
    assert output.startswith("# w_sweep: Test study")
    assert f"· simulation · {GAP_CLAIM}" in output


def test_barnet_analyze_refuses_a_changed_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "w.json"
    path.write_text(_w_experiment().model_dump_json())
    store = str(tmp_path / "store")
    assert main(["run", str(path), "--store", store]) == 0
    path.write_text(_w_experiment(seed=1).model_dump_json())
    assert main(["analyze", str(path), "--store", store, "--allow-mixed"]) == 1
    assert "differs from" in capsys.readouterr().err
