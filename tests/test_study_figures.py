"""Figures declared by studies, written by `barnet analyze --figures`."""

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from barnet.analysis import AnalysisError, MarketSweep, StudyReport, analyze
from barnet.analysis.study_figures import NetworkFigure, SweepFigure, write_figures
from barnet.conjectures import Verdict
from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, StoredExperiment, load_results, run_experiment
from barnet.experiments.cli import main
from tests.sensitivity_support import market_w_sampled
from tests.study_support import SENSITIVITY_STUDY, SWEEP_STUDY

DAY = date(2026, 11, 29)
W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")


def _config() -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "w_sweep",
            "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
            "seed": 0,
            "study": SWEEP_STUDY.name,
        }
    )


def _stored(tmp_path: Path) -> StoredExperiment:
    run_experiment(_config(), tmp_path)
    return load_results(tmp_path, "w_sweep")


def test_a_sweep_study_writes_its_declared_figures(tmp_path: Path):
    figures = tmp_path / "figures"
    report = analyze(
        _stored(tmp_path),
        day=DAY,
        config_path="w.json",
        allow_mixed=True,
        figures_dir=figures,
    )
    assert len(report.figures) == len(SWEEP_STUDY.figures) == 3
    pairs = zip(report.figures, SWEEP_STUDY.figures, strict=True)
    for n, (written, spec) in enumerate(pairs, 1):
        names = sorted(p.name for p in written.files)
        stem = f"{SWEEP_STUDY.name}-{n}-{spec.kind}"
        assert names == [f"{stem}.pdf", f"{stem}.png"]
        assert all(p.exists() and p.stat().st_size > 0 for p in written.files)
        assert written.caption in report.markdown
    assert "## figures" in report.markdown


def test_a_study_can_write_its_figures_as_pgf_too(tmp_path: Path):
    report = analyze(
        _stored(tmp_path),
        day=DAY,
        config_path="w.json",
        allow_mixed=True,
        figures_dir=tmp_path / "figures",
        figure_formats=("pdf", "png", "pgf"),
    )
    for written in report.figures:
        assert sorted(p.suffix for p in written.files) == [".pdf", ".pgf", ".png"]


def test_barnet_analyze_writes_pgf_with_the_pgf_flag(tmp_path: Path):
    config = _config()
    run_experiment(config, tmp_path / "store")
    path = tmp_path / "w.json"
    path.write_text(config.model_dump_json())
    figures = tmp_path / "figures"
    arguments = ["analyze", str(path), "--store", str(tmp_path / "store"), "--allow-mixed"]
    assert main([*arguments, "--figures", str(figures), "--pgf"]) == 0
    assert len(list(figures.glob("*.pgf"))) == len(SWEEP_STUDY.figures)


def test_barnet_analyze_refuses_pgf_without_a_figure_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "w.json"
    path.write_text(_config().model_dump_json())
    assert main(["analyze", str(path), "--store", str(tmp_path), "--pgf"]) == 2
    assert "--pgf needs --figures" in capsys.readouterr().err


def test_figure_files_carry_their_provenance_and_are_reproducible(tmp_path: Path):
    stored = _stored(tmp_path)
    first = analyze(
        stored, day=DAY, config_path="w.json", allow_mixed=True, figures_dir=tmp_path / "a"
    )
    second = analyze(
        stored, day=DAY, config_path="w.json", allow_mixed=True, figures_dir=tmp_path / "b"
    )
    for one, other in zip(first.figures, second.figures, strict=True):
        for a, b in zip(one.files, other.files, strict=True):
            assert a.read_bytes() == b.read_bytes(), a.name
    png = next(p for p in first.figures[0].files if p.suffix == ".png")
    with Image.open(png) as image:
        description = image.info["Description"]
    assert isinstance(description, str)
    assert "barnet run w.json" in description
    assert "seed 0" in description
    pdf = next(p for p in first.figures[0].files if p.suffix == ".pdf")
    assert b"barnet run w.json" in pdf.read_bytes()
    assert b"CreationDate" not in pdf.read_bytes()


def test_without_a_figure_directory_the_report_has_no_figures(tmp_path: Path):
    report = analyze(_stored(tmp_path), day=DAY, config_path="w.json", allow_mixed=True)
    assert report.figures == ()
    assert "## figures" not in report.markdown


def _always(_: MarketSweep) -> Verdict:
    return Verdict(holds=True)


def test_a_network_of_a_missing_counterexample_is_skipped_and_said(tmp_path: Path):
    written = write_figures(
        (NetworkFigure("holds everywhere", "submarket"), SweepFigure("trade_rate")),
        _stored(tmp_path),
        {"holds everywhere": _always},
        study="test",
        directory=tmp_path / "figures",
        provenance="test",
        allow_mixed=True,
    )
    assert written[0].files == ()
    assert "no counterexample to draw" in written[0].caption
    assert len(written[1].files) == 2


def test_a_figure_of_an_unknown_claim_is_an_error(tmp_path: Path):
    with pytest.raises(AnalysisError, match="no claim 'missing'"):
        write_figures(
            (NetworkFigure("missing", "submarket"),),
            _stored(tmp_path),
            {},
            study="test",
            directory=tmp_path / "figures",
            provenance="test",
            allow_mixed=True,
        )


def test_barnet_analyze_writes_figures_on_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    _stored(tmp_path)
    path = tmp_path / "w.json"
    path.write_text(_config().model_dump_json())
    figures = tmp_path / "out"
    arguments = ["analyze", str(path), "--store", str(tmp_path), "--allow-mixed"]
    assert main([*arguments, "--figures", str(figures)]) == 0
    assert sorted(p.suffix for p in figures.iterdir()) == [".pdf"] * 3 + [".png"] * 3
    assert "## figures" in capsys.readouterr().out


def _dispersion_report(tmp_path: Path, method: str = "saltelli") -> StudyReport:
    # Market W sampled with rates and price moments only: Delta and W1 are absent.
    config = market_w_sampled(method=method, size=32 if method == "saltelli" else 4)
    run_experiment(config.model_copy(update={"study": SENSITIVITY_STUDY.name}), tmp_path)
    return analyze(
        load_results(tmp_path, "w-sensitivity"),
        day=DAY,
        config_path="w.json",
        allow_mixed=True,
        figures_dir=tmp_path / "figures",
    )


@pytest.fixture(scope="module")
def dispersion_report(tmp_path_factory: pytest.TempPathFactory) -> StudyReport:
    """One dispersion-sensitivity run on Market W, shared by the tests that only read it."""
    return _dispersion_report(tmp_path_factory.mktemp("dispersion"))


def test_a_sensitivity_study_writes_the_figures_of_present_metrics(
    dispersion_report: StudyReport,
):
    kinds = [p.name for f in dispersion_report.figures for p in f.files if p.suffix == ".pdf"]
    assert kinds == [
        "test_sensitivity-1-signal_noise.pdf",
        "test_sensitivity-2-main_effects.pdf",
        "test_sensitivity-3-sobol.pdf",
        "test_sensitivity-8-main_effects.pdf",
        "test_sensitivity-9-sobol.pdf",
    ]


def test_figures_of_absent_metrics_are_skipped_and_said(dispersion_report: StudyReport):
    assert "the experiment has no column dispersion_gap" in dispersion_report.markdown
    assert "the experiment has no column w1_to_reference" in dispersion_report.markdown


def test_sobol_figures_of_a_morris_sample_are_skipped_and_said(tmp_path: Path):
    report = _dispersion_report(tmp_path, method="morris")
    assert "Sobol bars need a Saltelli sample, not a morris one" in report.markdown
    assert not [p for f in report.figures for p in f.files if "sobol" in p.name]


def test_barnet_analyze_writes_sensitivity_figures(tmp_path: Path):
    config = market_w_sampled().model_copy(update={"study": SENSITIVITY_STUDY.name})
    run_experiment(config, tmp_path)
    path = tmp_path / "w.json"
    path.write_text(config.model_dump_json())
    figures = tmp_path / "out"
    arguments = ["analyze", str(path), "--store", str(tmp_path), "--allow-mixed"]
    assert main([*arguments, "--figures", str(figures)]) == 0
    assert (figures / "test_sensitivity-1-signal_noise.pdf").exists()


def test_the_sensitivity_study_draws_signal_against_noise(tmp_path: Path):
    run_experiment(market_w_sampled(), tmp_path)
    report = analyze(
        load_results(tmp_path, "w-sensitivity"),
        day=DAY,
        config_path="w.json",
        allow_mixed=True,
        figures_dir=tmp_path / "figures",
    )
    assert [p.name for p in report.figures[0].files] == [
        "sensitivity-1-signal_noise.pdf",
        "sensitivity-1-signal_noise.png",
    ]
