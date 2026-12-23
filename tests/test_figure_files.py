"""Writing figures: PDF and PNG by default, PGF for LaTeX papers."""

import subprocess
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from barnet.analysis import LatexNotFoundError, save_figure
from barnet.analysis.figure_style import INK, new_figure, styled

PROVENANCE = "barnet run w.json, R = 2, seed 1, commit abc1234"


def _figure() -> Figure:
    with styled():
        figure, axes = new_figure("single")
        axes.plot([1, 2, 3], [0.2, 0.5, 0.4], color=INK, linewidth=1)
        axes.set_xticks([1, 2, 3], ["1", "2", "∞"])
        axes.set_xlabel("depth k, δ = 0.95")
        axes.set_ylabel("trade_rate & #trades, $S_T$")
    return figure


def test_by_default_a_figure_is_written_as_pdf_and_png(tmp_path: Path):
    files = save_figure(_figure(), tmp_path / "sweep", title="A sweep", provenance=PROVENANCE)
    assert [p.name for p in files] == ["sweep.pdf", "sweep.png"]
    assert all(p.stat().st_size > 0 for p in files)


def test_a_pgf_figure_starts_with_its_provenance(tmp_path: Path):
    (pgf,) = save_figure(
        _figure(), tmp_path / "sweep", title="A sweep", provenance=PROVENANCE, formats=("pgf",)
    )
    assert pgf.name == "sweep.pgf"
    header = pgf.read_text().splitlines()[:2]
    assert header == ["%% barnet figure: A sweep", f"%% provenance: {PROVENANCE}"]


def test_a_pgf_figure_is_byte_identical_when_written_again(tmp_path: Path):
    figure = _figure()
    (first,) = save_figure(
        figure, tmp_path / "a", title="t", provenance=PROVENANCE, formats=("pgf",)
    )
    (second,) = save_figure(
        figure, tmp_path / "b", title="t", provenance=PROVENANCE, formats=("pgf",)
    )
    assert first.read_bytes() == second.read_bytes()


def test_a_pgf_figure_sets_barnets_symbols_as_latex_math(tmp_path: Path):
    (pgf,) = save_figure(
        _figure(), tmp_path / "f", title="t", provenance=PROVENANCE, formats=("pgf",)
    )
    text = pgf.read_text()
    assert "∞" not in text
    assert "δ" not in text
    assert r"\infty" in text
    assert r"\delta" in text


def test_writing_a_pgf_figure_leaves_its_texts_unchanged(tmp_path: Path):
    figure = _figure()
    save_figure(figure, tmp_path / "f", title="t", provenance=PROVENANCE, formats=("pgf",))
    axes = figure.axes[0]
    assert [t.get_text() for t in axes.get_xticklabels()] == ["1", "2", "∞"]
    assert axes.get_xlabel() == "depth k, δ = 0.95"
    assert axes.get_ylabel() == "trade_rate & #trades, $S_T$"


def test_a_pgf_figure_compiles_in_a_latex_document(tmp_path: Path):
    save_figure(_figure(), tmp_path / "sweep", title="t", provenance=PROVENANCE, formats=("pgf",))
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n\\usepackage{pgf}\n\\begin{document}\n"
        "\\input{sweep.pgf}\n\\end{document}\n"
    )
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:]
    assert (tmp_path / "paper.pdf").stat().st_size > 0


def test_without_latex_asking_for_pgf_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(LatexNotFoundError, match=r"PGF needs LaTeX: pdflatex .*texlive-pictures"):
        save_figure(_figure(), tmp_path / "f", title="t", provenance=PROVENANCE, formats=("pgf",))
    assert not (tmp_path / "f.pgf").exists()


def test_an_unknown_format_is_rejected_naming_the_known_ones(tmp_path: Path):
    with pytest.raises(ValueError, match="unknown figure format 'svg'; known: pdf, png, pgf"):
        save_figure(_figure(), tmp_path / "f", title="t", provenance=PROVENANCE, formats=("svg",))  # type: ignore[arg-type]  reason: asserting the runtime check


def test_a_figure_is_written_into_a_directory_created_for_it(tmp_path: Path):
    files = save_figure(
        _figure(), tmp_path / "figures" / "sweep", title="t", provenance=PROVENANCE
    )
    assert [p.parent for p in files] == [tmp_path / "figures"] * 2
    assert all(p.exists() for p in files)
