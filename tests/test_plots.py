"""Figures from stored results: sweeps and per-market sweeps."""

import math
from pathlib import Path

import matplotlib as mpl
import pytest
from matplotlib.collections import LineCollection
from matplotlib.container import ErrorbarContainer

from barnet.analysis import AnalysisError, check_sweeps, summarize
from barnet.analysis.figure_style import legend_columns
from barnet.analysis.plots import COUNTEREXAMPLE, HOLDS, market_sweeps_figure, sweep_figure
from tests.plot_support import constant_trade_rate, experiment_of


def test_a_sweep_figure_draws_the_summary_means_and_intervals(tmp_path: Path):
    experiment = experiment_of(tmp_path, deltas=[0.9, 0.97])
    figure = sweep_figure(experiment, "trade_rate", allow_mixed=True)
    summary = summarize(experiment, "trade_rate", allow_mixed=True)
    (axes,) = figure.axes
    containers = [c for c in axes.containers if isinstance(c, ErrorbarContainer)]
    assert len(containers) == 2  # one line per delta
    for container, delta in zip(containers, (0.9, 0.97), strict=True):
        arms = [a for a in summary.arms if a.fixed["market.delta"] == delta]
        line = container.lines[0]
        assert line is not None
        assert list(line.get_ydata()) == [a.mean.estimate for a in arms]  # pyright: ignore[reportArgumentType]  reason: Matplotlib's untyped ydata
        bars = container.lines[2][0]
        assert isinstance(bars, LineCollection)
        for segment, arm in zip(bars.get_segments(), arms, strict=True):
            assert arm.mean.low is not None
            assert arm.mean.high is not None
            assert math.isclose(segment[0][1], arm.mean.low, abs_tol=1e-12)
            assert math.isclose(segment[1][1], arm.mean.high, abs_tol=1e-12)
    # Depth infinity is drawn last and labeled as such.
    labels = [t.get_text() for t in axes.get_xticklabels()]
    assert labels == ["1", "2", "∞"]
    assert axes.get_legend() is not None


def test_a_single_line_needs_no_legend(tmp_path: Path):
    figure = sweep_figure(experiment_of(tmp_path), "trade_rate", allow_mixed=True)
    assert figure.axes[0].get_legend() is None
    assert figure.axes[0].get_ylabel() == "trade_rate"


def test_a_market_sweep_figure_highlights_exactly_the_counterexamples(tmp_path: Path):
    experiment = experiment_of(tmp_path)
    report = check_sweeps(
        experiment,
        constant_trade_rate,
        conjecture="test",
        description="the trade rate does not depend on depth",
        allow_mixed=True,
    )
    figure = market_sweeps_figure(
        experiment,
        constant_trade_rate,
        "trade_rate",
        description="the trade rate does not depend on depth",
        allow_mixed=True,
    )
    (axes,) = figure.axes
    highlighted = [line for line in axes.lines if line.get_gid() == COUNTEREXAMPLE]
    holding = [line for line in axes.lines if line.get_gid() == HOLDS]
    assert len(highlighted) == len(report.counterexamples) > 0
    assert holding
    assert len(highlighted) + len(holding) == report.checked
    legend = axes.get_legend()
    assert legend is not None
    texts = [t.get_text() for t in legend.get_texts()]
    assert f"holds ({len(holding)})" in texts
    assert f"counterexample ({len(highlighted)})" in texts


def test_plot_functions_leave_no_global_state(tmp_path: Path):
    experiment = experiment_of(tmp_path)
    before = dict(mpl.rcParams)
    sweep_figure(experiment, "trade_rate", allow_mixed=True)
    assert dict(mpl.rcParams) == before


def test_too_many_lines_are_refused(tmp_path: Path):
    experiment = experiment_of(tmp_path, deltas=[0.9 + 0.01 * i for i in range(9)])
    with pytest.raises(AnalysisError, match="9 lines"):
        sweep_figure(experiment, "trade_rate", allow_mixed=True)


def test_legends_use_as_many_columns_as_fit_one_column_figures():
    assert legend_columns(["holds (3)", "counterexample (2)"], 3) == 2
    long = ["delta=0.995, local_network=induced"] * 6
    assert legend_columns(long, 3) == 1
    assert legend_columns([], 3) == 1
