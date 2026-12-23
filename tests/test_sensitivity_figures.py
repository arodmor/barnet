"""Figures of sensitivity results: Sobol bars, signal against noise, main effects (6b+)."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from matplotlib.collections import Collection, LineCollection, PathCollection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.stats import t as student_t

from barnet.analysis import AnalysisError
from barnet.analysis.figure_style import NEUTRAL, PALETTE
from barnet.analysis.sensitivity import sensitivity
from barnet.analysis.sensitivity_plots import (
    main_effects,
    main_effects_figure,
    signal_noise_figure,
    sobol_figure,
)
from barnet.experiments import StoredExperiment, load_results, run_experiment
from tests.sensitivity_support import market_w_sampled, random_sampled


def _w(tmp_path: Path, method: str = "saltelli", size: int = 32) -> StoredExperiment:
    run_experiment(market_w_sampled(method=method, size=size), tmp_path)
    return load_results(tmp_path, "w-sensitivity")


def _random(tmp_path: Path, replications: int, link: tuple[float, float] = (0.3, 0.9)):
    run_experiment(random_sampled(replications, link), tmp_path)
    return load_results(tmp_path, "random-sensitivity")


def _bars(figure: Figure) -> dict[str, Rectangle]:
    return {
        str(patch.get_gid()): patch
        for axes in figure.axes
        for patch in axes.patches
        if isinstance(patch, Rectangle) and patch.get_gid()
    }


def _collections(figure: Figure, gid: str) -> list[Collection]:
    return [c for axes in figure.axes for c in axes.collections if c.get_gid() == gid]


def _notes(figure: Figure) -> list[str]:
    return [t.get_text() for axes in figure.axes for t in axes.texts if t.get_gid() == "note"]


def test_sobol_bars_draw_the_reported_indices_and_intervals(tmp_path: Path):
    experiment = _w(tmp_path)
    report = sensitivity(experiment, "price_variance", allow_mixed=True)
    figure = sobol_figure(experiment, "price_variance", allow_mixed=True)
    bars = _bars(figure)
    parameters = [p.path for p in experiment.config.sample.parameters]  # pyright: ignore[reportOptionalMemberAccess]  reason: the experiment is sampled
    (arm,) = report.arms
    for index in arm.indices:
        bar = bars[f"{arm.grid_point}:{index.index}:{index.parameter}"]
        assert bar.get_height() == index.estimate
        slot = PALETTE[parameters.index(index.parameter)]
        assert to_hex(bar.get_edgecolor()) == slot
        (errors,) = _collections(figure, f"{arm.grid_point}:{index.index}:{index.parameter}")
        assert isinstance(errors, LineCollection)
        ((_, low), (_, high)) = errors.get_segments()[0]
        assert (low, high) == (index.low, index.high)


def test_flagged_arms_are_drawn_neutral_with_their_noise_share(tmp_path: Path):
    experiment = _random(tmp_path, 3)
    # A threshold of 0 flags every arm with any noise.
    figure = sobol_figure(experiment, "trade_rate", noise_threshold=0.0, allow_mixed=True)
    report = sensitivity(experiment, "trade_rate", noise_threshold=0.0, allow_mixed=True)
    assert all(arm.flagged for arm in report.arms)
    for bar in _bars(figure).values():
        assert to_hex(bar.get_facecolor()) in {NEUTRAL, "#ffffff"}
        assert to_hex(bar.get_edgecolor()) == NEUTRAL
    titles = [axes.get_title(loc="left") for axes in figure.axes]
    assert all("noise share" in title for title in titles)


def test_a_constant_arm_gets_a_note_instead_of_bars(tmp_path: Path):
    constant = sobol_figure(_w(tmp_path), "rejection_rate", allow_mixed=True)
    assert not _bars(constant)
    assert _notes(constant) == ["constant"]


def test_an_undefined_arm_gets_a_note_instead_of_bars(tmp_path: Path):
    undefined = sobol_figure(_random(tmp_path, 1, link=(0.0, 0.8)), "price_mean", allow_mixed=True)
    assert not _bars(undefined)
    assert all(note.startswith("undefined (missing at") for note in _notes(undefined))


def test_sobol_bars_refuse_a_morris_sample(tmp_path: Path):
    with pytest.raises(AnalysisError, match="Saltelli"):
        sobol_figure(_w(tmp_path, method="morris", size=4), "price_mean", allow_mixed=True)


def test_dots_sit_at_the_noise_shares_with_the_threshold_line(tmp_path: Path):
    experiment = _random(tmp_path, 3)
    metrics = ("trade_rate", "idle_rate")
    figure = signal_noise_figure(experiment, metrics, allow_mixed=True)
    for row, metric in enumerate(metrics):
        for arm in sensitivity(experiment, metric, allow_mixed=True).arms:
            (dots,) = _collections(figure, f"{metric}:{arm.grid_point}")
            assert isinstance(dots, PathCollection)
            x, y = np.asarray(dots.get_offsets(), dtype=np.float64)[0]
            assert arm.noise_share is not None
            assert x == arm.noise_share
            assert round(y) == row
    (threshold,) = [line for line in figure.axes[0].lines if line.get_gid() == "threshold"]
    assert list(np.asarray(threshold.get_xdata(), dtype=np.float64)) == [0.1, 0.1]


def test_shares_above_the_cap_are_drawn_at_the_cap(tmp_path: Path):
    experiment = _random(tmp_path, 3)
    figure = signal_noise_figure(experiment, ("trade_rate",), cap=0.01, allow_mixed=True)
    capped = _collections(figure, "capped")
    assert capped
    for dots in capped:
        xs = np.asarray(dots.get_offsets(), dtype=np.float64)[:, 0]
        assert (xs == 0.01).all()


def test_an_unknown_noise_share_is_named(tmp_path: Path):
    unknown = signal_noise_figure(_random(tmp_path, 1), ("trade_rate",), allow_mixed=True)
    assert any("unknown" in note for note in _notes(unknown))


def test_a_constant_arm_is_named(tmp_path: Path):
    constant = signal_noise_figure(_w(tmp_path), ("rejection_rate",), allow_mixed=True)
    assert any("constant" in note for note in _notes(constant))


def _bins_of(figure: Figure, gid: str) -> tuple[list[float], list[float]]:
    (line,) = [line for axes in figure.axes for line in axes.lines if line.get_gid() == gid]
    xs = np.asarray(line.get_xdata(), dtype=np.float64).tolist()
    ys = np.asarray(line.get_ydata(), dtype=np.float64).tolist()
    return xs, ys


def test_bin_intervals_take_replications_as_units(tmp_path: Path):
    # Computed independently from the results table with pandas: for each of 8 bins of
    # the link probability on [0.3, 0.9], each replication's mean over the bin's points,
    # then a Student t interval over the 3 replications. The figure's bins and the
    # main-effect data must agree to rounding (sums of a few dozen rates in [0, 1]:
    # 1e-12 is far above double rounding and far below any real difference).
    experiment = _random(tmp_path, 3)
    path = "market.topology.link_probability"
    rows = experiment.table[~experiment.table["reference"] & (experiment.table["grid_point"] == 0)]
    links = experiment.sample.set_index("sample_point")[path]
    table = rows.assign(link=rows["sample_point"].map(links))
    table["bin"] = np.minimum(((table["link"] - 0.3) / 0.075).astype(int), 7)
    expected: list[tuple[float, float, float]] = []
    for _, in_bin in table.groupby("bin", sort=True):
        per_replication = in_bin.groupby("replication")["trade_rate"].mean().to_numpy()
        mean = float(per_replication.mean())
        half = float(
            student_t.ppf(0.975, len(per_replication) - 1)
            * per_replication.std(ddof=1)
            / np.sqrt(len(per_replication))
        )
        expected.append((mean, mean - half, mean + half))
    effect = next(
        e
        for e in main_effects(experiment, "trade_rate", allow_mixed=True)[0]
        if e.parameter == path
    )
    found = [(b.mean, b.low, b.high) for b in effect.bins]
    assert len(found) == len(expected)
    for (mean, low, high), (m, lo, hi) in zip(found, expected, strict=True):
        assert low is not None
        assert high is not None
        assert max(abs(mean - m), abs(low - lo), abs(high - hi)) < 1e-12
    _, ys = _bins_of(
        main_effects_figure(experiment, "trade_rate", allow_mixed=True), f"0:{path}:bins"
    )
    assert all(abs(y - m) < 1e-12 for y, (m, _, _) in zip(ys, expected, strict=True))


def test_integer_parameters_get_one_bin_per_value(tmp_path: Path):
    experiment = _w(tmp_path)
    figure = main_effects_figure(experiment, "price_mean", allow_mixed=True)
    xs, _ = _bins_of(figure, "0:population.depth:bins")
    assert xs == [2.0, 3.0, 4.0]


def test_exact_runs_have_a_zero_noise_band(tmp_path: Path):
    # Market W, exact: every replication of a point is the same run, so no noise.
    figure = main_effects_figure(_w(tmp_path), "price_mean", allow_mixed=True)
    bands = [
        patch
        for axes in figure.axes
        for patch in axes.patches
        if str(patch.get_gid()).endswith(":band")
    ]
    assert bands
    assert all(isinstance(b, Rectangle) and b.get_height() == 0.0 for b in bands)


def test_delta_raises_the_mean_price_monotonically_on_market_w(tmp_path: Path):
    # The exact mean price rises with delta (42.15 at 0.8 to 43.90 at 0.99), with no
    # noise to blur it: delta's binned means rise bin by bin.
    figure = main_effects_figure(_w(tmp_path), "price_mean", allow_mixed=True)
    _, delta = _bins_of(figure, "0:market.delta:bins")
    assert all(a < b for a, b in itertools.pairwise(delta))


def test_a_parameter_without_effect_varies_only_by_design(tmp_path: Path):
    # The saturated depth has no effect: its bins differ only through the delta values
    # each holds. Delta moves the mean price by 1.75 over its range, an SD of
    # 1.75 / sqrt(12) = 0.51 across points; a bin of about 42 points then has a design
    # SD near 0.51 / sqrt(42) = 0.078, and three bins span about 4 such SDs (0.31) at
    # most in a random design (the Saltelli design is more even). Delta's binned means
    # span 1.46, so the depth's span must stay below 0.25 of it (0.37).
    figure = main_effects_figure(_w(tmp_path), "price_mean", allow_mixed=True)
    _, delta = _bins_of(figure, "0:market.delta:bins")
    _, depth = _bins_of(figure, "0:population.depth:bins")
    assert max(depth) - min(depth) < 0.25 * (max(delta) - min(delta))


def test_log_parameters_are_drawn_on_a_log_axis(tmp_path: Path):
    config = market_w_sampled()
    sample = config.sample
    assert sample is not None
    logged = sample.model_copy(
        update={
            "parameters": (
                sample.parameters[0].model_copy(update={"log": True}),
                sample.parameters[1],
            )
        }
    )
    run_experiment(config.model_copy(update={"sample": logged}), tmp_path)
    figure = main_effects_figure(
        load_results(tmp_path, "w-sensitivity"), "price_mean", allow_mixed=True
    )
    assert figure.axes[0].get_xscale() == "log"
    assert figure.axes[1].get_xscale() == "linear"


def test_unknown_noise_is_noted_in_main_effects(tmp_path: Path):
    unknown = main_effects_figure(_random(tmp_path, 1), "trade_rate", allow_mixed=True)
    assert any(note == "noise unknown" for note in _notes(unknown))


def test_undefined_arms_get_notes_in_main_effects(tmp_path: Path):
    undefined = main_effects_figure(
        _random(tmp_path, 1, link=(0.0, 0.8)), "price_mean", allow_mixed=True
    )
    assert any(note.startswith("undefined") for note in _notes(undefined))
