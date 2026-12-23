"""Figures of sensitivity results: Sobol bars, signal against noise, main effects (6b).

Every figure is drawn from the sensitivity analysis itself (``barnet.analysis.
sensitivity``), so its numbers are the report's. Parameters keep their palette slot (their
order in the sample) in every figure that colors parameters; arms (grid points) are
colored only in the signal-against-noise figure.

- :func:`sobol_figure`: one panel per arm with S1 (hatched) and S_T (solid) bars per
  parameter and their 95% bootstrap intervals. A flagged arm (noise share above the
  threshold, or unknown) is drawn neutral, with its noise share in the panel title, so
  that noise-dominated indices are not read as findings.
- :func:`signal_noise_figure`: one row per metric, one dot per arm at its noise share,
  a line at the flag threshold; shares beyond ``cap`` are drawn at the cap with an
  arrow marker, and arms without a share are named.
- :func:`main_effects_figure`: one row per arm, one column per parameter. Each panel has
  the replication mean at every sample point (faint dots), binned means with 95%
  intervals (``BINS`` equal-width bins over the range, in log space for log
  parameters; one bin per value for integer parameters; empty bins skipped), and a
  **noise band**: the arm's overall mean +/- 2 point-to-point noise SDs of one point's
  mean (``sensitivity.noise_variance``: the noise that makes points differ, net of the
  market draws a replication shares across points). It shows how far the dots scatter
  through noise alone, assuming the noise is alike at every point; it is not an
  interval for the binned means, which have their own. Binned means of a Saltelli
  sample average over the other parameters, so they estimate the main effect
  E[Y | x_i in bin], the quantity behind S1.

  A bin's interval takes the replication as its unit, as the paired summaries do: under
  common seeds every point of a replication shares its market draws, so point means
  are not independent. Each replication's values are averaged over the bin's points,
  and the interval is a Student t interval over the replications; with one replication
  a bin has no interval and is drawn without bars. (Treating points as independent
  misses that shared offset and gave intervals about half as wide on early sensitivity data.)
"""

import itertools
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from barnet.analysis.figure_style import (
    INK,
    MARKERS,
    MUTED,
    NEUTRAL,
    PALETTE,
    SURFACE,
    VALUE_SIZE,
    AxesView,
    cells_label,
    legend_above,
    new_figure,
    new_grid,
    short_path,
    styled,
)
from barnet.analysis.provenance import AnalysisError
from barnet.analysis.sensitivity import (
    NOISE_THRESHOLD,
    ArmSensitivity,
    sensitivity,
)
from barnet.analysis.summaries import t_interval
from barnet.experiments import SampleParameter, SampleSettings, StoredExperiment
from barnet.metric_columns import MarketDescriptors

#: Noise shares beyond this are drawn at it, with an arrow marker.
CAP = 1.5
#: Width of one bar (S1 and S_T sit side by side within one unit per parameter).
BAR_WIDTH = 0.38
#: Space above the highest bound (and below a negative lowest), as a share of the range.
HEADROOM = 0.05
#: Height of one panel row, in inches.
PANEL_HEIGHT = 2.0
#: Height per metric row of the signal-against-noise figure, in inches.
ROW_HEIGHT = 0.42
#: Opacity of the point means in main-effect panels.
DOT_ALPHA = 0.25
#: Sideways offset of arms within a metric's row, in rows.
ARM_DODGE = 0.18
#: Extra height of a Sobol figure for its legend and titles, in inches.
SOBOL_EXTRA_HEIGHT = 0.6
#: Rotation of parameter names under Sobol bars, in degrees.
TICK_ROTATION = 30.0
#: Hatching of first-order (S1) bars.
S1_HATCH = "////"
#: Marker area of signal-against-noise dots, and their outline width.
DOT_AREA = 22.0
DOT_EDGE = 0.4
#: Smallest height of the signal-against-noise figure, and the height of its margins.
MIN_HEIGHT = 1.6
MARGIN_HEIGHT = 1.0
#: Space right of the cap on the noise-share axis, as a share of the cap.
CAP_MARGIN = 0.05
#: Placement of notes under the noise-share axis: first offset and line step, in points.
NOTE_OFFSET = 34.0
NOTE_STEP = 9.0
#: Marker area of point means in main-effect panels.
POINT_AREA = 4.0
#: Opacity of the noise band.
BAND_ALPHA = 0.35


def arm_label(arm: ArmSensitivity) -> str:
    """Return an arm's axis cells as written in figures (``depth=1``, ``depth=∞``)."""
    return cells_label(arm.cells) or "all"


def _status_note(arm: ArmSensitivity) -> str:
    return (
        "constant"
        if arm.status == "constant"
        else f"undefined (missing at {arm.missing_points} points)"
    )


def _sample(experiment: StoredExperiment) -> SampleSettings:
    sample = experiment.config.sample
    if sample is None:
        raise AnalysisError(f"experiment {experiment.config.name!r} is not sampled")
    if len(sample.parameters) > len(PALETTE):
        raise AnalysisError(
            f"{len(sample.parameters)} parameters exceed the palette's {len(PALETTE)}"
        )
    return sample


def _sample_values(experiment: StoredExperiment, path: str) -> list[float]:
    """Return a sampled parameter's values at the sample points, in sample order."""
    stored = experiment.sample.sort_values("sample_point")
    return [float(v) for v in stored[path].tolist()]


def _note(axes: AxesView, text: str) -> None:
    axes.annotate(
        text,
        (0.5, 0.5),
        xycoords="axes fraction",
        xytext=(0.0, 0.0),
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=VALUE_SIZE + 1,
        color=MUTED,
        zorder=4,
    ).set_gid("note")


def _panel_title(arm: ArmSensitivity) -> str:
    label = arm_label(arm)
    if not arm.flagged:
        return label
    share = "unknown" if arm.noise_share is None else f"{arm.noise_share:.2f}"
    return f"{label} (noise share {share}: flagged)"


def _draw_sobol_arm(axes: AxesView, arm: ArmSensitivity, parameters: list[str]) -> None:
    if arm.status != "defined":
        _note(axes, _status_note(arm))
        return
    by = {(i.parameter, i.index): i for i in arm.indices}
    for slot, parameter in enumerate(parameters):
        color = NEUTRAL if arm.flagged else PALETTE[slot]
        for offset, name, hatch in ((-BAR_WIDTH / 2, "S1", S1_HATCH), (BAR_WIDTH / 2, "ST", None)):
            index = by[parameter, name]
            x = slot + offset
            container = axes.bar(
                [x],
                [index.estimate],
                width=BAR_WIDTH,
                color=SURFACE if hatch else color,
                edgecolor=color,
                hatch=hatch,
                linewidth=1.0,
                zorder=2,
            )
            container.patches[0].set_gid(f"{arm.grid_point}:{name}:{parameter}")
            if index.low is not None and index.high is not None:
                errors = LineCollection(
                    [[(x, index.low), (x, index.high)]],
                    colors=INK,
                    linewidths=0.8,
                    zorder=3,
                )
                errors.set_gid(f"{arm.grid_point}:{name}:{parameter}")
                axes.add_collection(errors)


def sobol_figure(
    experiment: StoredExperiment,
    metric: str,
    *,
    noise_threshold: float = NOISE_THRESHOLD,
    allow_mixed: bool = False,
) -> Figure:
    """Return the Sobol S1 and S_T bars of ``metric``, one panel per arm (module docstring).

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    noise_threshold
        The noise share above which an arm is flagged.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        If the experiment's sample is not a Saltelli sample, has more parameters than
        palette slots, or as :func:`sensitivity`.
    """
    parameters = [p.path for p in _sample(experiment).parameters]
    report = sensitivity(
        experiment, metric, noise_threshold=noise_threshold, allow_mixed=allow_mixed
    )
    if report.method != "saltelli":
        raise AnalysisError("Sobol bars need a Saltelli sample")
    highs = [i.high for arm in report.arms for i in arm.indices if i.high is not None]
    lows = [i.low for arm in report.arms for i in arm.indices if i.low is not None]
    # Noise can push estimates and bounds below 0 or above 1: the axis shows them all.
    top = max([1.0, *highs]) * (1 + HEADROOM)
    bottom = min([0.0, *lows])
    bottom -= HEADROOM * (top - bottom) if bottom < 0 else 0.0
    with styled():
        figure, grid = new_grid(
            "double", 1, len(report.arms), PANEL_HEIGHT + SOBOL_EXTRA_HEIGHT, share_y=True
        )
        for axes, arm in zip(grid[0], report.arms, strict=True):
            _draw_sobol_arm(axes, arm, parameters)
            axes.set_xticks(
                [float(i) for i in range(len(parameters))], [short_path(p) for p in parameters]
            )
            axes.tick_params(axis="x", labelrotation=TICK_ROTATION)
            axes.set_ylim(bottom, top)
            axes.set_title(_panel_title(arm), loc="left")
        grid[0][0].set_ylabel(f"Sobol index of {metric}")
        handles = [
            Patch(facecolor=SURFACE, edgecolor=MUTED, hatch=S1_HATCH, label="first order S1"),
            Patch(facecolor=MUTED, edgecolor=MUTED, label="total order ST"),
        ]
        grid[0][0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.1), ncols=2)
    return figure


def _metrics(experiment: StoredExperiment, metrics: Sequence[str] | None) -> list[str]:
    if metrics is not None:
        return list(metrics)
    return [
        column
        for metric in experiment.config.metrics
        if not isinstance(metric, MarketDescriptors)
        for column in metric.columns()
    ]


def signal_noise_figure(
    experiment: StoredExperiment,
    metrics: Sequence[str] | None = None,
    *,
    noise_threshold: float = NOISE_THRESHOLD,
    cap: float = CAP,
    allow_mixed: bool = False,
) -> Figure:
    """Return every metric's arms placed at their noise shares (module docstring).

    ``metrics`` default to every metric column but the market descriptors.

    Parameters
    ----------
    experiment
        A stored experiment.
    metrics
        The metrics' columns; by default all but the market descriptors.
    noise_threshold
        The noise share above which an arm is flagged.
    cap
        Noise shares beyond it are drawn at it, with an arrow marker.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        As :func:`sensitivity`, or with more arms than palette slots.
    """
    names = _metrics(experiment, metrics)
    reports = [
        sensitivity(experiment, m, noise_threshold=noise_threshold, allow_mixed=allow_mixed)
        for m in names
    ]
    arms = len(reports[0].arms) if reports else 0
    if arms > len(PALETTE):
        raise AnalysisError(f"{arms} arms exceed the palette's {len(PALETTE)}")
    with styled():
        figure, axes = new_figure(
            "single", max(MIN_HEIGHT, ROW_HEIGHT * len(names) + MARGIN_HEIGHT)
        )
        notes: list[str] = []
        for row, report in enumerate(reports):
            for slot, arm in enumerate(report.arms):
                y = row + (slot - (arms - 1) / 2) * ARM_DODGE
                if arm.status != "defined" or arm.noise_share is None:
                    state = "unknown" if arm.status == "defined" else arm.status
                    notes.append(f"{report.metric}, {arm_label(arm)}: {state}")
                    continue
                share = min(arm.noise_share, cap)
                axes.scatter(
                    [share],
                    [y],
                    c=[PALETTE[slot]],
                    s=DOT_AREA,
                    marker=">" if arm.noise_share > cap else MARKERS[slot],
                    edgecolors=INK,
                    linewidths=DOT_EDGE,
                    zorder=3,
                    gid="capped" if arm.noise_share > cap else f"{report.metric}:{arm.grid_point}",
                )
        axes.axvline(
            noise_threshold, color=MUTED, linestyle="--", linewidth=0.8, zorder=1
        ).set_gid("threshold")
        axes.set_yticks([float(i) for i in range(len(names))], names)
        axes.set_xlim(0.0, cap * (1 + CAP_MARGIN))
        axes.set_ylim(len(names) - 0.5, -0.5)
        axes.set_xlabel("noise share (noise variance of the means / their variance)")
        if reports:
            labels = [arm_label(a) for a in reports[0].arms]
            for slot, label in enumerate(labels):
                axes.scatter(
                    [],
                    [],
                    c=[PALETTE[slot]],
                    s=DOT_AREA,
                    marker=MARKERS[slot],
                    edgecolors=INK,
                    linewidths=DOT_EDGE,
                    zorder=3,
                    label=label,
                )
            legend_above(axes, labels)
        for i, note in enumerate(notes):
            axes.annotate(
                note,
                (0.0, 0.0),
                xycoords="axes fraction",
                xytext=(0.0, -NOTE_OFFSET - NOTE_STEP * i),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=VALUE_SIZE,
                color=MUTED,
                zorder=4,
            ).set_gid("note")
    return figure


#: Equal-width bins of a continuous parameter in main-effect plots.
BINS = 8
#: Noise SDs on either side of the overall mean in the noise band.
BAND_SDS = 2.0


@dataclass(frozen=True)
class Bin:
    """One bin of a main effect: its center, the mean of its point means, and the interval."""

    center: float
    mean: float
    low: float | None
    high: float | None
    points: int


@dataclass(frozen=True)
class MainEffect:
    """A parameter's binned main effect in one arm."""

    parameter: str
    bins: tuple[Bin, ...]


def _bin_edges(parameter: SampleParameter) -> list[float]:
    if parameter.log:
        low, high = math.log(parameter.low), math.log(parameter.high)
        return [math.exp(low + (high - low) * i / BINS) for i in range(BINS + 1)]
    return [parameter.low + (parameter.high - parameter.low) * i / BINS for i in range(BINS + 1)]


def binned_means(
    parameter: SampleParameter,
    values: Sequence[float],
    points: Sequence[Mapping[int, float]],
) -> tuple[Bin, ...]:
    """Return the main effect of ``points`` binned by the parameter's ``values``.

    ``points`` map replications to the metric's values at each sample point (missing ones
    left out). A bin's estimate and interval come from each replication's mean over the
    bin's points, the replications being the independent units (module docstring); empty
    bins are skipped.
    """
    pairs = [(v, p) for v, p in zip(values, points, strict=True) if p]
    groups: list[tuple[float, list[Mapping[int, float]]]] = []
    if parameter.integer:
        groups.extend(
            (float(value), [p for v, p in pairs if v == value])
            for value in range(int(parameter.low), int(parameter.high) + 1)
        )
    else:
        edges = _bin_edges(parameter)
        for i, (low, high) in enumerate(itertools.pairwise(edges)):
            last = i == BINS - 1
            inside = [p for v, p in pairs if low <= v < high or (last and v == high)]
            center = math.sqrt(low * high) if parameter.log else (low + high) / 2
            groups.append((center, inside))
    found: list[Bin] = []
    for center, inside in groups:
        if not inside:
            continue
        replications = sorted({r for p in inside for r in p})
        per_replication = [
            statistics.fmean([p[r] for p in inside if r in p]) for r in replications
        ]
        interval = t_interval(per_replication)
        found.append(Bin(center, interval.estimate, interval.low, interval.high, len(inside)))
    return tuple(found)


def main_effects(
    experiment: StoredExperiment, metric: str, *, allow_mixed: bool = False
) -> list[list[MainEffect]]:
    """Return every arm's binned main effect of every parameter (empty for arms without).

    Arms are in :func:`sensitivity` order; an undefined or constant arm has none.

    Raises
    ------
    AnalysisError
        As :func:`sensitivity`, or with more parameters than palette slots.
    """
    report = sensitivity(experiment, metric, allow_mixed=allow_mixed)
    return _main_effects(experiment, report.arms)


def _main_effects(
    experiment: StoredExperiment, arms: Sequence[ArmSensitivity]
) -> list[list[MainEffect]]:
    sample = _sample(experiment)
    values = {p.path: _sample_values(experiment, p.path) for p in sample.parameters}
    return [
        [
            MainEffect(p.path, binned_means(p, values[p.path], arm.values))
            for p in sample.parameters
        ]
        if arm.status == "defined"
        else []
        for arm in arms
    ]


def main_effects_figure(
    experiment: StoredExperiment, metric: str, *, allow_mixed: bool = False
) -> Figure:
    """Return the main effects of ``metric``: arms by rows, parameters by columns.

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        As :func:`sensitivity`, or with more parameters than palette slots.
    """
    parameters = _sample(experiment).parameters
    report = sensitivity(experiment, metric, allow_mixed=allow_mixed)
    effects = _main_effects(experiment, report.arms)
    with styled():
        figure, grid = new_grid(
            "double", len(report.arms), len(parameters), PANEL_HEIGHT, share_y="row"
        )
        for row, (arm, arm_effects) in enumerate(zip(report.arms, effects, strict=True)):
            grid[row][0].set_ylabel(f"{metric}\n{arm_label(arm)}")
            for slot, parameter in enumerate(parameters):
                axes = grid[row][slot]
                if row == len(report.arms) - 1:
                    axes.set_xlabel(short_path(parameter.path))
                if parameter.log:
                    axes.set_xscale("log")
                if arm.status != "defined":
                    _note(axes, _status_note(arm))
                    continue
                values = _sample_values(experiment, parameter.path)
                _draw_effect(axes, arm, slot, parameter.path, values, arm_effects[slot])
    return figure


def _draw_effect(
    axes: AxesView,
    arm: ArmSensitivity,
    slot: int,
    path: str,
    values: Sequence[float],
    effect: MainEffect,
) -> None:
    """Draw one defined arm's main effect of one parameter (every point has a mean)."""
    means: list[float] = []
    for mean in arm.means:
        if mean is None:  # pragma: no cover  reason: a defined arm has every mean
            raise AnalysisError(f"arm {arm.grid_point} is defined but lacks a point mean")
        means.append(mean)
    axes.scatter(
        values,
        means,
        c=[PALETTE[slot]],
        s=POINT_AREA,
        marker="o",
        edgecolors="none",
        linewidths=0.0,
        zorder=1,
        gid=f"{arm.grid_point}:{path}:points",
    ).set_alpha(DOT_ALPHA)
    centers = [b.center for b in effect.bins]
    estimates = [b.mean for b in effect.bins]
    # A bin without an interval (one replication) is drawn without bars (module docstring).
    below = [0.0 if b.low is None else b.mean - b.low for b in effect.bins]
    above = [0.0 if b.high is None else b.high - b.mean for b in effect.bins]
    container = axes.errorbar(
        centers,
        estimates,
        yerr=[below, above],
        color=PALETTE[slot],
        marker=MARKERS[slot],
        capsize=2,
        elinewidth=1,
        label=short_path(path),
    )
    container.lines[0].set_gid(f"{arm.grid_point}:{path}:bins")
    if arm.noise_variance is None:
        _note(axes, "noise unknown")
        return
    center = statistics.fmean(means)
    half = BAND_SDS * math.sqrt(arm.noise_variance)
    axes.axhspan(
        center - half, center + half, color=NEUTRAL, alpha=BAND_ALPHA, linewidth=0.0, zorder=0
    ).set_gid(f"{arm.grid_point}:{path}:band")
