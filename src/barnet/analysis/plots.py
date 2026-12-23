"""Figures from stored results: pure functions from results to Matplotlib figures.

Every function takes stored results (or a market and an outcome) and returns a
``matplotlib.figure.Figure``. None writes a file, draws on screen or touches global
state: figures are built with the object-oriented API (no ``pyplot``) inside a local
style context (``barnet.analysis.figure_style``), so notebooks, ``barnet analyze
--figures`` and a future GUI call the same code (``design/05 §3.3``). The numbers drawn
are the numbers in the reports: sweep figures draw the paired summaries' arm means and
95% intervals (``barnet.analysis.summaries``), and per-market figures the claim verdicts
(``barnet.analysis.claims``). At most ``MAX_LINES`` lines share an axes; more is refused
(pool an axis or fix one).
"""

import itertools
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from barnet.analysis.agent_analysis import agent_data, agent_summary
from barnet.analysis.claims import Claim, Undefined, sweeps
from barnet.analysis.covariates import (
    DEFAULT_BINS,
    DEPTH,
    BinnedMean,
    X,
    Y,
    covariate_data,
    covariate_summary,
)
from barnet.analysis.figure_style import (
    MARKERS,
    NEUTRAL,
    PALETTE,
    AxesView,
    Width,
    cells_label,
    legend_above,
    new_figure,
    short_path,
    styled,
)
from barnet.analysis.provenance import AnalysisError, refuse_sampled, table_provenance
from barnet.analysis.summaries import NO_BASELINE, ArmSummary, Cell, summarize
from barnet.experiments import StoredExperiment

MAX_LINES = len(PALETTE)
#: Line ids (``Line2D.get_gid``) of per-market lines, by verdict.
HOLDS = "holds"
COUNTEREXAMPLE = "counterexample"
UNDEFINED = "undefined"
INFINITY_LABEL = "∞"
#: Per-market lines are drawn opaque up to this many, fainter beyond.
CROWD = 100
#: Sideways offset between lines, as a share of the step between swept values.
DODGE = 0.06
#: Points per market in a covariate figure: small and faint behind the binned means.
POINT_SIZE = 6
POINT_ALPHA = 0.35
#: Gids of a covariate figure's points and binned means (``Collection.get_gid``).
POINTS = "points"
BINNED = "binned"


@dataclass(frozen=True)
class _LineStyle:
    color: str
    linewidth: float
    linestyle: str
    alpha: float
    zorder: float


#: Per-market lines: neutral where the claim holds, highlighted where it fails, dotted
#: where it does not apply.
_VERDICT_STYLES = {
    HOLDS: _LineStyle(NEUTRAL, 0.7, "-", 0.8, 1),
    COUNTEREXAMPLE: _LineStyle(PALETTE[1], 1.0, "-", 1.0, 3),
    UNDEFINED: _LineStyle(NEUTRAL, 0.7, ":", 1.0, 0),
}


def _positions(arms: Sequence[Cell]) -> tuple[list[float], list[str]]:
    """Return x positions and tick labels: numbers in place, infinity one step beyond."""
    if any(isinstance(a, str) for a in arms) or not arms:
        return [float(i) for i in range(len(arms))], [str(a) for a in arms]
    numbers = [float(a) for a in arms if isinstance(a, int | float)]
    step = min((b - a for a, b in itertools.pairwise(numbers)), default=1.0)
    beyond = (max(numbers) if numbers else 0.0) + step
    positions = [float(a) if isinstance(a, int | float) else beyond for a in arms]
    labels = [INFINITY_LABEL if a is None else f"{a:g}" for a in arms]
    return positions, labels


def _step(positions: Sequence[float]) -> float:
    ordered = sorted(set(positions))
    return min((b - a for a, b in itertools.pairwise(ordered)), default=1.0)


def _label(fixed: Mapping[str, Any]) -> str:
    return cells_label(fixed)


def _check_lines(count: int) -> None:
    if count > MAX_LINES:
        raise AnalysisError(
            f"{count} lines exceed the palette's {MAX_LINES}: pool an axis or fix one"
        )


def sweep_figure(
    experiment: StoredExperiment,
    metric: str,
    *,
    swept: str = "population.depth",
    pooled: Sequence[str] = (),
    width: Width = "single",
    allow_mixed: bool = False,
) -> Figure:
    """Return ``metric`` against ``swept``: one line per arm, with 95% intervals.

    Lines are the summary's groups of the other axes (``summarize``, whose arms and
    intervals are drawn); depth infinity is drawn one step beyond the largest depth.

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    swept
        The swept axis's path.
    pooled
        The axes whose arms are pooled, as in :func:`summarize`.
    width
        ``"single"`` or ``"double"``: a single- or double-column figure.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        As :func:`summarize`, or if there would be more than ``MAX_LINES`` lines.
    """
    summary = summarize(
        experiment,
        metric,
        swept=swept,
        baseline=NO_BASELINE,
        pooled=pooled,
        allow_mixed=allow_mixed,
    )
    groups: dict[tuple[Hashable, ...], list[ArmSummary]] = {}
    for arm in summary.arms:
        groups.setdefault(tuple(arm.fixed.values()), []).append(arm)
    _check_lines(len(groups))
    with styled():
        figure, axes = new_figure(width)
        ticks: dict[float, str] = {}
        for slot, arms in enumerate(groups.values()):
            positions, labels = _positions([a.arm for a in arms])
            ticks |= dict(zip(positions, labels, strict=True))
            # Lines are dodged sideways so that their error bars do not hide each other.
            shift = (slot - (len(groups) - 1) / 2) * DODGE * _step(positions)
            positions = [x + shift for x in positions]
            means = [a.mean.estimate for a in arms]
            below = [
                a.mean.estimate - (a.mean.low if a.mean.low is not None else a.mean.estimate)
                for a in arms
            ]
            above = [
                (a.mean.high if a.mean.high is not None else a.mean.estimate) - a.mean.estimate
                for a in arms
            ]
            axes.errorbar(
                positions,
                means,
                yerr=[below, above],
                color=PALETTE[slot],
                marker=MARKERS[slot],
                capsize=2,
                elinewidth=1,
                label=_label(arms[0].fixed) or metric,
            )
        axes.set_xticks(list(ticks), list(ticks.values()))
        axes.set_xlabel(short_path(swept))
        axes.set_ylabel(metric)
        if len(groups) > 1:
            legend_above(axes, [_label(arms[0].fixed) for arms in groups.values()])
    return figure


def market_sweeps_figure(
    experiment: StoredExperiment,
    claim: Claim,
    metric: str,
    *,
    description: str,
    swept: str = "population.depth",
    width: Width = "single",
    allow_mixed: bool = False,
) -> Figure:
    """Return ``metric`` along ``swept`` per market, counterexamples to ``claim`` highlighted.

    One thin line per market sweep (``sweeps``): neutral where the claim holds, in the
    highlight color where it fails, dotted where it does not apply. The legend counts
    each. ``description`` titles the figure.

    Parameters
    ----------
    experiment
        A stored experiment.
    claim
        The claim whose counterexamples are highlighted.
    metric
        The metric's column.
    description
        The figure's title.
    swept
        The swept axis's path.
    width
        ``"single"`` or ``"double"``: a single- or double-column figure.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        As :func:`sweeps`, for a sampled experiment, or as :func:`table_provenance`.
    """
    refuse_sampled(experiment.config, "a per-market figure")
    table_provenance(experiment.table, allow_mixed=allow_mixed)
    found = sweeps(experiment, swept)
    counts = dict.fromkeys(_VERDICT_STYLES, 0)
    with styled():
        figure, axes = new_figure(width)
        ticks: dict[float, str] = {}
        # Many overlapping lines fade so that their density shows (opaque up to ``CROWD``).
        fade = min(1.0, CROWD / max(len(found), 1))
        for sweep in found:
            verdict = claim(sweep)
            kind = (
                UNDEFINED
                if isinstance(verdict, Undefined)
                else HOLDS
                if verdict.holds
                else COUNTEREXAMPLE
            )
            counts[kind] += 1
            arms: list[Cell] = [None if pd.isna(v) else v for v in sweep.rows[swept].tolist()]
            positions, labels = _positions(arms)
            ticks |= dict(zip(positions, labels, strict=True))
            values: list[float] = sweep.rows[metric].astype(float).tolist()
            style = _VERDICT_STYLES[kind]
            axes.plot(
                positions,
                values,
                color=style.color,
                linewidth=style.linewidth,
                linestyle=style.linestyle,
                alpha=style.alpha * fade,
                zorder=style.zorder,
                gid=kind,
            )
        for kind, style in _VERDICT_STYLES.items():
            if counts[kind]:
                axes.plot(
                    [],
                    [],
                    color=style.color,
                    linewidth=style.linewidth,
                    linestyle=style.linestyle,
                    label=f"{kind} ({counts[kind]})",
                )
        axes.set_xticks(list(ticks), list(ticks.values()))
        axes.set_xlabel(short_path(swept))
        axes.set_ylabel(metric)
        labels = [f"{k} ({counts[k]})" for k in _VERDICT_STYLES if counts[k]]
        legend_above(axes, labels, title=description)
    return figure


def covariate_figure(
    experiment: StoredExperiment,
    metric: str,
    measure: str,
    *,
    bins: int = DEFAULT_BINS,
    difference: tuple[Cell, Cell] | None = None,
    swept: str = DEPTH,
    width: Width = "single",
    allow_mixed: bool = False,
) -> Figure:
    """Return ``metric`` against the network measure ``measure``: one series per arm.

    Each run is a faint point; each quantile bin of the measure is a marker at the bin's
    mean measure with the metric's mean and 95% t interval
    (``barnet.analysis.covariates``). With ``difference = (arm, baseline)``, the paired
    difference on ``swept`` is drawn instead, one series per combination of the other
    population axes.

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    measure
        The measure's column, such as ``"network.spectral_radius"``.
    bins
        The number of quantile bins.
    difference
        The (arm, baseline) values of ``swept`` to difference, or ``None``.
    swept
        The population axis of the difference.
    width
        ``"single"`` or ``"double"``: a single- or double-column figure.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        As :func:`~barnet.analysis.covariate_summary`, or if there would be more than
        ``MAX_LINES`` series.
    """
    summary = covariate_summary(
        experiment,
        metric,
        measure,
        bins=bins,
        difference=difference,
        swept=swept,
        allow_mixed=allow_mixed,
    )
    data = covariate_data(
        experiment,
        metric,
        measure,
        difference=difference,
        swept=swept,
        allow_mixed=allow_mixed,
    )
    series = summary.differences if difference is not None else summary.arms
    _check_lines(len(series))
    labels = [_label(arm.arm) or metric for arm in series]
    with styled():
        figure, axes = new_figure(width)
        for slot, (arm, (_, frame)) in enumerate(zip(series, data, strict=True)):
            _binned_series(axes, slot, labels[slot], frame.dropna(subset=[Y, X]), arm.bins)
        axes.set_xlabel(measure.removeprefix("network."))
        if difference is not None:
            arm_value, baseline = difference
            axes.set_ylabel(f"{metric}: {_cell_text(arm_value)} minus {_cell_text(baseline)}")
        else:
            axes.set_ylabel(metric)
        if len(series) > 1:
            legend_above(axes, labels)
    return figure


def _binned_series(
    axes: AxesView, slot: int, label: str, complete: pd.DataFrame, bins: Sequence[BinnedMean]
) -> None:
    """Draw one series: its rows as faint points, its binned means with 95% intervals."""
    axes.scatter(
        complete[X].tolist(),
        complete[Y].tolist(),
        c=[PALETTE[slot]] * len(complete),
        s=POINT_SIZE,
        marker=MARKERS[slot],
        edgecolors="none",
        linewidths=0.0,
        zorder=1,
        gid=POINTS,
        alpha=POINT_ALPHA,
    )
    means = [b.mean.estimate for b in bins]
    below = [b.mean.estimate - _or(b.mean.low, b.mean.estimate) for b in bins]
    above = [_or(b.mean.high, b.mean.estimate) - b.mean.estimate for b in bins]
    container = axes.errorbar(
        [b.x_mean for b in bins],
        means,
        yerr=[below, above],
        color=PALETTE[slot],
        marker=MARKERS[slot],
        capsize=2,
        elinewidth=1,
        label=label,
    )
    container.lines[0].set_gid(BINNED)


def agent_figure(
    experiment: StoredExperiment,
    outcome: str,
    measure: str,
    *,
    bins: int = DEFAULT_BINS,
    group: str | None = None,
    width: Width = "single",
    allow_mixed: bool = False,
) -> Figure:
    """Return the agent outcome ``outcome`` against the agent measure ``measure``, per arm.

    Each agent of each population run is a faint point; each quantile bin of the measure
    (pooled over markets) is a marker at the bin's mean measure with the outcome's mean
    and 95% t interval (``barnet.analysis.agent_analysis``). One series per arm.
    In a simulated experiment the y label gives the largest noise share of the arms.

    Parameters
    ----------
    experiment
        A stored experiment with an agent table.
    outcome
        The agent outcome's column, such as ``"cutoff_error"``.
    measure
        The agent measure's column, such as ``"betweenness"``.
    bins
        The number of quantile bins.
    group
        Draw only this group's agents, such as ``"seller"``, or all with ``None``.
    width
        ``"single"`` or ``"double"``: a single- or double-column figure.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    AnalysisError
        As :func:`~barnet.analysis.agent_summary`, or if there would be more than
        ``MAX_LINES`` series.
    """
    summary = agent_summary(
        experiment, outcome, measure, bins=bins, group=group, allow_mixed=allow_mixed
    )
    data = agent_data(experiment, outcome, measure, group=group, allow_mixed=allow_mixed)
    _check_lines(len(summary.arms))
    labels = [_label(arm.arm) or outcome for arm in summary.arms]
    with styled():
        figure, axes = new_figure(width)
        for slot, (arm, (_, frame)) in enumerate(zip(summary.arms, data, strict=True)):
            _binned_series(axes, slot, labels[slot], frame.dropna(subset=[Y, X]), arm.bins)
        axes.set_xlabel(measure if group is None else f"{measure} ({group} group)")
        shares = [arm.noise_share for arm in summary.arms if arm.noise_share is not None]
        noise = "" if not shares else f" (noise share up to {max(shares):.2g})"
        axes.set_ylabel(outcome + noise)
        if len(summary.arms) > 1:
            legend_above(axes, labels)
    return figure


def _or(value: float | None, default: float) -> float:
    return default if value is None else value


def _cell_text(value: Cell) -> str:
    return INFINITY_LABEL if value is None else str(value)
