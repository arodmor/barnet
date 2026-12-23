"""Figures that studies declare, and writing them as files.

A study lists **figure specs** beside its claims and summaries:

- :class:`SweepFigure`: a metric along a swept axis, one line per arm, with the paired
  summaries' 95% intervals (optionally pooled over the market axes);
- :class:`MarketSweepsFigure`: a metric along the swept axis per market, the
  counterexamples to one of the study's claims (named by its description) highlighted;
- :class:`CovariateFigure`: a metric against a network measure, one series per arm,
  with binned means and their 95% intervals (optionally a paired difference);
- :class:`AgentFigure`: an agent outcome against an agent measure (the experiment's
  agent table), one series per arm, with binned means and their 95% intervals;
- :class:`NetworkFigure`: the network of the ``counterexample``-th market on which one of
  the study's claims fails, at one arm, nodes colored as asked (by an agent measure too);
- for sampled experiments (``barnet.analysis.sensitivity_plots``):
  :class:`MainEffectsFigure`, :class:`SobolFigure` (one metric each) and
  :class:`SignalNoiseFigure` (several metrics; all but the market descriptors by
  default). A spec whose metric the experiment lacks is skipped, and the report says
  so.

``barnet analyze --figures DIR`` writes each as ``<study>-<n>-<kind>.pdf`` and ``.png``,
and ``.pgf`` with ``--pgf`` (:func:`barnet.analysis.save_figure`: provenance in each
file, byte-identical when regenerated). A network figure of a claim with too few
counterexamples is skipped, and the report says so.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from matplotlib.figure import Figure

from barnet.analysis.agent_analysis import agent_summary
from barnet.analysis.claims import Claim
from barnet.analysis.covariates import DEFAULT_BINS
from barnet.analysis.figure_style import DEFAULT_FORMATS, FigureFormat, save_figure
from barnet.analysis.networks import (
    NodeColoring,
    counterexample_run,
    failing_sweeps,
    network_figure,
)
from barnet.analysis.plots import (
    agent_figure,
    covariate_figure,
    market_sweeps_figure,
    sweep_figure,
)
from barnet.analysis.provenance import AnalysisError
from barnet.analysis.sensitivity import NOISE_THRESHOLD
from barnet.analysis.sensitivity_plots import (
    main_effects_figure,
    signal_noise_figure,
    sobol_figure,
)
from barnet.analysis.summaries import Cell, pooled_market_axes, show_cell
from barnet.experiments import StoredExperiment
from barnet.metric_columns import columns_of
from barnet.network_measures import AgentMeasure

DEPTH = "population.depth"


@dataclass(frozen=True)
class SweepFigure:
    """A metric along ``swept``, one line per arm, with 95% intervals.

    Parameters
    ----------
    metric
        The metric's column.
    swept
        The swept axis's path.
    pool_market
        Whether to pool every market axis not in ``keep``.
    keep
        The market axes not pooled.
    """

    metric: str
    swept: str = DEPTH
    pool_market: bool = False
    keep: tuple[str, ...] = ()
    kind: ClassVar[str] = "sweep"


@dataclass(frozen=True)
class MarketSweepsFigure:
    """A metric per market along ``swept``, counterexamples to ``claim`` highlighted.

    Parameters
    ----------
    claim
        The claim whose counterexamples are highlighted.
    metric
        The metric's column.
    swept
        The swept axis's path.
    """

    claim: str
    metric: str
    swept: str = DEPTH
    kind: ClassVar[str] = "market_sweeps"


@dataclass(frozen=True)
class NetworkFigure:
    """The market of a counterexample to ``claim``, at ``arm``, colored by ``coloring``.

    Parameters
    ----------
    claim
        The claim.
    coloring
        ``"submarket"``, ``"cutoff"``, ``"cutoff_error"``, or an agent-level measure.
    counterexample
        Which counterexample, from 0.
    arm
        The arm's value of the swept axis.
    swept
        The swept axis's path.
    """

    claim: str
    coloring: NodeColoring
    counterexample: int = 0
    arm: Cell = 1
    swept: str = DEPTH
    kind: ClassVar[str] = "network"


@dataclass(frozen=True)
class MainEffectsFigure:
    """The main effects of ``metric``: arms by rows, sampled parameters by columns.

    Parameters
    ----------
    metric
        The metric's column.
    """

    metric: str
    kind: ClassVar[str] = "main_effects"


@dataclass(frozen=True)
class SobolFigure:
    """The Sobol S1 and S_T bars of ``metric``, one panel per arm.

    Parameters
    ----------
    metric
        The metric's column.
    """

    metric: str
    kind: ClassVar[str] = "sobol"


@dataclass(frozen=True)
class SignalNoiseFigure:
    """Every arm of ``metrics`` (``None``: all but the market descriptors) by noise share.

    Parameters
    ----------
    metrics
        The metrics' columns; by default all but the market descriptors.
    """

    metrics: tuple[str, ...] | None = None
    kind: ClassVar[str] = "signal_noise"


@dataclass(frozen=True)
class CovariateFigure:
    """A metric against a network measure: points per run, binned means per arm.

    Parameters
    ----------
    metric
        The metric's column.
    measure
        The measure's column, such as ``"network.spectral_radius"``.
    bins
        The number of quantile bins of the measure.
    difference
        The (arm, baseline) values of ``swept`` whose paired difference is drawn
        instead of the metric, or ``None``.
    swept
        The population axis of the difference.
    """

    metric: str
    measure: str
    bins: int = DEFAULT_BINS
    difference: tuple[Cell, Cell] | None = None
    swept: str = DEPTH
    kind: ClassVar[str] = "covariate"


@dataclass(frozen=True)
class AgentFigure:
    """An agent outcome against an agent measure: agents as points, binned means per arm.

    Parameters
    ----------
    outcome
        The agent outcome's column.
    measure
        The agent measure's column, such as ``"betweenness"``.
    bins
        The number of quantile bins of the measure.
    group
        Only this group's agents (such as ``"seller"``), or all with ``None``.
    """

    outcome: str
    measure: str
    bins: int = DEFAULT_BINS
    group: str | None = None
    kind: ClassVar[str] = "agent"


type FigureSpec = (
    SweepFigure
    | CovariateFigure
    | AgentFigure
    | MarketSweepsFigure
    | NetworkFigure
    | MainEffectsFigure
    | SobolFigure
    | SignalNoiseFigure
)


@dataclass(frozen=True)
class Skipped:
    """A declared figure with nothing to draw, and why."""

    reason: str


@dataclass(frozen=True)
class WrittenFigure:
    """A figure written for a report: its files and caption (or why it was skipped)."""

    files: tuple[Path, ...]
    caption: str


def _claim(claims: Mapping[str, Claim], name: str) -> Claim:
    if name not in claims:
        raise AnalysisError(f"the study has no claim {name!r}")
    return claims[name]


def build_figure(
    spec: FigureSpec,
    experiment: StoredExperiment,
    claims: Mapping[str, Claim],
    *,
    noise_threshold: float = NOISE_THRESHOLD,
    allow_mixed: bool = False,
) -> tuple[Figure, str] | Skipped:
    """Return the figure of ``spec`` and its caption, or why there is nothing to draw.

    ``claims`` are the study's claims by description; ``noise_threshold`` flags
    sensitivity arms.

    Raises
    ------
    AnalysisError
        If ``spec`` names a claim the study lacks, or as the figure functions do.
    """
    replications = experiment.config.replications
    if isinstance(spec, MainEffectsFigure | SobolFigure | SignalNoiseFigure):
        return _sensitivity_figure(spec, experiment, noise_threshold, allow_mixed)
    if isinstance(spec, SweepFigure):
        pooled = pooled_market_axes(experiment, spec.swept, spec.keep) if spec.pool_market else ()
        figure = sweep_figure(
            experiment, spec.metric, swept=spec.swept, pooled=pooled, allow_mixed=allow_mixed
        )
        over = f", pooled over {', '.join(pooled)}" if pooled else ""
        return figure, (
            f"{spec.metric} along {spec.swept}: means over R = {replications} replications "
            f"with 95% intervals{over}"
        )
    if isinstance(spec, CovariateFigure):
        return _covariate_figure(spec, experiment, allow_mixed)
    if isinstance(spec, AgentFigure):
        return _agent_figure(spec, experiment, allow_mixed)
    return _claim_figure(spec, experiment, _claim(claims, spec.claim), allow_mixed)


def _claim_figure(
    spec: "MarketSweepsFigure | NetworkFigure",
    experiment: StoredExperiment,
    claim: Claim,
    allow_mixed: bool,
) -> tuple[Figure, str] | Skipped:
    if isinstance(spec, MarketSweepsFigure):
        figure = market_sweeps_figure(
            experiment,
            claim,
            spec.metric,
            description=spec.claim,
            swept=spec.swept,
            allow_mixed=allow_mixed,
        )
        return figure, f"{spec.metric} along {spec.swept} per market: {spec.claim}"
    if spec.counterexample >= len(failing_sweeps(experiment, claim, spec.swept)):
        return Skipped("no counterexample to draw")
    run = counterexample_run(
        experiment,
        claim,
        index=spec.counterexample,
        arm=spec.arm,
        swept=spec.swept,
        allow_mixed=allow_mixed,
    )
    figure = network_figure(
        run.market, outcome=run.outcome, coloring=spec.coloring, population=run.run.population
    )
    return figure, (
        f"counterexample {spec.counterexample + 1} to {spec.claim} (run seed {run.seed}), at "
        f"{spec.swept}={spec.arm}: nodes by {_coloring_name(spec.coloring)}, links by trade "
        "frequency"
    )


def _coloring_name(coloring: NodeColoring) -> str:
    return coloring.column() if isinstance(coloring, AgentMeasure) else coloring.replace("_", " ")


def _covariate_figure(
    spec: CovariateFigure, experiment: StoredExperiment, allow_mixed: bool
) -> tuple[Figure, str] | Skipped:
    absent = [c for c in (spec.metric, spec.measure) if c not in experiment.table.columns]
    if absent:
        return Skipped(f"the experiment has no column {', '.join(absent)}")
    figure = covariate_figure(
        experiment,
        spec.metric,
        spec.measure,
        bins=spec.bins,
        difference=spec.difference,
        swept=spec.swept,
        allow_mixed=allow_mixed,
    )
    what = spec.metric
    if spec.difference is not None:
        arm, baseline = spec.difference
        what = f"{spec.metric} at {spec.swept} {show_cell(arm)} minus {show_cell(baseline)}"
    return figure, (
        f"{what} against {spec.measure}: runs as points, means of {spec.bins} quantile "
        "bins with 95% intervals"
    )


def _agent_figure(
    spec: AgentFigure, experiment: StoredExperiment, allow_mixed: bool
) -> tuple[Figure, str] | Skipped:
    if experiment.agents.empty:
        return Skipped("the experiment has no agent table")
    absent = [c for c in (spec.outcome, spec.measure) if c not in experiment.agents.columns]
    if absent:
        return Skipped(f"the agent table has no column {', '.join(absent)}")
    figure = agent_figure(
        experiment,
        spec.outcome,
        spec.measure,
        bins=spec.bins,
        group=spec.group,
        allow_mixed=allow_mixed,
    )
    only = "" if spec.group is None else f" ({spec.group} group)"
    return figure, (
        f"{spec.outcome} against {spec.measure}{only}: agents as points, means of {spec.bins} "
        "quantile bins pooled over markets (descriptive 95% intervals: agents of one "
        "market are not independent)" + _noise_caption(spec, experiment, allow_mixed)
    )


def _noise_caption(spec: AgentFigure, experiment: StoredExperiment, allow_mixed: bool) -> str:
    """Return the caption's note on simulation noise, empty for an exact experiment."""
    if experiment.config.simulation is None:
        return ""
    summary = agent_summary(
        experiment, spec.outcome, spec.measure, group=spec.group, allow_mixed=allow_mixed
    )
    shares = [arm.noise_share for arm in summary.arms if arm.noise_share is not None]
    if not shares:
        return ""
    return (
        f"; simulated, noise share up to {max(shares):.2g}: noise pulls the per-market "
        "correlations toward 0"
    )


def _sensitivity_figure(
    spec: "MainEffectsFigure | SobolFigure | SignalNoiseFigure",
    experiment: StoredExperiment,
    noise_threshold: float,
    allow_mixed: bool,
) -> tuple[Figure, str] | Skipped:
    columns = columns_of(experiment.config.metrics)
    replications = experiment.config.replications
    if isinstance(spec, SignalNoiseFigure):
        absent = [m for m in spec.metrics or () if m not in columns]
        if absent:
            return Skipped(f"the experiment has no column {', '.join(absent)}")
        figure = signal_noise_figure(
            experiment, spec.metrics, noise_threshold=noise_threshold, allow_mixed=allow_mixed
        )
        return figure, (
            f"noise share of every metric's replication means (R = {replications}) per arm; "
            f"flagged beyond {noise_threshold:g}"
        )
    if spec.metric not in columns:
        return Skipped(f"the experiment has no column {spec.metric}")
    if isinstance(spec, SobolFigure):
        sample = experiment.config.sample
        if sample is not None and sample.method != "saltelli":
            return Skipped(f"Sobol bars need a Saltelli sample, not a {sample.method} one")
        figure = sobol_figure(
            experiment, spec.metric, noise_threshold=noise_threshold, allow_mixed=allow_mixed
        )
        return figure, (
            f"Sobol indices of {spec.metric} per arm with 95% bootstrap intervals; "
            "flagged arms drawn neutral"
        )
    figure = main_effects_figure(experiment, spec.metric, allow_mixed=allow_mixed)
    return figure, (
        f"main effects of {spec.metric}: point means, binned means with 95% intervals, and "
        "+/- 2 noise SDs of one point mean (shaded)"
    )


def write_figures(
    specs: Sequence[FigureSpec],
    experiment: StoredExperiment,
    claims: Mapping[str, Claim],
    *,
    study: str,
    directory: Path,
    provenance: str,
    noise_threshold: float = NOISE_THRESHOLD,
    allow_mixed: bool = False,
    formats: Sequence[FigureFormat] = DEFAULT_FORMATS,
) -> list[WrittenFigure]:
    """Build and write every figure of ``specs`` into ``directory`` (module docstring)."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[WrittenFigure] = []
    for n, spec in enumerate(specs, start=1):
        built = build_figure(
            spec, experiment, claims, noise_threshold=noise_threshold, allow_mixed=allow_mixed
        )
        if isinstance(built, Skipped):
            written.append(WrittenFigure((), f"{spec.kind} figure {n}: {built.reason}"))
            continue
        figure, caption = built
        stem = directory / f"{study}-{n}-{spec.kind}"
        files = save_figure(figure, stem, title=caption, provenance=provenance, formats=formats)
        written.append(WrittenFigure(files, caption))
    return written
