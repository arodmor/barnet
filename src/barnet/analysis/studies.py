"""Studies: an experiment's claims and summaries, named so that `barnet analyze` runs them.

A study is a registered set of per-market claims (``barnet.analysis.claims``), paired
summaries (``barnet.analysis.summaries``), sign counts and figure specs
(``barnet.analysis.study_figures``). An experiment configuration
names its study in its ``study`` field; ``analyze`` loads a stored experiment, runs its
study and returns a markdown report with evidence lines for a project's conjecture
register.

A project registers its own studies with :func:`register_study`, from a plugin module
named in its ``[tool.barnet]`` settings (``barnet.experiments.project``). The built-in
studies are general:
- ``simulation``: a simulated experiment's interval coverage against its
  exact twin, and its simulation diagnostics;
- ``sensitivity``: a sampled experiment's Sobol or Morris indices for every
  metric column (the market descriptors excepted), per arm, with noise shares, and the
  signal-against-noise figure.
"""

import itertools
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from barnet.analysis.agent_analysis import AgentSummary, Correlation, agent_summary
from barnet.analysis.claims import (
    Claim,
    ClaimReport,
    arm_rows,
    check_sweeps,
)
from barnet.analysis.collapse import CollapseReport, collapse_test
from barnet.analysis.covariates import (
    DEFAULT_BINS,
    CovariateArm,
    CovariateSummary,
    covariate_summary,
)
from barnet.analysis.coverage import COVERAGE_LEVEL, CoverageReport, coverage
from barnet.analysis.figure_style import DEFAULT_FORMATS, FigureFormat
from barnet.analysis.provenance import (
    AnalysisError,
    TableProvenance,
    refuse_sampled,
    table_provenance,
)
from barnet.analysis.sensitivity import (
    NOISE_THRESHOLD,
    ParameterIndex,
    SensitivityReport,
    sensitivity,
)
from barnet.analysis.study_figures import (
    FigureSpec,
    SignalNoiseFigure,
    WrittenFigure,
    write_figures,
)
from barnet.analysis.summaries import (
    NO_BASELINE,
    Cell,
    Contrast,
    NoBaseline,
    Summary,
    pooled_market_axes,
    show_cell,
    summarize,
)
from barnet.experiments import StoredExperiment
from barnet.markdown import markdown_table
from barnet.metric_columns import MarketDescriptors

DEPTH = "population.depth"
#: Counterexamples listed per claim in a report, unless all are asked for.
LISTED_COUNTEREXAMPLES = 10


@dataclass(frozen=True)
class ClaimSpec:
    """A per-market claim of a study: the conjecture, its description and the claim.

    Parameters
    ----------
    conjecture
        The conjecture's ID in the register.
    description
        What the claim states.
    claim
        The claim.
    """

    conjecture: str
    description: str
    claim: Claim


@dataclass(frozen=True)
class SummarySpec:
    """A paired summary of a study: a metric along an axis, against a baseline.

    Parameters
    ----------
    description
        What the summary shows.
    metric
        The metric's column.
    swept
        The swept axis's path.
    baseline
        The baseline's value of the swept axis; ``None`` is the arm whose value is
        ``None``, which for the depth is unbounded depth (full rationality).
    consecutive
        Whether to contrast consecutive arms rather than each with the baseline.
    pool_market
        Whether to pool every market axis not in ``keep``.
    keep
        The market axes not pooled.
    """

    description: str
    metric: str
    swept: str = DEPTH
    baseline: Cell = None
    consecutive: bool = False
    pool_market: bool = False
    keep: tuple[str, ...] = ()

    def pooled(self, experiment: StoredExperiment) -> tuple[str, ...]:
        """Return the axes to pool: with ``pool_market``, every market axis not kept.

        Parameters
        ----------
        experiment
            A stored experiment.

        Returns
        -------
        tuple of str
            With ``pool_market``, every market axis not kept, except the swept axis;
            otherwise none.
        """
        if not self.pool_market:
            return ()
        return pooled_market_axes(experiment, self.swept, self.keep)


@dataclass(frozen=True)
class SignSpec:
    """A count of markets by the sign of a metric, per arm.

    Parameters
    ----------
    description
        What the count shows.
    metric
        The metric's column.
    """

    description: str
    metric: str


@dataclass(frozen=True)
class CollapseSpec:
    """A collapse test of a metric over iso-x groups.

    Parameters
    ----------
    description
        What the test shows.
    metric
        The metric's column.
    """

    description: str
    metric: str


@dataclass(frozen=True)
class CovariateSpec:
    """A metric against a network measure: binned means and cluster-robust slopes.

    Parameters
    ----------
    description
        What the summary shows.
    metric
        The metric's column.
    measure
        The measure's column, such as ``"network.spectral_radius"``.
    controls
        Further columns to regress on.
    bins
        The number of quantile bins of the measure.
    difference
        The (arm, baseline) values of ``swept`` whose paired difference is also
        regressed, or ``None``.
    swept
        The population axis of the difference.
    """

    description: str
    metric: str
    measure: str
    controls: tuple[str, ...] = ()
    bins: int = DEFAULT_BINS
    difference: tuple[Cell, Cell] | None = None
    swept: str = DEPTH


@dataclass(frozen=True)
class AgentSpec:
    """An agent outcome against an agent measure: per-market correlations, pooled slopes.

    Parameters
    ----------
    description
        What the summary shows.
    outcome
        The agent outcome's column, such as ``"cutoff_error"``.
    measure
        The agent measure's column, such as ``"betweenness"``.
    controls
        Further agent-table columns to regress on.
    method
        ``"spearman"`` or ``"pearson"``: the per-market correlation.
    bins
        The number of quantile bins of the measure.
    group
        Only this group's agents (such as ``"seller"``), or all with ``None``.
    """

    description: str
    outcome: str
    measure: str
    controls: tuple[str, ...] = ()
    method: Correlation = "spearman"
    bins: int = DEFAULT_BINS
    group: str | None = None


@dataclass(frozen=True)
class Study:
    """A named study: its claims, summaries, sign counts and collapse tests.

    Parameters
    ----------
    name
        The study's name, as configurations name it.
    description
        What the study is for.
    claims
        Per-market claims.
    summaries
        Paired summaries.
    signs
        Sign counts.
    collapses
        Collapse tests.
    covariates
        Metrics against network measures.
    agents
        Agent outcomes against agent measures (needs the experiment's agent table).
    coverage
        Whether to check the coverage of the intervals against the exact twin.
    sensitivity
        Whether to run the sensitivity analysis of a sampled experiment.
    noise_threshold
        The noise share above which a sensitivity arm is flagged.
    figures
        The figures to draw.
    """

    name: str
    description: str
    claims: tuple[ClaimSpec, ...] = ()
    summaries: tuple[SummarySpec, ...] = ()
    signs: tuple[SignSpec, ...] = ()
    collapses: tuple[CollapseSpec, ...] = ()
    covariates: tuple[CovariateSpec, ...] = ()
    agents: tuple[AgentSpec, ...] = ()
    coverage: bool = False
    sensitivity: bool = False
    noise_threshold: float = NOISE_THRESHOLD
    figures: tuple[FigureSpec, ...] = ()


_studies: dict[str, Study] = {}


def register_study(study: Study) -> Study:
    """Register ``study`` under its name.

    Parameters
    ----------
    study
        The study.

    Returns
    -------
    Study
        The study itself.

    Raises
    ------
    ValueError
        If another study has the name.

    Examples
    --------
    >>> from barnet.analysis import Study, SummarySpec, register_study, study_named
    >>> study = register_study(Study(
    ...     "trade-by-depth",
    ...     "The trade rate by depth",
    ...     summaries=(SummarySpec("Trade rate by depth", "trade_rate", baseline=None),),
    ... ))
    >>> study_named("trade-by-depth").description
    'The trade rate by depth'

    An experiment configuration names it with ``"study": "trade-by-depth"``, and
    :func:`analyze` (or ``barnet analyze``) runs it.
    """
    if study.name in _studies:
        raise ValueError(f"study {study.name!r} is already registered")
    _studies[study.name] = study
    return study


def study_named(name: str) -> Study:
    """Return the study registered under ``name``.

    Parameters
    ----------
    name
        A registered study's name.

    Returns
    -------
    Study
        The study.

    Raises
    ------
    AnalysisError
        If no study has that name; the message lists the known ones.
    """
    if name not in _studies:
        raise AnalysisError(f"unknown study {name!r}; known studies: {sorted(_studies)}")
    return _studies[name]


SIMULATION_STUDY = register_study(
    Study(
        "simulation",
        "Simulated runs against their exact twin (interval coverage, diagnostics)",
        coverage=True,
    )
)


SENSITIVITY_STUDY = register_study(
    Study(
        "sensitivity",
        "Sensitivity of every metric to the sampled parameters, per arm",
        sensitivity=True,
        figures=(SignalNoiseFigure(),),
    )
)


def sign_counts(experiment: StoredExperiment, metric: str) -> pd.DataFrame:
    """Count the arm rows of every population arm by the sign of ``metric``.

    One row per combination of population-axis values, markets and replications pooled:
    the numbers of markets with the metric positive, zero, negative and missing.

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.

    Returns
    -------
    pandas.DataFrame
        The counts per population arm.

    Raises
    ------
    AnalysisError
        If the experiment is sampled (its rows mix sample points).
    """
    refuse_sampled(experiment.config, "a sign count")
    table = arm_rows(experiment.table)
    axes = [axis.path for axis in experiment.config.axis_list if axis.on_population]
    values = table[metric]
    counted = table[axes].copy() if axes else pd.DataFrame(index=table.index)
    counted["positive"] = values > 0
    counted["zero"] = values == 0
    counted["negative"] = values < 0
    counted["missing"] = values.isna()
    if not axes:
        return counted[["positive", "zero", "negative", "missing"]].sum().to_frame().T
    return counted.groupby(axes, sort=False, dropna=False).sum().reset_index()


@dataclass(frozen=True)
class StudyReport:
    """A study run on a stored experiment: the markdown report, evidence lines and figures.

    Parameters
    ----------
    markdown
        The report.
    evidence
        The evidence lines.
    figures
        The figures written.
    """

    markdown: str
    evidence: tuple[str, ...]
    figures: tuple[WrittenFigure, ...] = ()


def analyze(
    experiment: StoredExperiment,
    *,
    day: date,
    config_path: str,
    allow_mixed: bool = False,
    all_counterexamples: bool = False,
    twin: StoredExperiment | None = None,
    figures_dir: Path | None = None,
    figure_formats: Sequence[FigureFormat] = DEFAULT_FORMATS,
) -> StudyReport:
    """Run the study that ``experiment``'s configuration names and report it.

    A report lists ``LISTED_COUNTEREXAMPLES`` counterexamples per claim, or every one
    (with its market axes) with ``all_counterexamples``. A study with ``coverage``
    needs the experiment's exact ``twin``. With ``figures_dir``, the study's figures are
    written there (``barnet.analysis.study_figures``) and listed in the report.

    Parameters
    ----------
    experiment
        A stored experiment.
    day
        The date of the evidence.
    config_path
        The committed experiment configuration file.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.
    all_counterexamples
        Whether to list every counterexample.
    twin
        The exact twin, for a study with ``coverage``.
    figures_dir
        Where to write the figures; none are drawn without it.
    figure_formats
        The figures' formats: any of ``"pdf"``, ``"png"`` and ``"pgf"`` (PGF needs
        LaTeX, :func:`save_figure`).

    Returns
    -------
    StudyReport
        The report, the evidence lines and the figures.

    Raises
    ------
    AnalysisError
        If the experiment names no study or an unknown one, or as the analyses do.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from barnet import talamas_w
    >>> tmp = tempfile.TemporaryDirectory()
    >>> store = Path(tmp.name) / "experiments"
    >>> from datetime import date
    >>> from barnet.analysis import Study, SummarySpec, analyze, register_study
    >>> from barnet.experiments import ExperimentConfig, load_results, run_experiment
    >>> study = register_study(Study(
    ...     "w-depth-example",
    ...     "Market W by depth",
    ...     summaries=(SummarySpec("Trade rate by depth", "trade_rate", baseline=None),),
    ... ))
    >>> config = ExperimentConfig.model_validate({
    ...     "name": "w-depth",
    ...     "base": {
    ...         "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...         "population": {"kind": "local_talamas", "depth": 1},
    ...     },
    ...     "axes": [{"path": "population.depth", "values": [1, 2, None]}],
    ...     "replications": 2,
    ...     "seed": 1,
    ...     "metrics": [{"kind": "rates"}],
    ...     "study": "w-depth-example",
    ... })
    >>> results = run_experiment(config, store)
    >>> report = analyze(
    ...     load_results(store, "w-depth"),
    ...     day=date(2026, 12, 2),
    ...     config_path="configs/w-depth.json",
    ...     allow_mixed=True,  # this example may run from an uncommitted checkout
    ... )
    >>> print(report.markdown.splitlines()[0])
    # w-depth: Market W by depth
    >>> "| 1 | 0.8 | [0.8, 0.8] | 2 | 0 |" in report.markdown
    True
    >>> len(report.evidence)  # one evidence line per summary
    1
    >>> tmp.cleanup()
    """
    listed = sys.maxsize if all_counterexamples else LISTED_COUNTEREXAMPLES
    name = experiment.config.study
    if name is None:
        raise AnalysisError(f"experiment {experiment.config.name!r} names no study")
    study = study_named(name)
    provenance = table_provenance(experiment.table, allow_mixed=allow_mixed)
    lines = [
        f"# {experiment.config.name}: {study.description}",
        "",
        f"Experiment `{config_path}`, R = {experiment.config.replications}, "
        f"seed {experiment.config.seed}; {provenance.describe()}.",
    ]
    evidence: list[str] = []
    for spec in study.claims:
        report = check_sweeps(
            experiment,
            spec.claim,
            conjecture=spec.conjecture,
            description=spec.description,
            allow_mixed=allow_mixed,
        )
        evidence.append(report.evidence_line(day, config_path))
        lines += [
            "",
            f"## {spec.description}",
            "",
            *_claim_lines(report, listed),
            "",
            evidence[-1],
        ]
    for spec in study.summaries:
        section, line = _summary_section(experiment, spec, day, config_path, allow_mixed)
        lines += section
        evidence += [line] if line is not None else []
    for spec in study.covariates:
        section, line = _covariate_section(experiment, spec, day, config_path, allow_mixed)
        lines += section
        evidence += [line] if line is not None else []
    for spec in study.agents:
        section, line = _agent_section(experiment, spec, day, config_path, allow_mixed)
        lines += section
        evidence += [line] if line is not None else []
    for spec in study.signs:
        counts = sign_counts(experiment, spec.metric)
        lines += ["", f"## {spec.description}", "", *markdown_table(counts)]
    if study.coverage:
        if twin is None:
            raise AnalysisError(f"study {study.name!r} needs the exact twin of the experiment")
        report = coverage(experiment, twin, allow_mixed=allow_mixed)
        evidence.append(
            report.evidence_line(day, config_path, "coverage of 95% batch-means intervals")
        )
        lines += ["", "## coverage of 95% batch-means intervals", "", *_coverage_lines(report)]
        lines += ["", evidence[-1], "", "## simulation diagnostics", "", *_diagnostics(experiment)]
    if study.sensitivity:
        section, found_evidence = _sensitivity_section(
            experiment, day, config_path, study.noise_threshold, allow_mixed
        )
        lines += section
        evidence += found_evidence
    for spec in study.collapses:
        collapse = collapse_test(experiment, spec.metric, allow_mixed=allow_mixed)
        evidence.append(collapse.evidence_line(day, config_path, spec.description))
        lines += ["", f"## {spec.description}", "", *_collapse_lines(collapse), "", evidence[-1]]
    written: tuple[WrittenFigure, ...] = ()
    if figures_dir is not None and study.figures:
        written = _write_figures(
            study, experiment, config_path, provenance, figures_dir, allow_mixed, figure_formats
        )
        lines += ["", "## figures", ""]
        for figure in written:
            files = ", ".join(f"`{p.name}`" for p in figure.files)
            lines.append(f"- {files}: {figure.caption}" if files else f"- {figure.caption}")
    return StudyReport("\n".join(lines) + "\n", tuple(evidence), written)


def _write_figures(
    study: Study,
    experiment: StoredExperiment,
    config_path: str,
    provenance: TableProvenance,
    directory: Path,
    allow_mixed: bool,
    formats: Sequence[FigureFormat],
) -> tuple[WrittenFigure, ...]:
    """Write ``study``'s figures into ``directory``, with the run's provenance."""
    config = experiment.config
    return tuple(
        write_figures(
            study.figures,
            experiment,
            {spec.description: spec.claim for spec in study.claims},
            study=study.name,
            directory=directory,
            provenance=(
                f"experiment {config.name}; barnet run {config_path}; "
                f"R = {config.replications}; seed {config.seed}; {provenance.describe()}"
            ),
            noise_threshold=study.noise_threshold,
            allow_mixed=allow_mixed,
            formats=formats,
        )
    )


def _summary(
    experiment: StoredExperiment, spec: SummarySpec, allow_mixed: bool
) -> tuple[Summary, tuple[Contrast, ...]]:
    pooled = spec.pooled(experiment)

    def run(baseline: Cell | NoBaseline) -> Summary:
        return summarize(
            experiment,
            spec.metric,
            swept=spec.swept,
            baseline=baseline,
            pooled=pooled,
            allow_mixed=allow_mixed,
        )

    if not spec.consecutive:
        summary = run(spec.baseline)
        return summary, summary.contrasts
    # Consecutive arms: each arm against the one before it (Delta(k+1) - Delta(k)).
    means = run(NO_BASELINE)
    arms = list(dict.fromkeys(arm.arm for arm in means.arms))
    contrasts: list[Contrast] = []
    for before, after in itertools.pairwise(arms):
        contrasts += [c for c in run(before).contrasts if c.arm == after]
    return means, tuple(contrasts)


def _summary_section(
    experiment: StoredExperiment,
    spec: SummarySpec,
    day: date,
    config_path: str,
    allow_mixed: bool,
) -> tuple[list[str], str | None]:
    """Return a summary spec's report section and its evidence line (with contrasts)."""
    heading = ["", f"## {spec.description}", ""]
    if spec.metric not in experiment.table.columns:
        return [*heading, "(the column is not in this experiment)"], None
    summary, contrasts = _summary(experiment, spec, allow_mixed)
    section = [*heading, *_summary_lines(summary, contrasts)]
    if not contrasts:
        return section, None
    line = summary.evidence_line(day, config_path, spec.description, contrasts)
    return [*section, "", line], line


def _covariate_section(
    experiment: StoredExperiment,
    spec: CovariateSpec,
    day: date,
    config_path: str,
    allow_mixed: bool,
) -> tuple[list[str], str | None]:
    """Return a covariate spec's report section and its evidence line (if it ran)."""
    heading = ["", f"## {spec.description}", ""]
    absent = [c for c in (spec.metric, spec.measure) if c not in experiment.table.columns]
    if absent:
        return [*heading, "(the column is not in this experiment)"], None
    summary = covariate_summary(
        experiment,
        spec.metric,
        spec.measure,
        controls=spec.controls,
        bins=spec.bins,
        difference=spec.difference,
        swept=spec.swept,
        allow_mixed=allow_mixed,
    )
    line = summary.evidence_line(day, config_path, spec.description)
    return [*heading, *_covariate_lines(summary), "", line], line


def _covariate_lines(summary: CovariateSummary) -> list[str]:
    def table(title: str, arms: Sequence[CovariateArm]) -> list[str]:
        slopes = pd.DataFrame(
            [
                {
                    "arm": cells_text(arm.arm),
                    "slope": f"{arm.slope.estimate:.4g}",
                    "95% CI (CR1)": _bounds(arm.slope.low, arm.slope.high),
                    "clusters": arm.slope.units,
                    "runs": arm.observations,
                    "missing": arm.missing,
                }
                for arm in arms
            ]
        )
        binned = pd.DataFrame(
            [
                {
                    "arm": cells_text(arm.arm),
                    "measure range": f"[{b.low:.4g}, {b.high:.4g}]",
                    "mean": f"{b.mean.estimate:.4g}",
                    "95% CI (t)": _bounds(b.mean.low, b.mean.high),
                    "runs": b.mean.units,
                }
                for arm in arms
                for b in arm.bins
            ]
        )
        return [
            f"{title}: slope on {summary.measure}"
            + (f" given {', '.join(summary.controls)}" if summary.controls else ""),
            "",
            *markdown_table(slopes),
            "",
            "Binned means:",
            "",
            *markdown_table(binned),
        ]

    lines = table(summary.metric, summary.arms)
    if summary.difference is not None:
        arm, baseline = summary.difference
        title = (
            f"{summary.metric} at {summary.swept} {show_cell(arm)} minus {show_cell(baseline)}"
            " (paired by market)"
        )
        lines += ["", *table(title, summary.differences)]
    return lines


def _agent_section(
    experiment: StoredExperiment,
    spec: AgentSpec,
    day: date,
    config_path: str,
    allow_mixed: bool,
) -> tuple[list[str], str | None]:
    """Return an agent spec's report section and its evidence line (if it ran)."""
    heading = ["", f"## {spec.description}", ""]
    if experiment.agents.empty:
        return [*heading, "(the experiment has no agent table)"], None
    absent = [c for c in (spec.outcome, spec.measure) if c not in experiment.agents.columns]
    if absent:
        return [*heading, f"(the agent table has no column {', '.join(absent)})"], None
    summary = agent_summary(
        experiment,
        spec.outcome,
        spec.measure,
        controls=spec.controls,
        method=spec.method,
        bins=spec.bins,
        group=spec.group,
        allow_mixed=allow_mixed,
    )
    line = summary.evidence_line(day, config_path, spec.description)
    return [*heading, *_agent_lines(summary), "", line], line


def _agent_lines(summary: AgentSummary) -> list[str]:
    arms = pd.DataFrame(
        [
            {
                "arm": cells_text(arm.arm),
                f"mean {summary.method}": "—"
                if arm.correlation is None
                else f"{arm.correlation.estimate:.4g}",
                "95% CI (t)": "—"
                if arm.correlation is None
                else _bounds(arm.correlation.low, arm.correlation.high),
                "markets": 0 if arm.correlation is None else arm.correlation.units,
                "undefined": arm.undefined,
                "pooled slope": f"{arm.slope.estimate:.4g}",
                "95% CI (CR1)": _bounds(arm.slope.low, arm.slope.high),
                "clusters": arm.slope.units,
                "agents": arm.observations,
                "missing": arm.missing,
            }
            for arm in summary.arms
        ]
    )
    binned = pd.DataFrame(
        [
            {
                "arm": cells_text(arm.arm),
                "measure range": f"[{b.low:.4g}, {b.high:.4g}]",
                "mean": f"{b.mean.estimate:.4g}",
                "95% CI (t)": _bounds(b.mean.low, b.mean.high),
                "agents": b.mean.units,
            }
            for arm in summary.arms
            for b in arm.bins
        ]
    )
    given = f" given {', '.join(summary.controls)}" if summary.controls else ""
    if summary.group is not None:
        given = f" ({summary.group} group only){given}"
    return [
        f"{summary.outcome} against {summary.measure}{given}: per-market {summary.method} "
        "correlation (mean over markets) and pooled slope (clustered by market)",
        "",
        *markdown_table(arms),
        "",
        "Binned means (pooled over markets; agents are not independent, so these "
        "intervals are descriptive):",
        "",
        *markdown_table(binned),
    ]


def cells_text(cells: Mapping[str, object]) -> str:
    """Return population-axis cells for reports: ``population.depth 1`` (or "all")."""
    return ", ".join(f"{path} {show_cell(v)}" for path, v in cells.items()) or "all"


def _claim_lines(report: ClaimReport, listed: int) -> list[str]:
    lines = [
        f"- markets checked: {report.checked}; comparisons: {report.comparisons}",
        f"- counterexamples: {len(report.counterexamples)}",
    ]
    if report.excluded:
        lines.append(
            "- excluded: " + "; ".join(f"{n} ({why})" for why, n in report.excluded.items())
        )
    if report.worst is not None:
        lines.append(f"- worst measure: {report.worst:.6g}")
    for failure in report.counterexamples[:listed]:
        fixed = ", ".join(f"{k} = {show_cell(v)}" for k, v in failure.fixed.items())
        lines.append(
            f"  - run seed {failure.run_seed} (replication {failure.replication}"
            + (f"; {fixed}" if fixed else "")
            + f"): measure {failure.verdict.measure:.6g}"
        )
    if len(report.counterexamples) > listed:
        lines.append(
            f"  - … and {len(report.counterexamples) - listed} more (`--all-counterexamples`)"
        )
    return lines


def _summary_lines(summary: Summary, contrasts: Sequence[Contrast]) -> list[str]:
    rows = [
        {
            **dict(arm.fixed),
            summary.swept: show_cell(arm.arm),
            "mean": f"{arm.mean.estimate:.4g}",
            "95% CI": _bounds(arm.mean.low, arm.mean.high),
            "R": arm.mean.units,
            "missing": arm.missing,
        }
        for arm in summary.arms
    ]
    lines = markdown_table(pd.DataFrame(rows))
    if contrasts:
        rows = [
            {
                **dict(c.fixed),
                "arm": show_cell(c.arm),
                "minus": show_cell(c.baseline),
                "difference": f"{c.difference.estimate:.4g}",
                "95% CI": _bounds(c.difference.low, c.difference.high),
                "method": c.difference.method,
                "R": c.difference.units,
            }
            for c in contrasts
        ]
        lines += ["", *markdown_table(pd.DataFrame(rows))]
    return lines


def _coverage_lines(report: CoverageReport) -> list[str]:
    rows = [
        {
            "metric": m.metric,
            "covered": m.covered,
            "compared": m.compared,
            "share": f"{m.share:.3f}",
            f"{COVERAGE_LEVEL:.1%} CI": f"[{m.low:.3f}, {m.high:.3f}]",
            "flagged": "yes" if m.flagged else "no",
            "missing": m.missing,
        }
        for m in report.metrics
    ]
    lines = markdown_table(pd.DataFrame(rows))
    if report.without_intervals:
        lines += ["", f"- no intervals (not smooth): {', '.join(report.without_intervals)}"]
    return lines


def _sensitivity_section(
    experiment: StoredExperiment,
    day: date,
    config_path: str,
    noise_threshold: float,
    allow_mixed: bool,
) -> tuple[list[str], list[str]]:
    """Return the report lines and evidence lines of every metric's sensitivity."""
    lines: list[str] = []
    evidence: list[str] = []
    for metric in _sensitivity_columns(experiment):
        found = sensitivity(
            experiment, metric, noise_threshold=noise_threshold, allow_mixed=allow_mixed
        )
        if all(arm.status == "constant" for arm in found.arms):
            lines += ["", f"- {metric}: constant in every arm"]
            continue
        evidence.append(found.evidence_line(day, config_path))
        heading = (
            f"## sensitivity of {metric} ({found.method_name}, {found.points} points, "
            f"R = {experiment.config.replications})"
        )
        lines += ["", heading, "", *_sensitivity_lines(found), "", evidence[-1]]
    return lines, evidence


def _sensitivity_columns(experiment: StoredExperiment) -> list[str]:
    """Every metric column of the experiment except the market descriptors."""
    return [
        column
        for metric in experiment.config.metrics
        if not isinstance(metric, MarketDescriptors)
        for column in metric.columns()
    ]


def _sensitivity_lines(report: SensitivityReport) -> list[str]:
    def bounds(index: ParameterIndex) -> str:
        if index.low is None or index.high is None:
            return ""
        return f"[{index.low:.3g}, {index.high:.3g}]"

    names = ("S1", "ST") if report.method == "saltelli" else ("mu_star", "sigma")
    rows: list[dict[str, str]] = []
    notes: list[str] = []
    for arm in report.arms:
        label = ", ".join(f"{p}={show_cell(v)}" for p, v in arm.cells.items()) or "all"
        if arm.status == "undefined":
            notes.append(f"- {label}: undefined (missing at {arm.missing_points} sample points)")
            continue
        if arm.status == "constant":
            notes.append(f"- {label}: constant")
            continue
        by = {(i.parameter, i.index): i for i in arm.indices}
        for parameter in dict.fromkeys(i.parameter for i in arm.indices):
            first, second = by[parameter, names[0]], by[parameter, names[1]]
            row = {"arm": label, "parameter": parameter}
            if report.method == "saltelli":
                row |= {
                    "S1": f"{first.estimate:.3g}",
                    "S1 95% CI": bounds(first),
                    "ST": f"{second.estimate:.3g}",
                    "ST 95% CI": bounds(second),
                }
            else:
                row |= {
                    "mu*": f"{first.estimate:.3g}",
                    "mu* 95% CI": bounds(first),
                    "sigma": f"{second.estimate:.3g}",
                }
            rows.append(row)
        noise = (
            "unknown (one replication)" if arm.noise_share is None else (f"{arm.noise_share:.3g}")
        )
        flag = f" (flagged: above {report.noise_threshold:g} or unknown)" if arm.flagged else ""
        notes.append(f"- {label}: noise share {noise}{flag}")
    lines = markdown_table(pd.DataFrame(rows)) if rows else []
    return [*lines, *([""] if lines else []), *notes]


def _diagnostics(experiment: StoredExperiment) -> list[str]:
    arms = arm_rows(experiment.table)
    rows = [
        {
            "statistic": name,
            "min": f"{arms[column].min():.4g}",
            "median": f"{arms[column].median():.4g}",
            "max": f"{arms[column].max():.4g}",
        }
        for name, column in (
            ("periods per chain", "sim.periods"),
            ("warm-up", "sim.warmup"),
            ("target R-hat", "sim.rhat"),
            ("target half-width", "sim.half_width"),
        )
    ]
    met = float(arms["sim.target_met"].astype(float).mean())
    return [
        *markdown_table(pd.DataFrame(rows)),
        "",
        f"- share of runs that met the target: {met:.3f}",
    ]


def _collapse_lines(report: CollapseReport) -> list[str]:
    means = report.means.copy()
    for column in ("chi^k", "exp(-x)", "mean", "low", "high"):
        if column in means:
            means[column] = means[column].map(lambda v: "—" if pd.isna(v) else f"{v:.4g}")
    rows = [
        {
            "x": f"{c.x:.6g}",
            "first (k, delta, n)": f"({c.first.k}, {c.first.delta}, {c.first.n})",
            "second (k, delta, n)": f"({c.second.k}, {c.second.delta}, {c.second.n})",
            "difference": f"{c.difference.estimate:.4g}",
            "95% CI": _bounds(c.difference.low, c.difference.high),
            "p": f"{c.p_value:.3g}",
            "Holm": "rejected" if c.rejected else "kept",
        }
        for c in report.contrasts
    ]
    return [*markdown_table(means), "", *markdown_table(pd.DataFrame(rows))]


def _bounds(low: float | None, high: float | None) -> str:
    return "—" if low is None or high is None else f"[{low:.4g}, {high:.4g}]"
