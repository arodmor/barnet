"""Interval coverage: whether simulated runs' 95% intervals are honest.

A simulated experiment of stationary populations has an exact twin: the same design,
evaluated exactly, whose metric values are the truth each simulated interval should
cover. For each metric, the share of runs whose batch-means 95% interval covers the
exact value should be about 0.95. The report gives that share with a Clopper-Pearson
interval at ``COVERAGE_LEVEL``, and flags a metric whose coverage is below 0.95 beyond
it (intervals too narrow, for example from batches too short for the correlation time,
or from the bias of ratio estimates in short batches). Columns that are not smooth get no
interval (``barnet.metric_columns``) and are listed apart.

:func:`agent_coverage` does the same for the agent table's per-agent intervals: one
comparison per run and agent.
"""

import math
from dataclasses import dataclass, field
from datetime import date

import pandas as pd
from scipy.stats import binomtest

from barnet.analysis.claims import arm_rows
from barnet.analysis.provenance import (
    AnalysisError,
    TableProvenance,
    check_seeds,
    match_keys,
    table_provenance,
    twin_design,
)
from barnet.experiments import ExperimentConfig, StoredExperiment
from barnet.metric_columns import smooth_columns_of
from barnet.rounding import tie_tolerance

#: Nominal coverage of the batch-means intervals.
NOMINAL = 0.95
#: Confidence of the interval around the observed coverage (many metrics are checked,
#: so a false flag should be rare: 0.999 two-sided).
COVERAGE_LEVEL = 0.999


@dataclass(frozen=True)
class MetricCoverage:
    """One metric's coverage: runs compared and covered, and the observed share's interval.

    Parameters
    ----------
    metric
        The metric's column.
    compared
        The runs compared.
    covered
        The runs whose interval covers the exact value.
    low
        The low end of the observed share's interval (NaN if none compared).
    high
        The high end of the observed share's interval (NaN if none compared).
    missing
        The runs without an interval or an exact value.
    """

    metric: str
    compared: int
    covered: int
    low: float
    high: float
    missing: int

    @property
    def share(self) -> float:
        """The observed coverage."""
        return self.covered / self.compared if self.compared else math.nan

    @property
    def flagged(self) -> bool:
        """Whether coverage is below nominal beyond the interval (intervals too narrow)."""
        return self.compared > 0 and self.high < NOMINAL


@dataclass(frozen=True)
class CoverageReport:
    """Coverage of every metric of a simulated experiment against its exact twin.

    Parameters
    ----------
    config
        The simulated experiment's configuration.
    metrics
        Each metric's coverage.
    provenance
        The provenance of the simulated table.
    without_intervals
        The recorded columns that are not smooth, so have no intervals to check.
    """

    config: ExperimentConfig
    metrics: tuple[MetricCoverage, ...]
    provenance: TableProvenance = field(repr=False)
    without_intervals: tuple[str, ...] = ()

    def evidence_line(self, day: date, config_path: str, description: str) -> str:
        """Return the report as a ``simulation`` evidence line.

        Parameters
        ----------
        day
            The date of the evidence.
        config_path
            The configuration's path, as the line cites it.
        description
            What the experiment checks.

        Returns
        -------
        str
            The evidence line.
        """
        parts = [
            f"{m.metric} {m.covered}/{m.compared} ({m.share:.3f}, "
            f"{COVERAGE_LEVEL:.1%} CI [{m.low:.3f}, {m.high:.3f}]"
            + (", flagged" if m.flagged else "")
            + ")"
            for m in self.metrics
        ]
        return (
            f"{day.isoformat()} · simulation · {description}: {'; '.join(parts)} "
            f"(`barnet run {config_path}`, R = {self.config.replications}, "
            f"seed {self.config.seed}, {self.provenance.describe()})"
        )


def coverage(
    simulated: StoredExperiment, exact: StoredExperiment, *, allow_mixed: bool = False
) -> CoverageReport:
    """Return the coverage of ``simulated``'s intervals by ``exact``'s values.

    Runs match on (grid point, replication) and the axis values; the configurations must
    agree except in name, replications, study, simulation and arithmetic. A run whose
    metric has no interval, or no exact value, is counted as missing.

    Parameters
    ----------
    simulated
        The simulated experiment.
    exact
        Its exact twin.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    CoverageReport
        Each metric's coverage.

    Raises
    ------
    AnalysisError
        If ``simulated`` has no simulation block or ``exact`` has one, the designs
        differ, matched runs have different run seeds, or as :func:`table_provenance`.
    """
    provenance, keys = _check_twins(simulated, exact, allow_mixed)
    sim_arms = arm_rows(simulated.table)[["run_id", *keys]]
    exact_arms = arm_rows(exact.table)
    intervals = simulated.intervals
    report: list[MetricCoverage] = []
    recorded = set[str]() if intervals.empty else set(intervals["metric"].astype(str))
    smooth = set(smooth_columns_of(simulated.config.metrics))
    names = sorted(recorded & smooth)
    for metric in names:
        selected: pd.DataFrame = intervals.loc[intervals["metric"] == metric]
        rows: pd.DataFrame = selected[["run_id", "low", "high"]]
        truth_rows: pd.DataFrame = exact_arms[[*keys, metric]]
        merged: pd.DataFrame = sim_arms.merge(rows, on="run_id", how="left").merge(
            truth_rows.rename(columns={metric: "truth"}), on=keys, how="inner"
        )
        report.append(_covered(metric, merged))
    return CoverageReport(
        simulated.config, tuple(report), provenance, tuple(sorted(recorded - smooth))
    )


def _check_twins(
    simulated: StoredExperiment, exact: StoredExperiment, allow_mixed: bool
) -> tuple[TableProvenance, list[str]]:
    """Check that ``exact`` is ``simulated``'s exact twin; return provenance and match keys.

    Raises
    ------
    AnalysisError
        As :func:`coverage`.
    """
    if simulated.config.simulation is None or exact.config.simulation is not None:
        raise AnalysisError("compare a simulated experiment with an exact one")
    if twin_design(simulated.config, simulation=True) != twin_design(
        exact.config, simulation=True
    ):
        raise AnalysisError("the two experiments differ in more than simulation")
    provenance = table_provenance(simulated.table, allow_mixed=allow_mixed)
    keys = match_keys(simulated.config)
    check_seeds(arm_rows(simulated.table), arm_rows(exact.table), keys)
    return provenance, keys


def _covered(name: str, merged: pd.DataFrame) -> MetricCoverage:
    """Count the rows of ``merged`` whose [``low``, ``high``] covers ``truth``.

    A row without an interval or an exact value is missing. An exact value within its
    rounding (:func:`barnet.rounding.tie_tolerance`) of an end counts as covered, so a
    zero-width interval covers a value equal to it.
    """
    covered = compared = missing = 0
    lows: list[float] = merged["low"].astype(float).tolist()
    highs: list[float] = merged["high"].astype(float).tolist()
    truths: list[float] = merged["truth"].astype(float).tolist()
    for low, high, truth in zip(lows, highs, truths, strict=True):
        if math.isnan(low) or math.isnan(high) or math.isnan(truth):
            missing += 1
            continue
        compared += 1
        slack = tie_tolerance(truth)
        covered += low - slack <= truth <= high + slack
    if compared:
        interval = binomtest(covered, compared).proportion_ci(confidence_level=COVERAGE_LEVEL)
        low_bound, high_bound = float(interval.low), float(interval.high)
    else:
        low_bound = high_bound = math.nan
    return MetricCoverage(name, compared, covered, low_bound, high_bound, missing)


def agent_coverage(
    simulated: StoredExperiment, exact: StoredExperiment, *, allow_mixed: bool = False
) -> CoverageReport:
    """Return the coverage of ``simulated``'s per-agent intervals by ``exact``'s agent table.

    As :func:`coverage`, per agent-outcome column: runs match on (grid point,
    replication) and the axis values, and agents by id. Each (run, agent) is one
    comparison; one without an interval (no batches, or a value missing in the exact
    run or the history) is counted as missing. Agents of one market share its history,
    so their intervals are not independent: read a column's share over many markets.
    Columns that are not smooth (``AgentOutcome.smooth_columns``) are listed apart.

    Parameters
    ----------
    simulated
        The simulated experiment, with an agent table.
    exact
        Its exact twin, with the same agent table.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    CoverageReport
        Each agent-outcome column's coverage (in ``metrics``, named by column).

    Raises
    ------
    AnalysisError
        If either experiment has no agent table, as :func:`coverage` otherwise.
    """
    agents = simulated.config.agents
    if agents is None or exact.config.agents is None:
        raise AnalysisError("both experiments need an agent table (an `agents` block)")
    provenance, keys = _check_twins(simulated, exact, allow_mixed)
    sim_runs = arm_rows(simulated.table)[["run_id", *keys]]
    exact_runs = arm_rows(exact.table)[["run_id", *keys]]
    sim_agents = simulated.agents[~simulated.agents["reference"]]
    played: pd.DataFrame = sim_agents[["run_id", "agent"]].merge(sim_runs, on="run_id")
    truth_table = exact.agents[~exact.agents["reference"]].merge(exact_runs, on="run_id")
    intervals = simulated.agent_intervals
    smooth = [c for outcome in agents.outcomes for c in outcome.smooth_columns()]
    report: list[MetricCoverage] = []
    for column in smooth:
        rows = (
            pd.DataFrame(columns=["run_id", "agent", "low", "high"])
            if intervals.empty
            else intervals.loc[intervals["column"] == column, ["run_id", "agent", "low", "high"]]
        )
        merged: pd.DataFrame = played.merge(rows, on=["run_id", "agent"], how="left").merge(
            truth_table[[*keys, "agent", column]].rename(columns={column: "truth"}),
            on=[*keys, "agent"],
            how="inner",
        )
        report.append(_covered(column, merged))
    columns = [c for outcome in agents.outcomes for c in outcome.columns()]
    return CoverageReport(
        simulated.config,
        tuple(report),
        provenance,
        tuple(c for c in columns if c not in smooth),
    )
