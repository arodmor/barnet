"""An agent outcome against an agent measure: per-market correlations and a pooled slope.

The agent table (``barnet.agent_table``) has one row per run and agent. Per arm (each
combination of population-axis values; market axes pooled), :func:`agent_summary`
relates an agent outcome (such as ``cutoff_error`` or ``surplus``) to an agent measure
(such as ``betweenness``) two ways:

- the per-market correlation: within each run (one market), Spearman's (by default) or
  Pearson's correlation across its agents, then the mean over markets with a Student t
  interval (markets are independent; a market whose outcome or measure does not vary has
  no correlation and is counted apart);
- a pooled OLS slope of the outcome on the measure (and optional controls, columns of
  the agent table) over every agent of the arm, with CR1 intervals clustered by market
  instance (replication, and sample point), which nests each market's agents.

In a simulated experiment the outcome is an estimate with noise. The pooled slope
and its clustered interval stay valid: the noise is independent across markets and
enters the residual. The per-market correlations do not: noise pulls them toward 0. So
each arm reports its **noise share**, the agents' mean squared standard error (from the
agent intervals) over the outcome's mean variance across a market's agents; near 0, the
correlations are hardly attenuated, near 1 the outcome's spread within a market is
mostly noise (a correlation shrinks by a factor of about sqrt(1 - share)). The share
treats the agents' errors as independent; agents of one market share its history, so a
positive correlation between their errors (as between trading partners) makes it
overstate the noise's part in the spread, a negative one understate it. A column
estimated with noise is refused as the measure or as a control: noise in a regressor
biases the slope toward 0 (errors in variables).
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import rankdata

from barnet.analysis.claims import arm_rows
from barnet.analysis.covariates import (
    CLUSTER,
    DEFAULT_BINS,
    BinnedMean,
    X,
    Y,
    as_cell,
    quantile_binned_means,
    slope_text,
)
from barnet.analysis.provenance import AnalysisError, TableProvenance, table_provenance
from barnet.analysis.regression import cluster_ols
from barnet.analysis.summaries import Cell, Interval, show_cell, t_interval
from barnet.experiments import ExperimentConfig, StoredExperiment
from barnet.experiments.store import SAMPLE_POINT

__all__ = [
    "AgentArm",
    "AgentSummary",
    "Correlation",
    "agent_data",
    "agent_summary",
    "market_correlation",
]

type Correlation = Literal["spearman", "pearson"]
#: A correlation needs at least this many agents.
FEWEST_AGENTS = 2
#: The agent table's column naming the run.
RUN = "run_id"
#: The agent table's column naming the agent.
AGENT = "agent"


@dataclass(frozen=True)
class AgentArm:
    """One arm's relation of an agent outcome to an agent measure.

    Parameters
    ----------
    arm
        The arm's population-axis values.
    correlation
        The mean per-market correlation with its t interval (``units``: markets).
    undefined
        The markets without a correlation (an outcome or measure that does not vary).
    slope
        The pooled OLS slope with its CR1 interval (``units``: clusters).
    observations
        The agents (rows) in the pooled regression.
    missing
        The rows without an outcome, measure or control value.
    bins
        The outcome's binned means over the measure's quantile bins, pooled over
        markets.
    noise_share
        In a simulated experiment, the agents' mean squared standard error over the
        outcome's mean variance across a market's agents (module docstring); ``None``
        for an exact experiment or an outcome without intervals. It can exceed 1 by
        chance.
    """

    arm: Mapping[str, Cell]
    correlation: Interval | None
    undefined: int
    slope: Interval
    observations: int
    missing: int
    bins: tuple[BinnedMean, ...]
    noise_share: float | None = None


@dataclass(frozen=True)
class AgentSummary:
    """An agent outcome against an agent measure, per arm.

    Parameters
    ----------
    outcome
        The agent outcome's column.
    measure
        The agent measure's column.
    controls
        The control columns of the pooled regression.
    method
        ``"spearman"`` or ``"pearson"``.
    config
        The experiment's configuration.
    arms
        Each arm's correlation and slope.
    group
        The one group of agents analyzed (such as ``"seller"``), or ``None`` for all.
    provenance
        The results table's provenance.
    """

    outcome: str
    measure: str
    controls: tuple[str, ...]
    method: Correlation
    config: ExperimentConfig
    arms: tuple[AgentArm, ...]
    group: str | None
    provenance: TableProvenance = field(repr=False)

    def evidence_line(self, day: date, config_path: str, description: str) -> str:
        """Return the per-market correlations and slopes as a ``simulation`` evidence line.

        Parameters
        ----------
        day
            The date of the evidence.
        config_path
            The committed experiment configuration file.
        description
            What the evidence shows.

        Returns
        -------
        str
            The evidence line.
        """
        parts = [
            "".join(f"{path} {show_cell(v)}: " for path, v in arm.arm.items())
            + f"{self.method} {_correlation_text(arm.correlation)}; "
            + f"pooled slope {slope_text(arm.slope)}"
            + _noise_text(arm.noise_share)
            for arm in self.arms
        ]
        controls = f" given {', '.join(self.controls)}" if self.controls else ""
        only = f" ({self.group} group only)" if self.group is not None else ""
        return (
            f"{day.isoformat()} · simulation · {description}: {self.outcome} against "
            f"{self.measure}{only}{controls}: {'; '.join(parts)} "
            f"(`barnet run {config_path}`, R = {self.config.replications}, "
            f"seed {self.config.seed}, {self.provenance.describe()})"
        )


def _noise_text(share: float | None) -> str:
    if share is None:
        return ""
    return f"; noise share {share:.2g} (simulation noise pulls the correlations toward 0)"


def _correlation_text(correlation: Interval | None) -> str:
    if correlation is None:
        return "undefined in every market"
    bounds = (
        f", 95% CI [{correlation.low:.3g}, {correlation.high:.3g}]"
        if correlation.low is not None and correlation.high is not None
        else ""
    )
    return f"mean {correlation.estimate:.3g}{bounds} ({correlation.units} markets)"


def market_correlation(
    outcome: Sequence[float], measure: Sequence[float], method: Correlation = "spearman"
) -> float | None:
    """Return the correlation of ``outcome`` and ``measure`` across one market's agents.

    Spearman's is Pearson's correlation of the ranks, ties given their average rank.

    Parameters
    ----------
    outcome
        The agents' outcome values.
    measure
        Their measure values, in the same order.
    method
        ``"spearman"`` or ``"pearson"``.

    Returns
    -------
    float or None
        The correlation, or ``None`` with fewer than two agents or a column that does
        not vary.

    Examples
    --------
    >>> from barnet.analysis import market_correlation
    >>> market_correlation([1.0, 2.0, 4.0], [10.0, 20.0, 25.0])
    1.0
    >>> market_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    True
    """
    if len(outcome) < FEWEST_AGENTS:
        return None
    a: npt.NDArray[np.float64] = np.asarray(outcome, dtype=float)
    b: npt.NDArray[np.float64] = np.asarray(measure, dtype=float)
    # A column varies when its values are not all equal: tested exactly, since the
    # centered sum of squares of a constant column is rounding, not zero.
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    if method == "spearman":
        a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum()) / math.sqrt(float((a * a).sum()) * float((b * b).sum()))


def agent_data(
    experiment: StoredExperiment,
    outcome: str,
    measure: str,
    *,
    controls: Sequence[str] = (),
    group: str | None = None,
    allow_mixed: bool = False,
) -> list[tuple[dict[str, Cell], pd.DataFrame]]:
    """Return each arm's agents: one frame of ``y``, ``x``, controls, ``cluster``, run, agent.

    Rows are the agent table's population runs (not reference runs), joined with the
    results table for their arm, replication and sample point. Missing values stay NaN.

    Parameters
    ----------
    experiment
        A stored experiment with an agent table.
    outcome
        The agent outcome's column.
    measure
        The agent measure's column.
    controls
        Further numeric columns of the agent table.
    group
        Keep only the agents of this group (the agent table's ``group``: ``"buyer"`` or
        ``"seller"`` in a buyer-seller market), or all agents with ``None``.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    list of (dict, pandas.DataFrame)
        Each arm's population-axis values and its agents.

    Raises
    ------
    AnalysisError
        If the experiment has no agent table, a column is missing, the group has no
        agents, or as :func:`table_provenance` does.
    """
    if experiment.agents.empty:
        raise AnalysisError(
            f"experiment {experiment.config.name!r} has no agent table: give its "
            "configuration an agents block"
        )
    table = arm_rows(experiment.table)
    table_provenance(table, allow_mixed=allow_mixed)
    agents = experiment.agents
    absent = [c for c in (outcome, measure, *controls) if c not in agents.columns]
    if absent:
        raise AnalysisError(f"the agent table has no column {', '.join(absent)}")
    population = [a.path for a in experiment.config.axis_list if a.on_population]
    runs = table[[RUN, "replication", SAMPLE_POINT, *population]]
    played = agents[~agents["reference"].astype(bool)]
    if group is not None:
        played = played[played["group"] == group]
        if played.empty:
            raise AnalysisError(f"the agent table has no agents in group {group!r}")
    joined = played.merge(runs, on=RUN, how="inner")
    frame = pd.DataFrame(
        {
            Y: pd.to_numeric(joined[outcome]).astype(float),
            X: pd.to_numeric(joined[measure]).astype(float),
            **{c: pd.to_numeric(joined[c]).astype(float) for c in controls},
            CLUSTER: [
                f"{r}/{s}"
                for r, s in zip(joined["replication"], joined[SAMPLE_POINT], strict=True)
            ],
            RUN: joined[RUN],
            AGENT: joined[AGENT],
        },
        index=joined.index,
    )
    if not population:
        return [({}, frame)]
    arms: list[tuple[dict[str, Cell], pd.DataFrame]] = []
    for keys, rows in joined.groupby(population, sort=False, dropna=False):
        values = cast("tuple[object, ...]", keys)
        arm = {path: as_cell(v) for path, v in zip(population, values, strict=True)}
        arms.append((arm, frame.loc[rows.index]))
    return arms


def _noisy_columns(intervals: pd.DataFrame) -> set[str]:
    """Return the agent columns a simulation estimated with noise.

    A column is exact only if every one of its half-widths is 0; a positive or missing
    one (an estimate without an interval) makes it noisy.
    """
    if intervals.empty:
        return set()
    widths = pd.to_numeric(intervals["half_width"])
    noisy = intervals[widths.isna() | (widths != 0)]
    return set(noisy["column"].astype(str))


def _standard_errors(
    experiment: StoredExperiment, outcome: str
) -> dict[tuple[str, str], float] | None:
    """Return each (run, agent)'s standard error of ``outcome``, or ``None`` if exact."""
    intervals = experiment.agent_intervals
    if intervals.empty:
        return None
    rows = intervals[(intervals["column"] == outcome) & intervals["standard_error"].notna()]
    if rows.empty:
        return None
    keys = zip(rows[RUN].astype(str), rows[AGENT].astype(str), strict=True)
    return dict(zip(keys, rows["standard_error"].astype(float), strict=True))


def _noise_share(complete: pd.DataFrame, errors: Mapping[tuple[str, str], float]) -> float | None:
    """Return the mean squared standard error over the mean within-market variance.

    A ratio of means, not a mean of per-market ratios, which small markets would bias
    upward (the mean of 1 / s^2 exceeds 1 / sigma^2). Agents without a standard error
    are left out; so are markets with fewer than two agents left.
    """
    noise: list[float] = []
    spread: list[float] = []
    for _, market in complete.groupby(RUN, sort=False):
        pairs = [
            (y, errors[(str(run), str(agent))])
            for y, run, agent in zip(market[Y], market[RUN], market[AGENT], strict=True)
            if (str(run), str(agent)) in errors
        ]
        if len(pairs) < FEWEST_AGENTS:
            continue
        noise.append(statistics.fmean(e * e for _, e in pairs))
        spread.append(statistics.variance(y for y, _ in pairs))
    total = math.fsum(spread)
    return math.fsum(noise) / total if total > 0 else None


def _arm(
    arm: dict[str, Cell],
    frame: pd.DataFrame,
    controls: Sequence[str],
    method: Correlation,
    bins: int,
    errors: Mapping[tuple[str, str], float] | None = None,
) -> AgentArm:
    complete = frame.dropna(subset=[Y, X, *controls])
    if complete.empty:
        raise AnalysisError("an arm has no agents with an outcome and a measure")
    correlations: list[float] = []
    undefined = 0
    for _, market in complete.groupby(RUN, sort=False):
        value = market_correlation(market[Y].tolist(), market[X].tolist(), method)
        if value is None:
            undefined += 1
        else:
            correlations.append(value)
    fit = cluster_ols(
        complete[Y].tolist(),
        [complete[X].tolist(), *(complete[c].tolist() for c in controls)],
        complete[CLUSTER].tolist(),
    )
    return AgentArm(
        arm,
        t_interval(correlations) if correlations else None,
        undefined,
        fit.interval(1),
        len(complete),
        len(frame) - len(complete),
        quantile_binned_means(complete, bins),
        None if errors is None else _noise_share(complete, errors),
    )


def agent_summary(
    experiment: StoredExperiment,
    outcome: str,
    measure: str,
    *,
    controls: Sequence[str] = (),
    method: Correlation = "spearman",
    bins: int = DEFAULT_BINS,
    group: str | None = None,
    allow_mixed: bool = False,
) -> AgentSummary:
    """Relate the agent outcome ``outcome`` to the agent measure ``measure``, per arm.

    See the module docstring.

    Parameters
    ----------
    experiment
        A stored experiment with an agent table.
    outcome
        The agent outcome's column, such as ``"cutoff_error"``.
    measure
        The agent measure's column, such as ``"betweenness"``.
    controls
        Further columns of the agent table for the pooled regression.
    method
        ``"spearman"`` (the default) or ``"pearson"``.
    bins
        The number of quantile bins of the measure for the binned means.
    group
        Analyze only this group's agents, such as ``"seller"``. A trade's price is one
        number for both sides, so a buyer's and a seller's position relate to it with
        opposite signs: relate prices to one side at a time.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    AgentSummary
        Each arm's correlation, slope and binned means.

    Raises
    ------
    AnalysisError
        As :func:`agent_data`, if an arm has no complete rows, if the measure does not
        vary within an arm, or if the measure or a control is a column the simulation
        estimated with noise.
    """
    if bins < 1:
        raise AnalysisError(f"bins must be at least 1, got {bins}")
    noisy = _noisy_columns(experiment.agent_intervals)
    for column in (measure, *controls):
        if column in noisy:
            raise AnalysisError(
                f"{column!r} is estimated by simulation with noise: as the measure or a "
                "control it biases the slope toward 0 (errors in variables); relate it as "
                "the outcome, or use a column without noise"
            )
    errors = _standard_errors(experiment, outcome)
    provenance = table_provenance(arm_rows(experiment.table), allow_mixed=allow_mixed)
    data = agent_data(
        experiment, outcome, measure, controls=controls, group=group, allow_mixed=allow_mixed
    )
    arms = tuple(_arm(arm, frame, controls, method, bins, errors) for arm, frame in data)
    return AgentSummary(
        outcome, measure, tuple(controls), method, experiment.config, arms, group, provenance
    )
