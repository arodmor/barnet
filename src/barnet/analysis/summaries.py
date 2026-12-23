"""Paired summaries: means across replications, and paired differences between arms.

Replications are the independent units of an experiment (6a Further Notes): the arms
of one replication share a market under common pairing, so they are correlated. A mean
of one arm carries a Student t interval over its replications. A difference between an
arm and a baseline arm is formed per market instance and then averaged (a paired t
interval: clustered by replication). Under independent pairing the arms are
independent samples, and the difference carries Welch's interval instead.
"""

import math
import statistics
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Literal

from scipy.stats import t as student_t

from barnet.analysis.claims import arm_rows, axis_value, order_key
from barnet.analysis.provenance import (
    AnalysisError,
    TableProvenance,
    refuse_sampled,
    table_provenance,
)
from barnet.experiments import ExperimentConfig, StoredExperiment

LEVEL = 0.95
#: An interval needs at least two units (a standard deviation).
MIN_UNITS = 2

type Method = Literal["t", "paired t", "Welch", "CR1"]
#: A value of a swept axis: a number, a label, or ``None`` for depth infinity.
type Cell = str | int | float | None


class NoBaseline(Enum):
    """The type of ``NO_BASELINE``: a summary without contrasts."""

    NONE = "none"


#: The default of :func:`summarize`'s ``baseline``: no contrasts.
NO_BASELINE = NoBaseline.NONE


@dataclass(frozen=True)
class Interval:
    """An estimate with its confidence interval at ``level`` over ``units`` units.

    Parameters
    ----------
    estimate
        The estimate.
    low
        The low end of the interval; ``None`` with fewer than two units per sample.
    high
        The high end of the interval; ``None`` as ``low``.
    units
        The replications behind it: of the arm (t), of the pairs (paired t), or of both
        arms (Welch).
    method
        The interval's method.
    level
        The confidence level.
    """

    estimate: float
    low: float | None
    high: float | None
    units: int
    method: Method
    level: float = LEVEL

    @property
    def width(self) -> float:
        """The interval's width (infinite without bounds)."""
        if self.low is None or self.high is None:
            return math.inf
        return self.high - self.low


@dataclass(frozen=True)
class ArmSummary:
    """One arm's mean of a metric.

    Parameters
    ----------
    fixed
        The values of the other, unpooled axes.
    arm
        The arm's value of the swept axis.
    mean
        The arm's mean, with its interval.
    missing
        The replications without a value.
    """

    fixed: Mapping[str, Any]
    arm: Cell
    mean: Interval
    missing: int


@dataclass(frozen=True)
class Contrast:
    """An arm against the baseline arm: the mean difference (arm minus baseline).

    Parameters
    ----------
    fixed
        The values of the other, unpooled axes.
    arm
        The arm's value of the swept axis.
    baseline
        The baseline's value of the swept axis.
    difference
        The mean difference, arm minus baseline, with its interval.
    missing
        The replications without a difference (paired) or, under Welch, the replications
        of either arm without a value.
    """

    fixed: Mapping[str, Any]
    arm: Cell
    baseline: Cell
    difference: Interval
    missing: int


@dataclass(frozen=True)
class Summary:
    """A metric's arm means and contrasts along a swept axis.

    Parameters
    ----------
    metric
        The metric's column.
    swept
        The swept axis's path.
    config
        The experiment's configuration.
    arms
        Each arm's mean.
    contrasts
        Each arm against the baseline.
    provenance
        The table's provenance.
    """

    metric: str
    swept: str
    config: ExperimentConfig
    arms: tuple[ArmSummary, ...]
    contrasts: tuple[Contrast, ...]
    provenance: TableProvenance = field(repr=False)

    def evidence_line(
        self,
        day: date,
        config_path: str,
        description: str,
        contrasts: Sequence[Contrast] | None = None,
    ) -> str:
        """Return ``contrasts`` (``None``: all) as a ``simulation`` evidence line.

        Parameters
        ----------
        day
            The date of the evidence.
        config_path
            The committed experiment configuration file.
        description
            What the evidence shows.
        contrasts
            The contrasts to state; by default all.

        Returns
        -------
        str
            The evidence line.
        """
        shown = self.contrasts if contrasts is None else contrasts
        parts = [f"{self.metric}, {_contrast(self.swept, c)}" for c in shown]
        return (
            f"{day.isoformat()} · simulation · {description}: {'; '.join(parts)} "
            f"(`barnet run {config_path}`, R = {self.config.replications}, "
            f"seed {self.config.seed}, {self.provenance.describe()})"
        )


def _contrast(swept: str, contrast: Contrast) -> str:
    fixed = "".join(f", {path} {show_cell(value)}" for path, value in contrast.fixed.items())
    return (
        f"{swept} {show_cell(contrast.arm)} minus {show_cell(contrast.baseline)}{fixed}: "
        f"{_interval(contrast.difference)}"
    )


def show_cell(value: object) -> str:
    """Return an axis cell for reports: depth infinity (``None``) as "infinity"."""
    return "infinity" if value is None else str(value)


def _interval(interval: Interval) -> str:
    bounds = (
        f", {round(interval.level * 100)}% CI [{interval.low:.3g}, {interval.high:.3g}]"
        if interval.low is not None and interval.high is not None
        else ""
    )
    return (
        f"mean {interval.estimate:.3g}{bounds} ({interval.method}, {interval.units} replications)"
    )


def t_interval(values: Sequence[float], method: Method = "t") -> Interval:
    """Return the mean of ``values`` with its Student t interval at ``LEVEL``.

    Parameters
    ----------
    values
        The values.
    method
        The method recorded on the interval.

    Returns
    -------
    Interval
        The mean and its interval.
    """
    n = len(values)
    mean = math.fsum(values) / n
    if n < MIN_UNITS:
        return Interval(mean, None, None, n, method)
    half = float(student_t.ppf((1 + LEVEL) / 2, n - 1)) * statistics.stdev(values) / math.sqrt(n)
    return Interval(mean, mean - half, mean + half, n, method)


def welch_interval(arm: Sequence[float], baseline: Sequence[float]) -> Interval:
    """Return mean(arm) - mean(baseline) with Welch's interval at ``LEVEL``.

    Its ``units`` are the replications of both arms (independent samples).

    Parameters
    ----------
    arm
        The arm's values.
    baseline
        The baseline's values.

    Returns
    -------
    Interval
        The difference and its interval.
    """
    n, m = len(arm), len(baseline)
    difference = math.fsum(arm) / n - math.fsum(baseline) / m
    if min(n, m) < MIN_UNITS:
        return Interval(difference, None, None, n + m, "Welch")
    a, b = statistics.variance(arm) / n, statistics.variance(baseline) / m
    se = math.sqrt(a + b)
    if se == 0:
        return Interval(difference, difference, difference, n + m, "Welch")
    df = (a + b) ** 2 / (a**2 / (n - 1) + b**2 / (m - 1))
    half = float(student_t.ppf((1 + LEVEL) / 2, df)) * se
    return Interval(difference, difference - half, difference + half, n + m, "Welch")


def _cell(value: object) -> Cell:
    """Return an axis cell as a key: text as is, missing (depth infinity) as ``None``."""
    if isinstance(value, str):
        return value
    missing, number = order_key(value)
    if missing:
        return None
    return int(number) if isinstance(value, int) else number


def summarize(
    experiment: StoredExperiment,
    metric: str,
    *,
    swept: str = "population.depth",
    baseline: Cell | NoBaseline = NO_BASELINE,
    pooled: Sequence[str] = (),
    allow_mixed: bool = False,
) -> Summary:
    """Summarize ``metric`` along ``swept``: arm means and contrasts against ``baseline``.

    ``baseline`` is a value of the swept axis (``None`` for depth infinity); with
    ``NO_BASELINE`` (the default) there are no contrasts. Arms are grouped by every
    other axis (``fixed``) except the ``pooled`` ones: within a replication, the values
    of a pooled arm's cells are averaged (equal weights), and differences are formed
    cell by cell before averaging, so the replication stays the independent unit.
    Contrasts are paired by replication under common pairing, Welch's otherwise.

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    swept
        The swept axis's path.
    baseline
        The baseline's value of the swept axis, or ``NO_BASELINE``.
    pooled
        The axes whose arms are pooled.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    Summary
        The arm means and contrasts.

    Raises
    ------
    AnalysisError
        If ``swept`` or a pooled path is not an axis, or as :func:`table_provenance`.
    """
    config = experiment.config
    refuse_sampled(config, "a paired summary")
    paths = [axis.path for axis in config.axis_list]
    for path in (swept, *pooled):
        if path not in paths:
            raise AnalysisError(f"{path!r} is not an axis of experiment {config.name!r}")
    provenance = table_provenance(experiment.table, allow_mixed=allow_mixed)
    table = arm_rows(experiment.table)
    others = [path for path in paths if path != swept and path not in pooled]
    arms: list[ArmSummary] = []
    contrasts: list[Contrast] = []
    groups = table.groupby(others, sort=False, dropna=False) if others else [((), table)]
    for key, rows in groups:
        values: tuple[Hashable, ...] = key
        fixed = {path: axis_value(v) for path, v in zip(others, values, strict=True)}
        cells = (
            list(zip(*(rows[path].tolist() for path in pooled), strict=True))
            if pooled
            else [()] * len(rows)
        )
        by_arm: dict[Cell, dict[tuple[int, tuple[Hashable, ...]], float]] = {}
        for arm, replication, cell, value in zip(
            rows[swept].tolist(),
            rows["replication"].tolist(),
            cells,
            rows[metric].tolist(),
            strict=True,
        ):
            by_arm.setdefault(_cell(arm), {})[(int(replication), cell)] = float(value)
        # Numbers ascend with depth infinity last; labels keep the grid's order.
        order = (
            list(by_arm)
            if any(isinstance(a, str) for a in by_arm)
            else sorted(by_arm, key=order_key)
        )
        for arm in order:
            means = _by_replication(by_arm[arm])
            observed = [v for v in means.values() if not math.isnan(v)]
            if observed:
                arms.append(
                    ArmSummary(fixed, arm, t_interval(observed), len(means) - len(observed))
                )
        if isinstance(baseline, NoBaseline) or _cell(baseline) not in by_arm:
            continue
        base_cell = _cell(baseline)
        base = by_arm[base_cell]
        for arm in order:
            if arm == base_cell:
                continue
            contrast = _compare(by_arm[arm], base, config.pairing == "common")
            if contrast is not None:
                difference, missing = contrast
                contrasts.append(Contrast(fixed, arm, base_cell, difference, missing))
    return Summary(metric, swept, config, tuple(arms), tuple(contrasts), provenance)


def _by_replication(values: Mapping[tuple[int, tuple[Hashable, ...]], float]) -> dict[int, float]:
    """Return each replication's mean over its cells (NaN if none has a value)."""
    collected: dict[int, list[float]] = {}
    for (replication, _), value in values.items():
        collected.setdefault(replication, [])
        if not math.isnan(value):
            collected[replication].append(value)
    return {r: math.fsum(v) / len(v) if v else math.nan for r, v in collected.items()}


def _compare(
    arm: Mapping[tuple[int, tuple[Hashable, ...]], float],
    base: Mapping[tuple[int, tuple[Hashable, ...]], float],
    paired: bool,
) -> tuple[Interval, int] | None:
    if paired:
        cell_differences = {key: arm[key] - base[key] for key in arm if key in base}
        means = _by_replication(cell_differences)
        differences = [v for v in means.values() if not math.isnan(v)]
        if not differences:
            return None
        return t_interval(differences, "paired t"), len(means) - len(differences)
    a = [v for v in _by_replication(arm).values() if not math.isnan(v)]
    b = [v for v in _by_replication(base).values() if not math.isnan(v)]
    if not a or not b:
        return None
    return welch_interval(a, b), len(_by_replication(arm)) + len(_by_replication(base)) - len(
        a
    ) - len(b)


def pooled_market_axes(
    experiment: StoredExperiment, swept: str, keep: Sequence[str] = ()
) -> tuple[str, ...]:
    """Return every market axis of ``experiment`` but ``swept`` and the ``keep`` ones.

    These are the axes a summary pools over when it averages across market designs.
    """
    return tuple(
        axis.path
        for axis in experiment.config.axis_list
        if axis.segments[0] == "market" and axis.path not in keep and axis.path != swept
    )
