"""A metric against a network measure: binned means and cluster-robust slopes, per arm.

A network measure (``barnet.network_measures``, recorded by the ``network`` metric as a
``network.`` column) varies continuously from market to market, so a metric is related
to it by regression rather than by arm means. Per arm (each combination of population
axis values; market axes pooled), :func:`covariate_summary` gives

- binned means: the measure's quantile bins, each with the metric's mean and its t
  interval over the runs in the bin;
- an OLS slope of the metric on the measure (and optional controls), with CR1
  cluster-robust intervals (``barnet.analysis.regression``), clustered by market
  instance (replication, and sample point in a sampled experiment).

With ``difference = (arm, baseline)`` on a swept population axis it also regresses, the
same way, the paired difference between the two arms on the same market (arm minus
baseline), which removes what the markets share.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from barnet.analysis.claims import arm_rows
from barnet.analysis.provenance import AnalysisError, TableProvenance, table_provenance
from barnet.analysis.regression import cluster_ols
from barnet.analysis.summaries import Cell, Interval, show_cell, t_interval
from barnet.experiments import ExperimentConfig, StoredExperiment
from barnet.experiments.store import SAMPLE_POINT

__all__ = [
    "DEFAULT_BINS",
    "BinnedMean",
    "CovariateArm",
    "CovariateSummary",
    "covariate_data",
    "covariate_summary",
    "quantile_binned_means",
]

#: The number of quantile bins of the measure, by default.
DEFAULT_BINS = 5
DEPTH = "population.depth"
#: The columns of :func:`covariate_data`'s frames besides the controls.
Y, X, CLUSTER = "y", "x", "cluster"


@dataclass(frozen=True)
class BinnedMean:
    """The metric's mean over the runs whose measure falls in one quantile bin.

    Parameters
    ----------
    low
        The bin's smallest measure value.
    high
        The bin's largest measure value.
    x_mean
        The measure's mean in the bin.
    mean
        The metric's mean with its t interval over the bin's runs.
    """

    low: float
    high: float
    x_mean: float
    mean: Interval


@dataclass(frozen=True)
class CovariateArm:
    """One arm's relation of the metric (or paired difference) to the measure.

    Parameters
    ----------
    arm
        The arm's population-axis values (for a difference, the other population axes).
    slope
        The OLS slope on the measure with its CR1 interval (``units``: clusters).
    observations
        The runs (or pairs) used.
    missing
        The runs (or pairs) without a metric, measure or control value.
    bins
        The binned means.
    """

    arm: Mapping[str, Cell]
    slope: Interval
    observations: int
    missing: int
    bins: tuple[BinnedMean, ...]


@dataclass(frozen=True)
class CovariateSummary:
    """A metric against a network measure, per arm, and optionally a paired difference.

    Parameters
    ----------
    metric
        The metric's column.
    measure
        The measure's column.
    controls
        The control columns of the regressions.
    config
        The experiment's configuration.
    arms
        Each arm's binned means and slope.
    differences
        With ``difference``, the paired difference's binned means and slope, per
        combination of the other population axes; otherwise empty.
    difference
        The (arm, baseline) values of ``swept`` that are differenced, or ``None``.
    swept
        The population axis of the difference.
    provenance
        The table's provenance.
    """

    metric: str
    measure: str
    controls: tuple[str, ...]
    config: ExperimentConfig
    arms: tuple[CovariateArm, ...]
    differences: tuple[CovariateArm, ...]
    difference: tuple[Cell, Cell] | None
    swept: str
    provenance: TableProvenance = field(repr=False)

    def evidence_line(self, day: date, config_path: str, description: str) -> str:
        """Return the slopes as a ``simulation`` evidence line.

        The paired differences' slopes are stated when there are any; otherwise each
        arm's.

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
        if self.differences and self.difference is not None:
            arm, baseline = self.difference
            what = f"{self.metric} at {self.swept} {show_cell(arm)} minus {show_cell(baseline)}"
            shown = self.differences
        else:
            what, shown = self.metric, self.arms
        controls = f" given {', '.join(self.controls)}" if self.controls else ""
        parts = [f"{_arm_text(a.arm)}{slope_text(a.slope)}" for a in shown]
        return (
            f"{day.isoformat()} · simulation · {description}: slope of {what} on "
            f"{self.measure}{controls}: {'; '.join(parts)} "
            f"(`barnet run {config_path}`, R = {self.config.replications}, "
            f"seed {self.config.seed}, {self.provenance.describe()})"
        )


def _arm_text(arm: Mapping[str, Cell]) -> str:
    return "".join(f"{path} {show_cell(value)}: " for path, value in arm.items())


def slope_text(slope: Interval) -> str:
    """Return a CR1 slope for an evidence line: estimate, interval, clusters."""
    bounds = (
        f", 95% CI [{slope.low:.3g}, {slope.high:.3g}]"
        if slope.low is not None and slope.high is not None
        else ""
    )
    return f"{slope.estimate:.3g}{bounds} (CR1, {slope.units} clusters)"


def as_cell(value: object) -> Cell:
    """Return a table cell as an arm value: missing as ``None``, numbers as Python numbers."""
    if isinstance(value, np.generic):
        value = cast("object", value.item())
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str | int | float):
        return value
    return str(value)


def _matches(column: "pd.Series[Any]", cell: Cell) -> "pd.Series[bool]":
    if cell is None:
        return column.isna()
    return column == cell


def _require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    absent = [c for c in columns if c not in table.columns]
    if absent:
        raise AnalysisError(f"the results table has no column {', '.join(absent)}")


def covariate_data(
    experiment: StoredExperiment,
    metric: str,
    measure: str,
    *,
    controls: Sequence[str] = (),
    difference: tuple[Cell, Cell] | None = None,
    swept: str = DEPTH,
    allow_mixed: bool = False,
) -> list[tuple[dict[str, Cell], pd.DataFrame]]:
    """Return the data of each arm: one frame of ``y``, ``x``, the controls and ``cluster``.

    Without ``difference``, an arm is a combination of population-axis values and
    ``y`` is the metric; with it, an arm is a combination of the other population axes
    and ``y`` is the metric at ``swept`` = arm minus at ``swept`` = baseline, on the
    same market (same replication, sample point and market axes). ``x`` and the
    controls are the arm run's. Rows with a missing value are kept (with NaN).

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    measure
        The measure's column (a ``network.`` column, or any numeric column).
    controls
        Further numeric columns to regress on.
    difference
        The (arm, baseline) values of ``swept`` to difference, or ``None``.
    swept
        The population axis of the difference.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    list of (dict, pandas.DataFrame)
        Each arm's population-axis values and its data.

    Raises
    ------
    AnalysisError
        If a column is missing, ``swept`` is not a population axis of the experiment,
        or as :func:`table_provenance` does.
    """
    table = arm_rows(experiment.table)
    table_provenance(table, allow_mixed=allow_mixed)
    _require_columns(table, [metric, measure, *controls])
    config = experiment.config
    population = [a.path for a in config.axis_list if a.on_population]
    if difference is not None:
        if swept not in population:
            raise AnalysisError(f"{swept!r} is not a population axis of the experiment")
        table = _paired(table, config, metric, measure, controls, difference, swept)
        population = [p for p in population if p != swept]
        metric_column = Y
    else:
        metric_column = metric
    frame = pd.DataFrame(
        {
            Y: pd.to_numeric(table[metric_column]).astype(float),
            X: pd.to_numeric(table[measure]).astype(float),
            **{c: pd.to_numeric(table[c]).astype(float) for c in controls},
            CLUSTER: [
                f"{r}/{s}" for r, s in zip(table["replication"], table[SAMPLE_POINT], strict=True)
            ],
        },
        index=table.index,
    )
    if not population:
        return [({}, frame)]
    arms: list[tuple[dict[str, Cell], pd.DataFrame]] = []
    for keys, rows in table.groupby(population, sort=False, dropna=False):
        values = cast("tuple[object, ...]", keys)
        arm = {path: as_cell(v) for path, v in zip(population, values, strict=True)}
        arms.append((arm, frame.loc[rows.index]))
    return arms


def _paired(
    table: pd.DataFrame,
    config: ExperimentConfig,
    metric: str,
    measure: str,
    controls: Sequence[str],
    difference: tuple[Cell, Cell],
    swept: str,
) -> pd.DataFrame:
    """Return one row per market and other population arm: the difference ``y``."""
    arm, baseline = difference
    keys = [
        "replication",
        SAMPLE_POINT,
        *(a.path for a in config.axis_list if a.path != swept),
        *config.sample_paths,
    ]
    kept = list(dict.fromkeys([*keys, metric, measure, *controls]))
    first = table.loc[_matches(table[swept], arm), kept]
    second = table.loc[_matches(table[swept], baseline), [*keys, metric]]
    if first.empty or second.empty:
        raise AnalysisError(
            f"{swept} has no arm {show_cell(arm)} or no baseline {show_cell(baseline)}"
        )
    paired = first.merge(second, on=keys, how="left", suffixes=("", ".baseline"))
    paired[Y] = pd.to_numeric(paired[metric]) - pd.to_numeric(paired[f"{metric}.baseline"])
    return paired


def quantile_binned_means(frame: pd.DataFrame, bins: int) -> tuple[BinnedMean, ...]:
    """Return the means of column ``y`` over the quantile bins of column ``x``.

    The ``bins + 1`` quantiles of ``x`` are the edges (repeated edges merged); a value on
    an interior edge falls in the bin above it. Empty bins are dropped.

    Parameters
    ----------
    frame
        A frame with float columns ``x`` and ``y`` and no missing values.
    bins
        The number of quantile bins.

    Returns
    -------
    tuple of BinnedMean
        Each nonempty bin's range and mean of ``x``, and its mean of ``y`` with a t
        interval.
    """
    x: npt.NDArray[np.float64] = frame[X].to_numpy(dtype=float)
    y: npt.NDArray[np.float64] = frame[Y].to_numpy(dtype=float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    assigned: npt.NDArray[np.intp] = np.searchsorted(edges[1:-1], x, side="right")
    found: list[BinnedMean] = []
    for b in range(max(len(edges) - 1, 1)):
        inside: npt.NDArray[np.bool_] = assigned == b
        if not bool(inside.any()):
            continue
        ys = [float(v) for v in y[inside]]
        xs = x[inside]
        found.append(
            BinnedMean(float(xs.min()), float(xs.max()), float(xs.mean()), t_interval(ys))
        )
    return tuple(found)


def _arm(
    arm: dict[str, Cell], frame: pd.DataFrame, controls: Sequence[str], bins: int
) -> CovariateArm:
    complete = frame.dropna(subset=[Y, X, *controls])
    missing = len(frame) - len(complete)
    if complete.empty:
        raise AnalysisError(f"arm {_arm_text(arm) or 'all'} has no complete rows")
    fit = cluster_ols(
        complete[Y].tolist(),
        [complete[X].tolist(), *(complete[c].tolist() for c in controls)],
        complete[CLUSTER].tolist(),
    )
    return CovariateArm(
        arm, fit.interval(1), len(complete), missing, quantile_binned_means(complete, bins)
    )


def covariate_summary(
    experiment: StoredExperiment,
    metric: str,
    measure: str,
    *,
    controls: Sequence[str] = (),
    bins: int = DEFAULT_BINS,
    difference: tuple[Cell, Cell] | None = None,
    swept: str = DEPTH,
    allow_mixed: bool = False,
) -> CovariateSummary:
    """Relate ``metric`` to the network measure ``measure``, per arm (module docstring).

    Parameters
    ----------
    experiment
        A stored experiment.
    metric
        The metric's column.
    measure
        The measure's column, such as ``"network.spectral_radius"``.
    controls
        Further columns to regress on.
    bins
        The number of quantile bins of the measure (equal values share a bin, so there
        may be fewer).
    difference
        The (arm, baseline) values of ``swept`` whose paired difference is also
        regressed, or ``None``.
    swept
        The population axis of the difference.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    CovariateSummary
        Each arm's binned means and slope, and the paired difference's.

    Raises
    ------
    AnalysisError
        As :func:`covariate_data`, if ``bins`` is below 1, if an arm has no complete
        rows, or if the measure does not vary within an arm.
    """
    if bins < 1:
        raise AnalysisError(f"bins must be at least 1, got {bins}")
    provenance = table_provenance(arm_rows(experiment.table), allow_mixed=allow_mixed)
    data = covariate_data(experiment, metric, measure, controls=controls, allow_mixed=allow_mixed)
    arms = tuple(_arm(arm, frame, controls, bins) for arm, frame in data)
    differences: tuple[CovariateArm, ...] = ()
    if difference is not None:
        paired = covariate_data(
            experiment,
            metric,
            measure,
            controls=controls,
            difference=difference,
            swept=swept,
            allow_mixed=allow_mixed,
        )
        differences = tuple(_arm(arm, frame, controls, bins) for arm, frame in paired)
    return CovariateSummary(
        metric,
        measure,
        tuple(controls),
        experiment.config,
        arms,
        differences,
        difference,
        swept,
        provenance,
    )
