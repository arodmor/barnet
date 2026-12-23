"""Global sensitivity analysis of sampled experiments.

A sampled experiment runs every arm (grid point) at every sample point, with common
seeds (``barnet.experiments.sampling``). For one metric and one arm, the quantity
analyzed is the **replication mean** at each sample point: the sensitivity is that of the
expected metric to the sampled parameters, not of one market draw.

- A **Saltelli** sample gives first- and total-order Sobol indices S1 and ST per
  parameter (Saltelli et al. 2010; SALib's estimator), each with a 95% bootstrap
  interval.
- A **Morris** sample gives mu* (the mean absolute elementary effect, per unit of the
  parameter's range in the unit cube) with a 95% bootstrap interval, and sigma (their
  standard deviation, a sign of nonlinearity or interaction) (Campolongo et al. 2007).

The replication means are noisy. The **noise share** is the variance that the noise adds
to the means across points, as a share of the variance of the means: the part of the
indices' variance that market draws alone would produce. It is estimated by split
halves (even and odd replications): under common seeds each replication's market draw
offsets every point alike, and that offset cancels in the difference of the halves'
means, which the plain within-point variance would count (in an early Morris
screen it put the trade rate's noise share at 0.65 where split halves give 0.15). It is unknown
with one replication. An arm whose noise share exceeds a threshold (``NOISE_THRESHOLD``),
or is unknown, is flagged: its indices may reflect noise rather than the parameters.

An arm whose metric is missing in every replication at some sample point is
**undefined** (never imputed); one whose means do not vary across points is
**constant**. Neither has indices.
"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from SALib.analyze import morris, sobol

from barnet.analysis.claims import arm_rows
from barnet.analysis.provenance import AnalysisError, TableProvenance, table_provenance
from barnet.experiments import ExperimentConfig, SampleSettings, StoredExperiment
from barnet.metric_columns import columns_of
from barnet.rng import stream
from barnet.rounding import tie_tolerance

#: Noise share above which an arm's indices are flagged.
NOISE_THRESHOLD = 0.1
#: Bootstrap resamples behind each interval.
RESAMPLES = 1_000
#: Confidence of the bootstrap intervals.
LEVEL = 0.95

type Status = Literal["defined", "undefined", "constant"]
type IndexName = Literal["S1", "ST", "mu_star", "sigma"]
#: Two points are needed for a variance across points.
MIN_POINTS = 2


@dataclass(frozen=True)
class ParameterIndex:
    """One sensitivity index of one parameter, with its 95% interval if it has one.

    Parameters
    ----------
    parameter
        The parameter's path.
    index
        ``"S1"``, ``"ST"`` (Sobol), ``"mu_star"`` or ``"sigma"`` (Morris).
    estimate
        The index's estimate.
    low
        The low end of its 95% interval; ``None`` for sigma.
    high
        The high end of its 95% interval; ``None`` for sigma.
    """

    parameter: str
    index: IndexName
    estimate: float
    low: float | None
    high: float | None


@dataclass(frozen=True)
class ArmSensitivity:
    """One arm's indices for one metric, its noise, and whether it is flagged.

    Parameters
    ----------
    grid_point
        The arm's grid point.
    cells
        The arm's axis values, by column.
    status
        ``"defined"``, ``"undefined"`` or ``"constant"`` (module docstring).
    indices
        The indices of every parameter; none unless defined.
    noise_share
        The noise share, ``None`` when it is unknown.
    flagged
        Whether the noise share exceeds the threshold or is unknown.
    missing_points
        The sample points without a value in any replication.
    noise_variance
        The point-to-point noise variance of one point's mean, ``None`` when it is
        unknown.
    values
        The metric's values at the sample points, in sample order, by replication
        (missing ones left out).
    """

    grid_point: int
    cells: Mapping[str, object]
    status: Status
    indices: tuple[ParameterIndex, ...]
    noise_share: float | None
    flagged: bool
    missing_points: int
    noise_variance: float | None
    values: tuple[Mapping[int, float], ...]

    @property
    def means(self) -> tuple[float | None, ...]:
        """The replication means at the sample points (``None`` where none is present)."""
        return tuple(statistics.fmean(v.values()) if v else None for v in self.values)


@dataclass(frozen=True)
class SensitivityReport:
    """The sensitivity of one metric in every arm of a sampled experiment.

    Parameters
    ----------
    config
        The experiment's configuration.
    metric
        The metric's column.
    method
        ``"morris"`` or ``"saltelli"``.
    points
        The number of sample points.
    arms
        Each arm's sensitivity.
    noise_threshold
        The noise share above which an arm is flagged.
    resamples
        The bootstrap resamples behind each interval.
    provenance
        The table's provenance.
    """

    config: ExperimentConfig
    metric: str
    method: Literal["morris", "saltelli"]
    points: int
    arms: tuple[ArmSensitivity, ...]
    noise_threshold: float
    resamples: int
    provenance: TableProvenance = field(repr=False)

    @property
    def method_name(self) -> str:
        """The method as written in reports."""
        return "Sobol" if self.method == "saltelli" else "Morris"

    def evidence_line(self, day: date, config_path: str) -> str:
        """Return the report as a ``simulation`` evidence line.

        Parameters
        ----------
        day
            The date of the evidence.
        config_path
            The configuration's path, as the line cites it.

        Returns
        -------
        str
            The evidence line.
        """
        main = "ST" if self.method == "saltelli" else "mu_star"
        parts: list[str] = []
        for arm in self.arms:
            label = _label(arm.cells) or f"arm {arm.grid_point}"
            if arm.status != "defined":
                parts.append(f"{label}: {arm.status}")
                continue
            shown = ", ".join(
                f"{i.parameter} {i.estimate:.3g}"
                + ("" if i.low is None or i.high is None else f" [{i.low:.3g}, {i.high:.3g}]")
                for i in arm.indices
                if i.index == main
            )
            noise = "unknown" if arm.noise_share is None else f"{arm.noise_share:.2g}"
            flag = ", flagged" if arm.flagged else ""
            parts.append(f"{label}: {main} {shown}; noise share {noise}{flag}")
        return (
            f"{day.isoformat()} · simulation · sensitivity of {self.metric} "
            f"({self.method_name}, {self.points} points, {self.resamples} bootstrap "
            f"resamples): {'; '.join(parts)} "
            f"(`barnet run {config_path}`, R = {self.config.replications}, "
            f"seed {self.config.seed}, {self.provenance.describe()})"
        )


def _label(cells: Mapping[str, object]) -> str:
    return ", ".join(f"{path}={'infinity' if v is None else v}" for path, v in cells.items())


def indices(
    settings: SampleSettings,
    unit: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    *,
    seed: int,
    resamples: int = RESAMPLES,
) -> tuple[ParameterIndex, ...]:
    """Return the sensitivity indices of ``values`` at the sample's unit points.

    Parameters
    ----------
    settings
        The experiment's sample settings.
    unit
        The sample's unit-cube matrix, points x parameters, in sample order.
    values
        The quantity at each point.
    seed
        The bootstrap's seed.
    resamples
        The bootstrap resamples.

    Returns
    -------
    tuple of ParameterIndex
        The indices of every parameter.

    Raises
    ------
    AnalysisError
        If the sample is random (it has no indices).
    """
    problem = settings.problem()
    names = [p.path for p in settings.parameters]
    if settings.method == "saltelli":
        result = sobol.analyze(
            problem,
            values,
            calc_second_order=False,
            num_resamples=resamples,
            conf_level=LEVEL,
            seed=seed,
        )
        found: list[ParameterIndex] = []
        kinds: tuple[IndexName, IndexName] = ("S1", "ST")
        for kind in kinds:
            for name, estimate, half in zip(
                names, result[kind], result[f"{kind}_conf"], strict=True
            ):
                found.append(
                    ParameterIndex(
                        name, kind, float(estimate), float(estimate - half), float(estimate + half)
                    )
                )
        return tuple(found)
    if settings.method == "morris":
        result = morris.analyze(
            problem,
            unit,
            values,
            num_resamples=resamples,
            conf_level=LEVEL,
            num_levels=settings.levels,
            seed=seed,
        )
        stars = zip(names, result["mu_star"], result["mu_star_conf"], strict=True)
        found = [
            ParameterIndex(name, "mu_star", float(m), float(m - half), float(m + half))
            for name, m, half in stars
        ]
        found += [
            ParameterIndex(name, "sigma", float(s), None, None)
            for name, s in zip(names, result["sigma"], strict=True)
        ]
        return tuple(found)
    raise AnalysisError("a random sample has no sensitivity indices; use Morris or Saltelli")


def _split_halves(points: Sequence[Mapping[int, float]]) -> tuple[list[float], float] | None:
    """Return each point's even-half minus odd-half mean, and the scale to one mean.

    ``None`` if some point lacks a value in either half.
    """
    differences: list[float] = []
    scales: list[float] = []
    for values in points:
        a = [v for r, v in values.items() if r % 2 == 0]
        b = [v for r, v in values.items() if r % 2 == 1]
        if not a or not b:
            return None
        differences.append(statistics.fmean(a) - statistics.fmean(b))
        scales.append((1 / len(values)) / (1 / len(a) + 1 / len(b)))
    return differences, statistics.fmean(scales)


def noise_variance(points: Sequence[Mapping[int, float]]) -> float | None:
    """Return the point-to-point noise variance of one point's replication mean.

    Each point maps replications to the metric's values (missing ones left out).
    Replications split into even and odd halves, A and B; under common seeds a
    replication's market draw is shared by every point, so its offset cancels in
    A(x) - B(x). The variance of A(x) - B(x) across points, scaled from the halves'
    sizes to the full replication count, estimates the noise variance of a point's
    mean net of that shared offset: the noise that makes points differ from one
    another, which is what can move sensitivity indices. (The shared offset moves every
    point, and every bin mean, alike; it matters for a level's distance from 0, which
    the main effects' replication-based intervals carry.) ``None`` if some point lacks a
    value in either half.

    Raises
    ------
    ValueError
        With fewer than ``MIN_POINTS`` points.
    """
    if len(points) < MIN_POINTS:
        raise ValueError(f"a noise variance needs at least {MIN_POINTS} sample points")
    halves = _split_halves(points)
    if halves is None:
        return None
    differences, scale = halves
    return statistics.variance(differences) * scale


def noise_share(points: Sequence[Mapping[int, float]]) -> float | None:
    """Return the noise variance of the point means as a share of their variance.

    See :func:`noise_variance`; ``None`` where it is.

    Raises
    ------
    ValueError
        With fewer than ``MIN_POINTS`` points, or if the means do not vary across
        points (the share is then undefined: such an arm is constant).
    """
    noise = noise_variance(points)
    spread = statistics.variance([statistics.fmean(values.values()) for values in points])
    if spread == 0:
        raise ValueError("the means do not vary across points: the noise share is undefined")
    return None if noise is None else noise / spread


def _without_indices(
    grid_point: int,
    cells: Mapping[str, object],
    status: Status,
    points: Sequence[Mapping[int, float]],
) -> ArmSensitivity:
    """Return an arm without indices: undefined (missing points) or constant."""
    missing = sum(not values for values in points)
    return ArmSensitivity(
        grid_point=grid_point,
        cells=cells,
        status=status,
        indices=(),
        noise_share=None if status == "undefined" else 0.0,
        flagged=False,
        missing_points=missing,
        noise_variance=None if missing else noise_variance(points),
        values=tuple(MappingProxyType(dict(v)) for v in points),
    )


def sensitivity(
    experiment: StoredExperiment,
    metric: str,
    *,
    noise_threshold: float = NOISE_THRESHOLD,
    resamples: int = RESAMPLES,
    allow_mixed: bool = False,
) -> SensitivityReport:
    """Return the sensitivity of ``metric`` in every arm of a sampled ``experiment``.

    The unit-cube sample is the stored one (``StoredExperiment.sample``), so SALib
    analyzes exactly the matrix it drew. Each arm's bootstrap is seeded from the
    experiment seed's ``sensitivity/<metric>/<arm>`` stream.

    Parameters
    ----------
    experiment
        A stored experiment with a Morris or Saltelli sample.
    metric
        The metric's column.
    noise_threshold
        The noise share above which an arm is flagged.
    resamples
        The bootstrap resamples behind each interval.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    SensitivityReport
        Every arm's indices, noise share and flag.

    Raises
    ------
    AnalysisError
        If the experiment has no Morris or Saltelli sample, ``metric`` is not one of its
        columns, an arm lacks a run at some sample point and replication, or as
        :func:`table_provenance`.
    """
    config = experiment.config
    settings = config.sample
    if settings is None or settings.method == "random":
        raise AnalysisError(
            f"experiment {config.name!r} has no sensitivity indices: it needs a Morris or "
            "Saltelli sample"
        )
    if metric not in columns_of(config.metrics):
        raise AnalysisError(f"{metric!r} is not a column of experiment {config.name!r}")
    provenance = table_provenance(experiment.table, allow_mixed=allow_mixed)
    unit_columns = [f"u.{p.path}" for p in settings.parameters]
    stored = experiment.sample.sort_values("sample_point")
    unit = stored[unit_columns].to_numpy(dtype=np.float64)
    points = len(stored)
    replications = config.replications
    arms_table = arm_rows(experiment.table)
    axes = [a.path for a in config.axis_list]
    arms: list[ArmSensitivity] = []
    method: Literal["morris", "saltelli"] = settings.method
    for grid_point, rows in arms_table.groupby("grid_point", sort=True):
        first = rows.iloc[0]
        cells: Mapping[str, object] = MappingProxyType(
            {path: None if pd.isna(first[path]) else first[path] for path in axes}
        )
        if len(rows) != points * replications:
            raise AnalysisError(
                f"arm {grid_point} has {len(rows)} runs, not {points} points x {replications}"
            )
        found_points: list[dict[int, float]] = []
        missing = 0
        for _, at_point in rows.groupby("sample_point", sort=True):
            values = {
                int(r): float(v)
                for r, v in zip(at_point["replication"], at_point[metric], strict=True)
                if not pd.isna(v)
            }
            missing += not values
            found_points.append(values)
        index = int(grid_point)  # pyright: ignore[reportArgumentType]  reason: grid points are ints
        if missing:
            arms.append(_without_indices(index, cells, "undefined", found_points))
            continue
        means = [statistics.fmean(values.values()) for values in found_points]
        if max(means) - min(means) <= tie_tolerance(*means):
            arms.append(_without_indices(index, cells, "constant", found_points))
            continue
        seed = int(stream(config.seed, f"sensitivity/{metric}/{index}").integers(2**31))
        found = indices(settings, unit, np.array(means), seed=seed, resamples=resamples)
        share = noise_share(found_points)
        flagged = share is None or share > noise_threshold
        arms.append(
            ArmSensitivity(
                grid_point=index,
                cells=cells,
                status="defined",
                indices=found,
                noise_share=share,
                flagged=flagged,
                missing_points=0,
                noise_variance=noise_variance(found_points),
                values=tuple(MappingProxyType(v) for v in found_points),
            )
        )
    return SensitivityReport(
        config, metric, method, points, tuple(arms), noise_threshold, resamples, provenance
    )
