"""The collapse test, and the comparison of float runs with their exact twins.

**Collapse.** The test asks whether a metric depends on (k, δ, n) only through a single
scale, x = k(1 - δ)n. An experiment designed in **iso-x groups**, several (k, δ, n)
combinations sharing x, tests that formally: within a group, every pair of combinations
is compared by a paired t over replications (the independent units), and Holm's
step-down procedure controls the family-wise error over all contrasts. Collapse is
supported where no contrast is rejected *and* the within-group differences are small
against the variation across x; a test without power is not evidence of collapse.

**Arithmetic.** Larger markets run in floats; a small exact twin of an experiment
(same seed, so the same run seeds) is compared with it run by run. Differences beyond
rounding flag choices that floats and fractions resolved differently at near-ties.
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType

import pandas as pd
from scipy.stats import t as student_t

from barnet.analysis.claims import arm_rows
from barnet.analysis.provenance import (
    AnalysisError,
    TableProvenance,
    check_seeds,
    match_keys,
    refuse_sampled,
    table_provenance,
    twin_design,
)
from barnet.analysis.summaries import MIN_UNITS, Interval, t_interval
from barnet.experiments import ExperimentConfig, StoredExperiment
from barnet.metric_columns import columns_of
from barnet.rounding import tie_tolerance

#: x is rounded to this many decimals before grouping, so that combinations with equal
#: exact x (computed in floats, which can differ in the last bits) share a group.
X_DIGITS = 9
#: Family-wise error level of the Holm procedure.
FAMILY_LEVEL = 0.05
#: A float and an exact evaluation of one run share no arithmetic, so their metrics
#: differ by rounding (about 1e-13 relative; ``barnet.rounding``) unless a
#: near-tie resolves differently, which moves a price by the type scale (relative
#: differences of 1e-3 and up). 1e-9 relative separates the two regimes with orders of
#: magnitude to spare on either side.
ARITHMETIC_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Combination:
    """A (k, δ, n) combination, with x = k(1 - δ)n and e^(-x).

    Parameters
    ----------
    k
        The depth.
    delta
        The discount factor.
    n
        The number of agents.
    """

    k: int
    delta: float
    n: int

    @property
    def x(self) -> float:
        """The scaled depth x = k(1 - δ)n, rounded to ``X_DIGITS`` for grouping."""
        return round(self.k * (1 - self.delta) * self.n, X_DIGITS)

    @property
    def exp_minus_x(self) -> float:
        """The value e^(-x), the approximation of chi^k behind the scale x."""
        return math.exp(-self.x)


@dataclass(frozen=True)
class CollapseContrast:
    """Two combinations of one iso-x group: the paired difference and Holm's decision.

    Parameters
    ----------
    x
        The group's x.
    first
        One combination.
    second
        The other.
    difference
        The paired difference, first minus second, with its interval.
    p_value
        The paired t test's p-value.
    rejected
        Whether Holm's procedure rejects equality.
    """

    x: float
    first: Combination
    second: Combination
    difference: Interval
    p_value: float
    rejected: bool


@dataclass(frozen=True)
class CollapseReport:
    """The collapse test of one metric.

    Parameters
    ----------
    metric
        The metric's column.
    config
        The experiment's configuration.
    means
        Each combination's mean.
    contrasts
        The contrasts within iso-x groups.
    provenance
        The table's provenance.
    """

    metric: str
    config: ExperimentConfig
    means: pd.DataFrame
    contrasts: tuple[CollapseContrast, ...]
    provenance: TableProvenance = field(repr=False)

    @property
    def rejected(self) -> int:
        """The number of contrasts Holm's procedure rejects."""
        return sum(c.rejected for c in self.contrasts)

    @property
    def largest_within(self) -> float | None:
        """The largest absolute mean difference within an iso-x group (None without contrasts)."""
        return max((abs(c.difference.estimate) for c in self.contrasts), default=None)

    def evidence_line(self, day: date, config_path: str, description: str) -> str:
        """Return the test as a ``simulation`` evidence line.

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
        groups = self.means["x"].nunique() if not self.means.empty else 0
        within = "none" if self.largest_within is None else f"{self.largest_within:.3g}"
        across = "none" if self.across_range is None else f"{self.across_range:.3g}"
        return (
            f"{day.isoformat()} · simulation · {description}: {groups} "
            f"value{'' if groups == 1 else 's'} of x, "
            f"{len(self.contrasts)} within-group contrasts, {self.rejected} rejected by Holm "
            f"at family-wise {FAMILY_LEVEL} (family: this metric's contrasts); "
            f"largest within-group |difference| {within}, "
            f"range of group means across x {across} (`barnet run {config_path}`, "
            f"R = {self.config.replications}, seed {self.config.seed}, "
            f"{self.provenance.describe()})"
        )

    @property
    def across_range(self) -> float | None:
        """The range across x of the iso-x groups' mean values (None with no group)."""
        groups = self.means.groupby("x")["mean"].mean()
        return None if groups.empty else float(groups.max() - groups.min())


def holm(p_values: Sequence[float], level: float = FAMILY_LEVEL) -> list[bool]:
    """Return Holm's step-down decisions (True: rejected) at family-wise ``level``.

    Parameters
    ----------
    p_values
        The family's p-values.
    level
        The family-wise level.

    Returns
    -------
    list of bool
        Each hypothesis's decision, in input order: the i-th smallest p-value (from 1)
        is rejected while p_(i) <= level / (m - i + 1), and the first that is not stops
        the procedure (Holm 1979, Scand. J. Statist. 6).
    """
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    decisions = [False] * len(p_values)
    for rank, index in enumerate(order):
        if p_values[index] > level / (len(p_values) - rank):
            break
        decisions[index] = True
    return decisions


def paired_p_value(differences: Sequence[float]) -> float:
    """Return the two-sided paired t test's p-value for a mean difference of zero.

    Without variation the p-value is 1 for a zero mean and 0 otherwise.

    Parameters
    ----------
    differences
        The paired differences.

    Returns
    -------
    float
        The p-value.

    Raises
    ------
    ValueError
        With fewer than two differences, which leave no degrees of freedom.
    """
    n = len(differences)
    if n < MIN_UNITS:
        raise ValueError(f"a paired t test needs at least {MIN_UNITS} differences, got {n}")
    mean = math.fsum(differences) / n
    sd = statistics.stdev(differences) if n > 1 else 0.0
    if sd == 0:
        return 1.0 if mean == 0 else 0.0
    statistic = mean / (sd / math.sqrt(n))
    return float(2 * student_t.sf(abs(statistic), n - 1))


def collapse_test(
    experiment: StoredExperiment, metric: str, *, allow_mixed: bool = False
) -> CollapseReport:
    """Test whether ``metric`` depends on (k, δ, n) only through x = k(1 - δ)n.

    Combinations come from the rows' depth, ``delta`` and ``n`` (market descriptor
    columns); depth infinity has no x and is excluded. Each combination must identify one
    grid point per replication.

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
    CollapseReport
        The contrasts within iso-x groups.

    Raises
    ------
    AnalysisError
        If a needed column is missing (the market descriptors are a metric), a
        combination repeats within a replication, or as :func:`table_provenance`.
    """
    refuse_sampled(experiment.config, "the collapse test")
    provenance = table_provenance(experiment.table, allow_mixed=allow_mixed)
    for column in ("population.depth", "delta", "n", "chi", metric):
        if column not in experiment.table.columns:
            raise AnalysisError(f"the collapse test needs the column {column!r}")
    arms = arm_rows(experiment.table)
    arms = arms[arms["population.depth"].notna()]
    values: dict[Combination, dict[int, float]] = {}
    chi: dict[Combination, float] = {}
    for depth, delta, n, weight, replication, value in zip(
        arms["population.depth"].tolist(),
        arms["delta"].tolist(),
        arms["n"].tolist(),
        arms["chi"].tolist(),
        arms["replication"].tolist(),
        arms[metric].tolist(),
        strict=True,
    ):
        k = int(depth)
        combination = Combination(k, float(delta), int(n))
        chi.setdefault(combination, float(weight) ** k)
        by_replication = values.setdefault(combination, {})
        if int(replication) in by_replication:
            raise AnalysisError(
                f"(k, delta, n) = ({k}, {delta}, {n}) repeats within replication {replication}"
            )
        by_replication[int(replication)] = float(value)
    rows: list[dict[str, object]] = []
    for combination, by_replication in values.items():
        observed = [v for v in by_replication.values() if not math.isnan(v)]
        if not observed:
            continue
        mean = t_interval(observed)
        rows.append(
            {
                "x": combination.x,
                "k": combination.k,
                "delta": combination.delta,
                "n": combination.n,
                "chi^k": chi[combination],
                "exp(-x)": combination.exp_minus_x,
                "mean": mean.estimate,
                "low": mean.low,
                "high": mean.high,
                "R": mean.units,
            }
        )
    means = pd.DataFrame(rows).sort_values(["x", "k", "n"], ignore_index=True)
    pending: list[tuple[float, Combination, Combination, Interval, float]] = []
    groups: dict[float, list[Combination]] = {}
    for combination in values:
        groups.setdefault(combination.x, []).append(combination)
    for x, members in sorted(groups.items()):
        ordered = sorted(members, key=lambda c: (c.k, c.n, c.delta))
        for i, first in enumerate(ordered):
            for second in ordered[i + 1 :]:
                a, b = values[first], values[second]
                differences = [a[r] - b[r] for r in a if r in b and not math.isnan(a[r] - b[r])]
                if len(differences) < MIN_UNITS:
                    continue  # no test without two replications; not in Holm's family
                interval = t_interval(differences, "paired t")
                # Values equal up to float rounding are a tie, not an effect.
                observed = [v for v in (*a.values(), *b.values()) if not math.isnan(v)]
                tie = all(abs(d) <= tie_tolerance(*observed) for d in differences)
                p_value = 1.0 if tie else paired_p_value(differences)
                pending.append((x, first, second, interval, p_value))
    decisions = holm([p for *_, p in pending])
    contrasts = tuple(
        CollapseContrast(x, first, second, interval, p, rejected)
        for (x, first, second, interval, p), rejected in zip(pending, decisions, strict=True)
    )
    return CollapseReport(metric, experiment.config, means, contrasts, provenance)


@dataclass(frozen=True)
class FlaggedValue:
    """A metric value on which a float run and its exact twin disagree.

    Parameters
    ----------
    grid_point
        The run's grid point (``None`` for a reference run).
    replication
        The run's replication.
    reference
        Whether the run is a reference run.
    column
        The metric's column.
    difference
        The float value minus the exact one.
    """

    grid_point: int | None
    replication: int
    reference: bool
    column: str
    difference: float


@dataclass(frozen=True)
class ArithmeticComparison:
    """Float runs against their exact twins: compared runs, largest gaps and flags.

    Parameters
    ----------
    compared
        The runs compared.
    largest
        The largest absolute difference per column.
    flagged
        The values beyond the tolerance.
    """

    compared: int
    largest: Mapping[str, float]
    flagged: tuple[FlaggedValue, ...]


def compare_arithmetic(
    floats: StoredExperiment, exact: StoredExperiment, tolerance: float = ARITHMETIC_TOLERANCE
) -> ArithmeticComparison:
    """Compare a float experiment with its exact twin, run by run.

    Runs match on (grid point, replication, reference, axis values). The twin may have fewer
    replications; otherwise the configurations must agree except in name, replications
    and the base run's arithmetic. ``flagged`` lists every value where
    ``abs(float - exact) > tolerance * max(1, abs(exact))``.

    Parameters
    ----------
    floats
        The float experiment.
    exact
        Its exact twin.
    tolerance
        The relative tolerance.

    Returns
    -------
    ArithmeticComparison
        The runs compared, the largest gaps and the flagged values.

    Raises
    ------
    AnalysisError
        If the designs differ, or the experiments' arithmetics are not float and exact.
    """
    if (floats.config.base.arithmetic, exact.config.base.arithmetic) != ("float", "exact"):
        raise AnalysisError("compare a float experiment with an exact one")

    if twin_design(floats.config) != twin_design(exact.config):
        raise AnalysisError("the two experiments differ in more than arithmetic")
    # Reference runs have no grid point; their axis values (market axes) tell them apart.
    keys = [*match_keys(floats.config), "reference"]
    for side in (floats, exact):
        if side.table.duplicated(subset=keys).any():
            raise AnalysisError(f"runs of {side.config.name!r} are not unique by {keys}")
    check_seeds(floats.table, exact.table, keys)
    columns = list(columns_of(floats.config.metrics))
    merged = floats.table[keys + columns].merge(
        exact.table[keys + columns], on=keys, suffixes=("_float", "_exact")
    )
    largest: dict[str, float] = {}
    flagged: list[FlaggedValue] = []
    for column in columns:
        # Booleans (``k_correct``) and counts compare as numbers too.
        a = merged[f"{column}_float"].astype(float)
        b = merged[f"{column}_exact"].astype(float)
        gap = (a - b).abs()
        both_missing = a.isna() & b.isna()
        one_missing = a.isna() ^ b.isna()
        gap = gap.where(~both_missing, 0.0).where(~one_missing, math.inf)
        largest[column] = float(gap.max()) if len(gap) else 0.0
        limit = tolerance * b.abs().clip(lower=1.0).fillna(1.0)
        outside: pd.Series[bool] = gap > limit
        beyond: pd.DataFrame = merged.loc[outside]
        for point, replication, reference, difference in zip(
            beyond["grid_point"].tolist(),
            beyond["replication"].tolist(),
            beyond["reference"].tolist(),
            gap.loc[outside].tolist(),
            strict=True,
        ):
            cell = None if pd.isna(point) else int(point)
            flagged.append(
                FlaggedValue(cell, int(replication), bool(reference), column, float(difference))
            )
    return ArithmeticComparison(len(merged), MappingProxyType(largest), tuple(flagged))
