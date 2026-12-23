"""Per-market claims: a claim checked on every market of an experiment, as evidence.

A **market instance** is the rows of one replication with the same values of every
non-population axis: under common pairing they play one market. A **sweep** is the arm
rows of a market instance that differ only in one swept axis (say ``population.depth``),
ordered along it; the other population axes are held fixed. A **per-market claim** is a
function from a sweep to a ``Verdict`` (``barnet.conjectures``), or to ``Undefined`` when
the claim does not apply (a variance without trades). Reports keep every counterexample
with the run seed that rebuilds its market, and format themselves as ``simulation``
evidence for a project's conjecture register.
"""

import math
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from barnet.analysis.provenance import (
    AnalysisError,
    TableProvenance,
    refuse_sampled,
    table_provenance,
)
from barnet.conjectures import Verdict
from barnet.experiments import ExperimentConfig, StoredExperiment


@dataclass(frozen=True)
class Undefined:
    """A claim that does not apply to a sweep, and why.

    Parameters
    ----------
    reason
        Why the claim does not apply.
    """

    reason: str


@dataclass(frozen=True)
class MarketSweep:
    """The arm rows of one market instance along the swept axis, in order.

    Parameters
    ----------
    replication
        The replication.
    run_seed
        The seed that rebuilds the market, with the market axes in ``fixed``.
    fixed
        The values of every other axis.
    rows
        The arm rows, in order along the swept axis.
    """

    replication: int
    run_seed: int
    fixed: Mapping[str, Any]
    rows: pd.DataFrame


type Claim = Callable[[MarketSweep], Verdict | Undefined]

#: Distinct counterexample seeds listed in an evidence line; with the market axes of
#: each, every counterexample is in `barnet analyze --all-counterexamples`.
EVIDENCE_SEEDS = 5


@dataclass(frozen=True)
class SweepCounterexample:
    """A sweep on which a claim failed.

    Parameters
    ----------
    replication
        The sweep's replication.
    run_seed
        Its run seed.
    fixed
        The values of every other axis.
    verdict
        The claim's verdict.
    """

    replication: int
    run_seed: int
    fixed: Mapping[str, Any]
    verdict: Verdict


@dataclass(frozen=True)
class ClaimReport:
    """A claim checked on every sweep of an experiment.

    Parameters
    ----------
    conjecture
        The conjecture's ID in the register.
    description
        What the claim states.
    config
        The experiment's configuration.
    checked
        The sweeps checked.
    excluded
        The sweeps excluded, by reason.
    comparisons
        The comparisons made.
    counterexamples
        The sweeps on which the claim failed.
    worst
        The worst measure, or ``None`` if no sweep measured one.
    provenance
        The table's provenance.
    """

    conjecture: str
    description: str
    config: ExperimentConfig
    checked: int
    excluded: Mapping[str, int]
    comparisons: int
    counterexamples: tuple[SweepCounterexample, ...]
    worst: float | None
    provenance: TableProvenance = field(repr=False)

    def evidence_line(self, day: date, config_path: str) -> str:
        """Return the report as a ``simulation`` evidence line.

        Parameters
        ----------
        day
            The date of the evidence.
        config_path
            The committed experiment configuration file.

        Returns
        -------
        str
            The evidence line.
        """
        parts = [f"{self.checked} market sweeps"]
        if self.excluded:
            reasons = "; ".join(f"{count} {reason}" for reason, count in self.excluded.items())
            parts.append(f"{sum(self.excluded.values())} excluded ({reasons})")
        if self.comparisons:
            parts.append(f"{self.comparisons} comparisons")
        failures = len(self.counterexamples)
        distinct = list(dict.fromkeys(c.run_seed for c in self.counterexamples))
        seeds = ", ".join(str(seed) for seed in distinct[:EVIDENCE_SEEDS])
        if len(distinct) > EVIDENCE_SEEDS:
            seeds += (
                f", and {len(distinct) - EVIDENCE_SEEDS} more "
                "(`barnet analyze --all-counterexamples`)"
            )
        plural = "" if failures == 1 else "s"
        parts.append(
            f"{failures} counterexample{plural}"
            + (f" (run seed{plural} {seeds})" if failures else "")
        )
        if self.worst is not None:
            parts.append(f"worst measure {self.worst:.3g}")
        return (
            f"{day.isoformat()} · simulation · {self.description}: {', '.join(parts)} "
            f"(`barnet run {config_path}`, R = {self.config.replications}, "
            f"seed {self.config.seed}, {self.provenance.describe()})"
        )


def arm_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of a results table that are not reference runs."""
    return table[~table["reference"].astype(bool)]


def _is_missing(value: object) -> bool:
    """Return whether an axis value is missing: ``None``, ``pd.NA`` or NaN (depth infinity)."""
    return value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value))


def axis_value(value: object) -> object:
    """Return a grouped axis value as configured: missing (depth infinity) as ``None``.

    ``groupby(..., dropna=False)`` returns the infinite depth of an ``Int64`` column as a
    missing value (``pd.NA``) and numbers as NumPy scalars; this restores ``None`` and
    Python numbers, so reports and rebuilt markets read the value as configured.

    Parameters
    ----------
    value
        A value of an axis, as a group key.

    Returns
    -------
    object
        ``None`` for a missing value, a Python scalar for a NumPy one, else the value.
    """
    if _is_missing(value):
        return None
    # A module test, not isinstance(value, np.generic): that narrows value to
    # np.generic[Unknown], which pyright strict refuses.
    item = getattr(value, "item", None)
    if callable(item) and type(value).__module__ == "numpy":
        return item()
    return value


def order_key(value: object) -> tuple[bool, float]:
    """Sort key along a numeric axis: missing values (depth infinity) after every other.

    Parameters
    ----------
    value
        A value of the axis.

    Returns
    -------
    tuple of (bool, float)
        The sort key.

    Raises
    ------
    AnalysisError
        If the value is neither missing nor a number.
    """
    if _is_missing(value):
        return (True, 0.0)
    if not isinstance(value, int | float):
        raise AnalysisError(f"cannot order axis value {value!r}")
    return (False, float(value))


def sweeps(experiment: StoredExperiment, swept: str) -> list[MarketSweep]:
    """Return the sweeps of ``experiment`` along the axis ``swept``, in table order.

    A numeric axis is ordered ascending with missing values (depth infinity) last; any
    other keeps the grid's order.

    Parameters
    ----------
    experiment
        A stored experiment.
    swept
        The swept axis's path.

    Returns
    -------
    list of MarketSweep
        The sweeps.

    Raises
    ------
    AnalysisError
        If ``swept`` is not an axis of the experiment, the experiment is sampled, or it
        pairs seeds independently (its grid points then play different markets).
    """
    config = experiment.config
    refuse_sampled(config, "a market sweep")
    paths = [axis.path for axis in config.axis_list]
    if swept not in paths:
        raise AnalysisError(f"{swept!r} is not an axis of experiment {config.name!r}")
    if config.pairing != "common":
        raise AnalysisError("per-market claims need common pairing: one market per replication")
    arms = arm_rows(experiment.table)
    keys = ["replication", *(path for path in paths if path != swept)]
    found: list[MarketSweep] = []
    for key, rows in arms.groupby(keys, sort=False, dropna=False):
        values: tuple[Hashable, ...] = key
        ordered = rows
        if pd.api.types.is_numeric_dtype(rows[swept]):
            column = rows[swept].tolist()
            ordered = rows.iloc[sorted(range(len(rows)), key=lambda i: order_key(column[i]))]
        fixed = {k: axis_value(v) for k, v in zip(keys[1:], values[1:], strict=True)}
        seed = int(ordered["run_seed"].iloc[0])
        found.append(MarketSweep(int(values[0]), seed, fixed, ordered.reset_index(drop=True)))  # pyright: ignore[reportArgumentType]  reason: replication values are ints
    return found


def check_sweeps(
    experiment: StoredExperiment,
    claim: Claim,
    *,
    conjecture: str,
    description: str,
    swept: str = "population.depth",
    allow_mixed: bool = False,
) -> ClaimReport:
    """Check ``claim`` on every sweep of ``experiment`` along ``swept`` and report.

    Parameters
    ----------
    experiment
        A stored experiment.
    claim
        The claim to check on each sweep.
    conjecture
        The conjecture's ID in the register.
    description
        What the claim states.
    swept
        The swept axis's path.
    allow_mixed
        Whether rows may come from several code fingerprints or a dirty tree.

    Returns
    -------
    ClaimReport
        The counts, counterexamples and worst measure.

    Raises
    ------
    AnalysisError
        As :func:`sweeps`, and as :func:`table_provenance` for mixed or dirty rows.
    """
    refuse_sampled(experiment.config, "a per-market claim")
    provenance = table_provenance(experiment.table, allow_mixed=allow_mixed)
    excluded: dict[str, int] = {}
    failures: list[SweepCounterexample] = []
    measures: list[float] = []
    checked = comparisons = 0
    for sweep in sweeps(experiment, swept):
        verdict = claim(sweep)
        if isinstance(verdict, Undefined):
            excluded[verdict.reason] = excluded.get(verdict.reason, 0) + 1
            continue
        checked += 1
        comparisons += verdict.comparisons
        if verdict.measure is not None:
            measures.append(verdict.measure)
        if not verdict.holds:
            failures.append(
                SweepCounterexample(sweep.replication, sweep.run_seed, sweep.fixed, verdict)
            )
    return ClaimReport(
        conjecture,
        description,
        experiment.config,
        checked,
        excluded,
        comparisons,
        tuple(failures),
        max(measures) if measures else None,
        provenance,
    )
