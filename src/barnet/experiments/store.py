"""The experiment store: configurations, results tables and the run cache.

An experiment named ``name`` lives in ``<store>/<name>/``: its configuration
(``config.json``), its results table (``results.parquet``), its cross-check table
(``cross_checks.parquet``), simulated runs' intervals and time paths
(``simulation_intervals.parquet``, ``time_paths.parquet``), a sampled experiment's sample
(``sample.parquet``: unit coordinates and values per sample point), with an ``agents`` block
its agent table (``agents.parquet``) and, if its runs are simulated, the agents'
intervals (``agent_intervals.parquet``), and its run cache (``runs/``,
one JSON record per finished run, named by run id). A record is written as soon as its
run finishes, atomically, so an interrupted experiment loses only the runs in flight.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from barnet.experiments.config import ExperimentConfig

CONFIG = "config.json"
RESULTS = "results.parquet"
CROSS_CHECKS = "cross_checks.parquet"
INTERVALS = "simulation_intervals.parquet"
PATHS = "time_paths.parquet"
SAMPLE = "sample.parquet"
AGENTS = "agents.parquet"
AGENT_INTERVALS = "agent_intervals.parquet"
#: The agent intervals' columns: one row per simulated run, agent and smooth column.
AGENT_INTERVAL_COLUMNS = (
    "run_id",
    "agent",
    "column",
    "estimate",
    "low",
    "high",
    "half_width",
    "standard_error",
    "batches",
    "effective_batches",
    "rhat",
)
RUNS = "runs"
#: The results column added with sampled experiments (a sampled run's sample point).
SAMPLE_POINT = "sample_point"


class RunCache:
    """The finished runs of one experiment, by run id."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory / RUNS

    def get(self, run_id: str) -> dict[str, Any] | None:
        """Return the record of run ``run_id``, or ``None`` if it has not finished."""
        path = self._directory / f"{run_id}.json"
        if not path.exists():
            return None
        record: dict[str, Any] = json.loads(path.read_text())
        return record

    def put(self, run_id: str, record: dict[str, Any]) -> None:
        """Store the record of run ``run_id`` (atomically: written, then renamed)."""
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{run_id}.json"
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(record, sort_keys=True))
        partial.replace(path)


class TableReplacementError(RuntimeError):
    """A run would replace a stored results table that it changes, without ``replace``."""


@dataclass(frozen=True)
class Replacement:
    """A stored results table that a run replaced.

    Parameters
    ----------
    runs
        The number of runs it held, or ``None`` if it could not be read.
    """

    runs: int | None


_OPTIONS = (
    "to replace it, pass --replace (replace=True); to keep it, give the configuration "
    "a new name; to restore a replaced table, see the guide 'Replace and restore a stored "
    "experiment' in barnet's documentation"
)


def check_replacement(
    directory: Path,
    config: ExperimentConfig,
    run_ids: Sequence[str],
    fingerprint: str,
    *,
    computing: int,
    replace: bool,
) -> Replacement | None:
    """Check that writing ``run_ids`` to ``directory`` replaces no table it changes.

    A stored results table changes if its run ids, as a set, differ from ``run_ids``
    (``computing`` of which are not cached yet). A table that cannot be read, or lacks
    the ``run_id`` or ``code_fingerprint`` column, counts as changed. Returns ``None``
    if no stored table would change, else (with ``replace``) the table replaced.

    Raises
    ------
    TableReplacementError
        If a stored table would change and ``replace`` is false. Its message gives the
        counts, whether the code or the configuration changed, and the options.
    """
    path = directory / RESULTS
    if not path.exists():
        return None
    try:
        stored = pd.read_parquet(path, columns=["run_id", "code_fingerprint"])
    except (OSError, ValueError) as error:
        if replace:
            return Replacement(runs=None)
        raise TableReplacementError(
            f"the stored results table of {config.name!r} cannot be read ({error}), so it "
            f"cannot be compared with this run; {_OPTIONS}"
        ) from error
    if set(stored["run_id"]) == set(run_ids):
        return None
    if replace:
        return Replacement(runs=len(stored))
    dropped = len(set(stored["run_id"]) - set(run_ids))
    fingerprints = {str(value) for value in stored["code_fingerprint"]}
    raise TableReplacementError(
        f"this run would replace the stored experiment {config.name!r}: {dropped} of its "
        f"{len(stored)} stored runs are not in this run, and {computing} runs would be "
        f"computed ({_reasons(directory, config, fingerprints, fingerprint)}). Evidence "
        f"citing it would no longer match; {_OPTIONS}"
    )


def _reasons(directory: Path, config: ExperimentConfig, stored: set[str], fingerprint: str) -> str:
    """Say whether the code (``stored`` fingerprints) and the configuration changed."""
    reasons: list[str] = []
    if stored != {fingerprint}:
        reasons.append("code changed: the stored code fingerprints are not today's")
    try:
        same = read_config(directory) == config
    except (OSError, ValueError):
        same = False
    if not same:
        reasons.append(
            "configuration changed: the stored configuration differs from this one "
            "or cannot be read"
        )
    if not reasons:
        return "neither the code nor the configuration changed; the run ids differ otherwise"
    return "; ".join(reasons)


def read_config(directory: Path) -> ExperimentConfig:
    """Return the configuration stored in an experiment's ``directory``.

    Raises
    ------
    OSError
        If it cannot be read.
    ValueError
        If it is not a valid configuration (a pydantic ``ValidationError``).
    """
    return ExperimentConfig.model_validate_json((directory / CONFIG).read_text())


def write_results(
    directory: Path,
    config: ExperimentConfig,
    table: pd.DataFrame,
    cross_checks: pd.DataFrame,
    intervals: pd.DataFrame,
    paths: pd.DataFrame,
    sample: pd.DataFrame,
    agents: pd.DataFrame | None = None,
    agent_intervals: pd.DataFrame | None = None,
) -> None:
    """Write an experiment's configuration and tables.

    The tables are the results, the cross-checks, simulated runs' intervals and time
    paths, the sample and, if given, the agent table and the agents' intervals. A table
    not given is removed if stored (from a replaced configuration that had one).
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CONFIG).write_text(config.model_dump_json(indent=2))
    table.to_parquet(directory / RESULTS, index=False)
    cross_checks.to_parquet(directory / CROSS_CHECKS, index=False)
    intervals.to_parquet(directory / INTERVALS, index=False)
    paths.to_parquet(directory / PATHS, index=False)
    sample.to_parquet(directory / SAMPLE, index=False)
    for name, optional in ((AGENTS, agents), (AGENT_INTERVALS, agent_intervals)):
        if optional is None:
            (directory / name).unlink(missing_ok=True)
        else:
            optional.to_parquet(directory / name, index=False)


@dataclass(frozen=True)
class StoredExperiment:
    """A stored experiment: its configuration and tables.

    Parameters
    ----------
    config
        The experiment's configuration.
    table
        The results table.
    cross_checks
        The cross-check comparisons.
    intervals
        Simulated runs' intervals; empty without simulated runs (and for stores written
        before simulated runs).
    paths
        Simulated runs' time paths; empty as ``intervals``.
    sample
        The sample points; empty without a sample.
    agents
        The agent table; empty without an ``agents`` block.
    agent_intervals
        Simulated runs' per-agent intervals (:data:`AGENT_INTERVAL_COLUMNS`); empty
        without an ``agents`` block or without simulated runs.
    """

    config: ExperimentConfig
    table: pd.DataFrame
    cross_checks: pd.DataFrame
    intervals: pd.DataFrame = field(default_factory=pd.DataFrame)
    paths: pd.DataFrame = field(default_factory=pd.DataFrame)
    sample: pd.DataFrame = field(default_factory=pd.DataFrame)
    agents: pd.DataFrame = field(default_factory=pd.DataFrame)
    agent_intervals: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_results(store: Path, name: str) -> StoredExperiment:
    """Read the experiment ``name`` back from ``store`` without running anything.

    A results table written before sampled experiments gets an empty ``sample_point`` column.

    Parameters
    ----------
    store
        The store directory.
    name
        The experiment's name.

    Returns
    -------
    StoredExperiment
        The configuration and tables.

    Raises
    ------
    FileNotFoundError
        If ``store`` holds no results of that experiment.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from barnet import talamas_w
    >>> tmp = tempfile.TemporaryDirectory()
    >>> store = Path(tmp.name) / "experiments"
    >>> from barnet.experiments import ExperimentConfig, run_experiment
    >>> config = ExperimentConfig.model_validate({
    ...     "name": "w",
    ...     "base": {
    ...         "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...         "population": {"kind": "local_talamas", "depth": 1},
    ...     },
    ...     "seed": 1,
    ...     "metrics": [{"kind": "rates"}],
    ... })
    >>> results = run_experiment(config, store)
    >>> from barnet.experiments import load_results
    >>> stored = load_results(store, "w")
    >>> stored.config == config, len(stored.table)
    (True, 2)
    >>> tmp.cleanup()
    """
    directory = store / name
    if not (directory / RESULTS).exists():
        raise FileNotFoundError(f"no experiment {name!r} in {store}")
    config = read_config(directory)

    def optional(name: str) -> pd.DataFrame:
        path = directory / name
        return pd.read_parquet(path) if path.exists() else pd.DataFrame()

    table = pd.read_parquet(directory / RESULTS)
    if SAMPLE_POINT not in table.columns:
        table[SAMPLE_POINT] = pd.Series(pd.NA, index=table.index, dtype="Int64")
    return StoredExperiment(
        config,
        table,
        pd.read_parquet(directory / CROSS_CHECKS),
        optional(INTERVALS),
        optional(PATHS),
        optional(SAMPLE),
        optional(AGENTS),
        optional(AGENT_INTERVALS),
    )
