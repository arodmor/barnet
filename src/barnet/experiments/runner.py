"""Running experiments: run seeds, reference runs, exact evaluation and the results table.

Each grid point is run once per replication. Under ``common`` pairing replication r's run
seed depends only on the experiment seed and r, so every grid point of a replication
plays the same market draws (common random numbers); under ``independent`` pairing it
also depends on the grid point's run configuration (without its arithmetic, so exact
and float twins of a design play the same draws). Each run's **reference run** plays
the experiment's reference population on the run's market configuration, arithmetic and
seed; one reference run serves every run that shares those.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from barnet.agent_table import AGENT_COLUMNS, AgentTableConfig, PlayedRun, play
from barnet.experiments import provenance
from barnet.experiments.config import Assignment, ExperimentConfig, GridPoint
from barnet.experiments.cross_checks import FALSE_FAILURE, Comparison, check_against_simulation
from barnet.experiments.simulation import SimulationSettings, simulate_run
from barnet.experiments.store import (
    AGENT_INTERVAL_COLUMNS,
    SAMPLE_POINT,
    Replacement,
    RunCache,
    check_replacement,
    write_results,
)
from barnet.metric_columns import Metric, Value, columns_of
from barnet.metrics import Outcome
from barnet.network_measures import measure_agents
from barnet.rng import stream
from barnet.run_config import RunConfig

CROSS_CHECK = "cross_check"
INTERVALS = "intervals"
PATHS = "paths"
AGENT_ROWS = "agent_rows"
AGENT_INTERVAL_ROWS = "agent_intervals"
INTERVAL_COLUMNS = (
    "run_id",
    "metric",
    "estimate",
    "low",
    "high",
    "half_width",
    "batches",
    "effective_batches",
    "rhat",
)

type JsonCell = str | int | float | bool | None


RESULTS_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ExperimentResults:
    """What an experiment produced: its results table, where it is stored, and how.

    Parameters
    ----------
    table
        The results table: one row per run.
    directory
        Where the experiment is stored.
    computed
        The runs evaluated by this call.
    reused
        The runs taken from the run cache.
    cross_checks
        One row per comparison of every cross-checked run.
    failed_checks
        The run ids whose cross-check failed.
    false_failure_probability
        A bound on the chance that any comparison fails by chance: 1e-6 for each
        comparison with a positive threshold (a statistic without sampling variation
        cannot fail by chance), by the union bound.
    intervals
        Simulated runs' metric intervals; empty without a ``simulation`` block.
    paths
        Simulated runs' time paths; empty without a ``simulation`` block.
    agents
        The agent table; empty without an ``agents`` block.
    replaced
        The stored table this call replaced, or ``None`` if it changed none.
    agent_intervals
        Simulated runs' per-agent intervals; empty without an ``agents`` block or
        without simulated runs.
    """

    table: pd.DataFrame
    directory: Path
    computed: int
    reused: int
    cross_checks: pd.DataFrame
    failed_checks: tuple[str, ...]
    false_failure_probability: float
    intervals: pd.DataFrame = field(default_factory=pd.DataFrame)
    paths: pd.DataFrame = field(default_factory=pd.DataFrame)
    agents: pd.DataFrame = field(default_factory=pd.DataFrame)
    replaced: Replacement | None = None
    agent_intervals: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class _Run:
    """One run: grid point (``None`` for a reference run), replication, seed, config.

    ``reference_key`` names the run's reference run.
    """

    point: GridPoint | None
    replication: int
    seed: int
    config: RunConfig
    reference_key: str


def canonical(data: object) -> str:
    """Return ``data`` as canonical JSON: sorted keys, no whitespace."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def digest(data: object) -> str:
    """Return the SHA-256 of ``data``'s canonical JSON, in hex."""
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def _keyed(run: RunConfig) -> dict[str, Any]:
    """Return ``run``'s JSON dump as keyed: without ``market.breakdown_cost`` when both are 0.

    Everything keyed from a run configuration (the run seed under independent pairing,
    the run id, the reference key and the cross-check draw) reads this dump, so a
    zero-cost configuration keeps the keys it had before breakdown costs existed.
    """
    data = run.model_dump(mode="json")
    if not run.market.breakdown_cost.positive:
        del data["market"]["breakdown_cost"]
    return data


def run_seed(experiment_seed: int, replication: int, point: RunConfig | None = None) -> int:
    """Return the run seed of a replication (and, under independent pairing, a point).

    The seed is drawn from a ``SeedSequence`` of the experiment seed whose spawn key is
    the replication (and the grid point's run configuration without its arithmetic or
    zero breakdown costs, hashed), so it is stable under adding replications, axes or
    values, and the same for exact and float twins. It fits in 63 bits.

    Parameters
    ----------
    experiment_seed
        The experiment seed.
    replication
        The replication, from 0.
    point
        Under independent pairing, the grid point's run configuration; otherwise
        ``None``.

    Returns
    -------
    int
        The run seed, in 63 bits.
    """
    key: tuple[int, ...] = (replication,)
    if point is not None:
        data = _keyed(point)
        del data["arithmetic"]
        hashed = bytes.fromhex(digest(data))
        key += tuple(int.from_bytes(hashed[i : i + 4], "little") for i in range(0, 32, 4))
    state = np.random.SeedSequence(experiment_seed, spawn_key=key).generate_state(1, np.uint64)
    return int(state[0]) >> 1


def _reference_run(config: ExperimentConfig, run: RunConfig) -> RunConfig:
    data = run.model_dump(mode="json") | {"population": config.reference.model_dump(mode="json")}
    return RunConfig.model_validate(data)


def _runs(config: ExperimentConfig) -> tuple[list[_Run], dict[str, _Run]]:
    """Return the grid points' runs, in order, and the reference runs by key."""
    grid_runs: list[_Run] = []
    references: dict[str, _Run] = {}
    for point in config.grid():
        for r in range(config.replications):
            independent = config.pairing == "independent"
            seed = run_seed(config.seed, r, point.run if independent else None)
            reference = _reference_run(config, point.run)
            key = canonical([_keyed(reference), seed])
            references.setdefault(key, _Run(None, r, seed, reference, key))
            grid_runs.append(_Run(point, r, seed, point.run, key))
    return grid_runs, references


def _cell(assignment: Assignment, as_text: bool) -> JsonCell:
    """Return an axis value as a table cell: its label, a number, or text."""
    if assignment.label is not None:
        return assignment.label
    value = assignment.value
    if value is None or isinstance(value, str):
        return value
    if not as_text and isinstance(value, int | float):
        return value
    return canonical(value)


def _as_text(config: ExperimentConfig) -> dict[str, bool]:
    """Which axis columns hold text: labeled axes, and axes with non-numeric values."""
    return {
        axis.path: axis.labels is not None
        or not all(v is None or isinstance(v, int | float) for v in axis.values)
        for axis in config.axis_list
    }


def experiment_size(config: ExperimentConfig) -> tuple[int, int]:
    """Return the numbers of population runs and reference runs of ``config``.

    Parameters
    ----------
    config
        The experiment configuration.

    Returns
    -------
    tuple of (int, int)
        The numbers of population runs and of reference runs.
    """
    grid_runs, references = _runs(config)
    return len(grid_runs), len(references)


def _row(config: ExperimentConfig, run: _Run, as_text: dict[str, bool]) -> dict[str, Any]:
    """Return a run's identifying cells: indices, seed, flag, axes and sampled values."""
    row: dict[str, Any] = {
        "grid_point": None if run.point is None else run.point.index,
        SAMPLE_POINT: None if run.point is None else run.point.sample_point,
        "replication": run.replication,
        "run_seed": run.seed,
        "reference": run.point is None,
        "mode": "simulate" if config.simulation is not None and run.point is not None else "exact",
    }
    # A reference run keeps the axis values of its market and arithmetic (added by the
    # caller), not those of its population: it plays the reference population instead.
    for path in [*(axis.path for axis in config.axis_list), *config.sample_paths]:
        row[path] = None
    point = run.point
    for assignment in point.assignments if point is not None else ():
        row[assignment.axis.path] = _cell(assignment, as_text[assignment.axis.path])
    row |= dict(point.sampled if point is not None else ())
    return row


def _reference_axes(config: ExperimentConfig, grid_runs: list[_Run]) -> dict[str, dict[str, Any]]:
    """Return the non-population axis cells of each reference run, from its first user."""
    as_text = _as_text(config)
    cells: dict[str, dict[str, Any]] = {}
    for run in grid_runs:
        if run.point is None or run.reference_key in cells:
            continue
        cells[run.reference_key] = {
            a.axis.path: _cell(a, as_text[a.axis.path])
            for a in run.point.assignments
            if not a.axis.on_population
        } | {
            path: value for path, value in run.point.sampled if not path.startswith("population.")
        }
    return cells


def run_id(
    config: ExperimentConfig, run: RunConfig, seed: int, fingerprint: str, simulated: bool = False
) -> str:
    """Return the SHA-256 of everything that determines a run's results.

    That is the run configuration (without zero breakdown costs), the run seed, the
    reference population, the metrics, the code fingerprint and the results schema
    version, as canonical JSON, plus the simulation settings of a ``simulated`` run,
    the cross-check of a selected one and the agent table's settings when it is
    recorded (so a run without one keeps its id).
    The experiment's name, axes and labels are not keyed: the same run in two
    experiments has the same id.

    Parameters
    ----------
    config
        The experiment configuration.
    run
        The run configuration.
    seed
        The run seed.
    fingerprint
        The code fingerprint.
    simulated
        Whether the run is simulated.

    Returns
    -------
    str
        The run id, a hex digest.
    """
    keyed: dict[str, Any] = {
        "run": _keyed(run),
        "run_seed": seed,
        "reference": config.reference.model_dump(mode="json"),
        "metrics": [metric.model_dump(mode="json") for metric in config.metrics],
        "code_fingerprint": fingerprint,
        "results_schema_version": RESULTS_SCHEMA_VERSION,
    }
    periods = check_periods(config, run, seed)
    if periods is not None:
        keyed["cross_check"] = {"periods": periods}
    if simulated and config.simulation is not None:
        keyed["simulation"] = config.simulation.model_dump(mode="json")
    if config.agents is not None:
        keyed["agents"] = config.agents.model_dump(mode="json")
    return digest(keyed)


def check_periods(config: ExperimentConfig, run: RunConfig, seed: int) -> int | None:
    """Return the periods of the run's cross-check, or ``None`` if it is not selected.

    A run is selected with the configured fraction by a uniform draw from the
    experiment seed's ``"cross_checks:<run>"`` stream, keyed by the run configuration
    (without zero breakdown costs) and seed (not the code), so the selection is
    reproducible and stable.
    """
    settings = config.cross_check
    if settings is None:
        return None
    key = digest([_keyed(run), seed])
    draw = float(stream(config.seed, f"cross_checks:{key}").random())
    return settings.periods if draw < settings.fraction else None


@dataclass(frozen=True)
class _Task:
    """A run to compute: its id, configuration and seed, and whether it is a reference."""

    run_id: str
    config: RunConfig
    seed: int
    reference: bool
    check_periods: int | None


def _compute(
    reference: RunConfig,
    seed: int,
    tasks: list[_Task],
    selected: tuple[Metric, ...],
    simulation: SimulationSettings | None = None,
    agents: AgentTableConfig | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Compute the records of runs sharing one reference run (a unit of parallel work).

    The reference outcome is computed once for the group. A record holds the metric
    values, the run's wall time (its evaluation and metrics; a reference run's includes
    the group's reference evaluation) and start time, and its cross-check if it has one.
    With ``simulation``, the group's non-reference runs are simulated: their record holds
    the metric estimates, the ``sim.`` diagnostics, and the intervals and time paths.
    With ``agents``, a record also holds the run's agent rows (pooled estimates for a
    simulated run, with the agents' intervals); the group's runs share one market, whose
    agent measures are computed once.
    """
    clock = time.perf_counter()
    played = play(reference, seed) if agents is not None else None
    benchmark = played.outcome if played is not None else Outcome.of_run(reference, seed)
    measured = (
        None
        if agents is None or played is None
        else measure_agents(played.market, agents.measures)
    )
    benchmark_time = time.perf_counter() - clock
    records: list[tuple[str, dict[str, Any]]] = []
    for task in tasks:
        started = datetime.now(UTC)
        clock = time.perf_counter()
        extra: dict[str, Any] = {}
        if simulation is not None and not task.reference:
            simulated = simulate_run(
                task.config, task.seed, simulation, selected, benchmark, agents, played
            )
            values: dict[str, Value] = simulated.values
            extra = {
                "sim.periods": simulated.periods,
                "sim.warmup": simulated.warmup,
                "sim.rhat": simulated.rhat,
                "sim.half_width": simulated.half_width,
                "sim.target_met": simulated.target_met,
                INTERVALS: simulated.intervals,
                PATHS: simulated.paths,
            }
            if agents is not None and played is not None and simulated.played is not None:
                extra[AGENT_ROWS] = agents.rows(simulated.played, played, measured)
                extra[AGENT_INTERVAL_ROWS] = [asdict(i) for i in simulated.agent_intervals]
        elif agents is not None and played is not None:
            run: PlayedRun = played if task.reference else play(task.config, task.seed)
            outcome = run.outcome
            extra = {AGENT_ROWS: agents.rows(run, played, measured)}
            values = {}
            for metric in selected:
                values |= metric.values(outcome, benchmark)
        else:
            outcome = benchmark if task.reference else Outcome.of_run(task.config, task.seed)
            values = {}
            for metric in selected:
                values |= metric.values(outcome, benchmark)
        # A reference run's evaluation happened before the loop, once for the group.
        elapsed = time.perf_counter() - clock + (benchmark_time if task.reference else 0.0)
        record: dict[str, Any] = (
            values | extra | {"wall_time": elapsed, "started_at": started.isoformat()}
        )
        if task.check_periods is not None:
            result = check_against_simulation(task.config, task.seed, task.check_periods)
            record[CROSS_CHECK] = {
                "periods": result.periods,
                "comparisons": [asdict(c) for c in result.comparisons],
            }
        records.append((task.run_id, record))
    return records


def run_experiment(
    config: ExperimentConfig,
    store: Path,
    *,
    jobs: int = 1,
    require_clean: bool = False,
    fingerprint: str | None = None,
    replace: bool = False,
) -> ExperimentResults:
    """Run ``config`` and store its results in ``store/<name>``, reusing finished runs.

    Every run is evaluated exactly (its mode, ``"exact"``, is recorded per row). A run
    whose run id is already in the store's run cache is not recomputed, so an
    interrupted experiment resumes. Runs are computed in ``jobs`` parallel processes
    (joblib), grouped by reference run, and each group's records are cached as soon as
    it finishes. Rows are the grid points' runs, by grid point and then replication,
    followed by the reference runs in order of first use, whatever the scheduling; each
    carries its run id and provenance.

    The git state recorded (and, with ``require_clean``, required clean) is barnet's own:
    its checkout's for an editable install, the commit it was installed from for an
    install from git, and none otherwise (:func:`provenance.state_of`). ``fingerprint``
    replaces the code fingerprint (default: :func:`code_fingerprint`), so that a code
    change can be shown to recompute.

    A stored results table whose run ids differ from this run's (the code or the
    configuration changed) is replaced only with ``replace``; its run-cache records stay
    until pruned.

    Parameters
    ----------
    config
        The experiment configuration.
    store
        The store directory.
    jobs
        The number of parallel processes.
    require_clean
        Whether to require barnet's source to be committed.
    fingerprint
        A code fingerprint to use instead of :func:`code_fingerprint`.
    replace
        Whether a stored table with other run ids may be replaced.

    Returns
    -------
    ExperimentResults
        The results table and how it was produced.

    Raises
    ------
    ProvenanceError
        With ``require_clean``, if barnet's source is outside git or has uncommitted
        changes to tracked files; raised before anything is written.
    TableReplacementError
        If this run would change the stored table and ``replace`` is false; raised
        before anything is computed or written.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from barnet import talamas_w
    >>> tmp = tempfile.TemporaryDirectory()
    >>> store = Path(tmp.name) / "experiments"
    >>> from barnet.experiments import ExperimentConfig, run_experiment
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
    ... })
    >>> results = run_experiment(config, store)
    >>> results.computed, results.reused
    (8, 0)
    >>> arms = results.table[~results.table["reference"]]
    >>> arms.groupby("population.depth", dropna=False)["trade_rate"].mean()
    population.depth
    1       0.8
    2       1.0
    <NA>    1.0
    Name: trade_rate, dtype: float64

    A second call computes nothing:

    >>> run_experiment(config, store).reused
    8
    >>> tmp.cleanup()
    """
    state = provenance.source_state()
    if require_clean:
        provenance.require_clean(state, provenance.SOURCE)
    fingerprint = provenance.code_fingerprint() if fingerprint is None else fingerprint
    recorded: dict[str, Any] = {
        "commit": state.commit,
        "dirty": state.dirty,
        "code_fingerprint": fingerprint,
    } | provenance.environment()
    grid_runs, references = _runs(config)
    runs = (*grid_runs, *references.values())
    simulating = config.simulation is not None
    ids = [
        run_id(config, run.config, run.seed, fingerprint, simulating and run.point is not None)
        for run in runs
    ]
    directory = store / config.name
    cache = RunCache(directory)
    reused = {rid for rid in ids if cache.get(rid) is not None}
    replaced = check_replacement(
        directory,
        config,
        ids,
        fingerprint,
        computing=len(set(ids) - reused),
        replace=replace,
    )
    groups: dict[str, dict[str, _Task]] = {}
    for run, rid in zip(runs, ids, strict=True):
        if rid not in reused:
            periods = check_periods(config, run.config, run.seed)
            task = _Task(rid, run.config, run.seed, run.point is None, periods)
            groups.setdefault(run.reference_key, {}).setdefault(rid, task)
    work = [
        delayed(_compute)(
            references[key].config,
            references[key].seed,
            [*tasks.values()],
            config.metrics,
            config.simulation,
            config.agents,
        )
        for key, tasks in groups.items()
    ]
    for records in Parallel(n_jobs=jobs, return_as="generator_unordered")(work):
        for rid, record in records:
            cache.put(rid, record | recorded)
    as_text = _as_text(config)
    reference_axes = _reference_axes(config, grid_runs)
    rows: list[dict[str, Any]] = []
    checks: dict[str, dict[str, Any]] = {}
    intervals: dict[str, list[dict[str, Any]]] = {}
    paths: dict[str, list[dict[str, Any]]] = {}
    agent_records: list[_AgentRecord] = []
    for run, rid in zip(runs, ids, strict=True):
        row = _row(config, run, as_text) | {"run_id": rid}
        if run.point is None:
            row |= reference_axes[run.reference_key]
        record = cache.get(rid)
        if record is None:  # pragma: no cover  reason: every run was computed above
            raise RuntimeError(f"run {rid} has no record")
        check = record.pop(CROSS_CHECK, None)
        if check is not None:
            checks.setdefault(rid, check)
        for row_set, key in ((intervals, INTERVALS), (paths, PATHS)):
            for entry in record.pop(key, ()):
                row_set.setdefault(rid, []).append({"run_id": rid} | entry)
        agent_records.append(
            _AgentRecord(
                rid,
                run.point is None,
                record.pop(AGENT_ROWS, []),
                record.pop(AGENT_INTERVAL_ROWS, []),
            )
        )
        rows.append(row | record)
    table = _typed_table(config, rows)
    cross_checks = _cross_check_table(checks)
    interval_table = pd.DataFrame(
        [r for entries in intervals.values() for r in entries], columns=list(INTERVAL_COLUMNS)
    )
    path_table = pd.DataFrame([r for entries in paths.values() for r in entries])
    agent_table, agent_interval_table = _agent_tables(config, agent_records)
    write_results(
        directory,
        config,
        table,
        cross_checks,
        interval_table,
        path_table,
        _sample_table(config),
        agent_table,
        agent_interval_table,
    )
    computed = len({rid for tasks in groups.values() for rid in tasks})
    failed = tuple(
        rid for rid, check in checks.items() if not all(c["agrees"] for c in check["comparisons"])
    )
    by_chance = int((cross_checks["threshold"] > 0).sum())
    return ExperimentResults(
        table,
        directory,
        computed,
        len(reused),
        cross_checks,
        failed,
        by_chance * FALSE_FAILURE,
        interval_table,
        path_table,
        pd.DataFrame() if agent_table is None else agent_table,
        replaced,
        pd.DataFrame() if agent_interval_table is None else agent_interval_table,
    )


def _sample_table(config: ExperimentConfig) -> pd.DataFrame:
    """Return the sample: one row per sample point, unit coordinates and values."""
    if config.sample is None:
        return pd.DataFrame()
    sample = config.sample.draw(config.seed)
    columns: dict[str, Any] = {SAMPLE_POINT: range(len(sample.values))}
    for j, parameter in enumerate(config.sample.parameters):
        columns[f"u.{parameter.path}"] = sample.unit[:, j]
    for parameter in config.sample.parameters:
        columns[parameter.path] = [values[parameter.path] for values in sample.values]
    return pd.DataFrame(columns)


def _typed_table(config: ExperimentConfig, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return the results table with stable column types."""
    table = pd.DataFrame(rows)
    table["grid_point"] = table["grid_point"].astype("Int64")
    table[SAMPLE_POINT] = table[SAMPLE_POINT].astype("Int64")
    for parameter in () if config.sample is None else config.sample.parameters:
        kind = "Int64" if parameter.integer else "Float64"
        table[parameter.path] = pd.to_numeric(table[parameter.path]).astype(kind)
    # Metric values are numbers; a column that is missing in every row is still numeric.
    for column in columns_of(config.metrics):
        table[column] = pd.to_numeric(table[column])
    # Integer axes stay integers on reference rows, where population axes are missing.
    for axis in config.axis_list:
        if all(v is None or (type(v) is int) for v in axis.values) and axis.labels is None:
            table[axis.path] = table[axis.path].astype("Int64")
    return table


@dataclass(frozen=True)
class _AgentRecord:
    """A run's agent rows and agent intervals, as popped from its record."""

    run_id: str
    reference: bool
    rows: list[dict[str, Any]]
    intervals: list[dict[str, Any]]


def _agent_tables(
    config: ExperimentConfig, records: list[_AgentRecord]
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return the agent table and the agents' intervals, or ``None`` where not recorded."""
    if config.agents is None:
        return None, None
    rows = [
        {"run_id": r.run_id, "reference": r.reference} | entry for r in records for entry in r.rows
    ]
    table = _agent_table(config.agents, rows)
    if config.simulation is None:
        return table, None
    intervals = [{"run_id": r.run_id} | entry for r in records for entry in r.intervals]
    return table, pd.DataFrame(intervals, columns=list(AGENT_INTERVAL_COLUMNS))


def _agent_table(settings: AgentTableConfig, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return the agent table with stable column types: depths are nullable integers."""
    table = pd.DataFrame(rows, columns=list(settings.columns()))
    table["reference"] = table["reference"].astype(bool)
    table["depth"] = table["depth"].astype("Int64")
    for column in settings.columns()[len(AGENT_COLUMNS) :]:
        table[column] = pd.to_numeric(table[column])
    return table


def _cross_check_table(checks: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Return one row per comparison: run id, periods, statistic, values, verdict."""
    rows = [
        {"run_id": rid, "periods": check["periods"]} | comparison
        for rid, check in checks.items()
        for comparison in check["comparisons"]
    ]
    columns = ["run_id", "periods", *(f.name for f in fields(Comparison))]
    return pd.DataFrame(rows, columns=columns)
