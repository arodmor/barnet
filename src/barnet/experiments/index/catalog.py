"""The catalog of stored experiments, and what the index modules share.

The catalog has one row per stored experiment (a directory with a results table), the
fields of :class:`CatalogRow`. Sizes are disk use: the blocks files occupy, not their
lengths (the run cache's many small records each take a whole block).
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import pandas as pd

from barnet.experiments.config import ExperimentConfig
from barnet.experiments.project import project_settings
from barnet.experiments.provenance import any_dirty, code_fingerprint, distinct
from barnet.experiments.store import CONFIG, RESULTS, RUNS, load_results

#: The unit of a POSIX block count (``st_blocks``).
BLOCK = 512


class StoreIndexError(Exception):
    """The store or the repository cannot be indexed (the message says why)."""


def read_config(path: Path) -> ExperimentConfig:
    """Return the experiment configuration in ``path``.

    Raises
    ------
    StoreIndexError
        If ``path`` does not hold a valid experiment configuration.
    """
    try:
        return ExperimentConfig.model_validate_json(path.read_text())
    except ValueError as error:  # pydantic's ValidationError is a ValueError
        raise StoreIndexError(f"{path} is not a valid experiment configuration: {error}") from None


def committed_configs(repo: Path) -> dict[str, tuple[Path, ExperimentConfig]]:
    """Return the committed experiment configurations by experiment name.

    They are the JSON files under the project's ``configs`` directory (its
    ``[tool.barnet]`` settings, :mod:`barnet.experiments.project`).

    Parameters
    ----------
    repo
        The project directory.

    Returns
    -------
    dict of str to (Path, ExperimentConfig)
        Each configuration's file and contents, by experiment name.

    Raises
    ------
    StoreIndexError
        If a file there is not a valid configuration, or two files name the same
        experiment.
    ProjectError
        If the project's settings are invalid.
    """
    found: dict[str, tuple[Path, ExperimentConfig]] = {}
    configs = repo / project_settings(repo).configs
    for path in sorted(configs.glob("**/*.json")):
        config = read_config(path)
        relative = path.relative_to(repo)
        if config.name in found:
            raise StoreIndexError(
                f"{relative} and {found[config.name][0]} both define experiment {config.name!r}"
            )
        found[config.name] = (relative, config)
    return found


def stored_names(store: Path) -> list[str]:
    """Return the names of the stored experiments, sorted.

    Parameters
    ----------
    store
        The store directory.

    Returns
    -------
    list of str
        The experiments' names.

    Raises
    ------
    StoreIndexError
        If ``store`` is not a directory.
    """
    if not store.is_dir():
        raise StoreIndexError(f"no store at {store}")
    return sorted(p.name for p in store.iterdir() if (p / RESULTS).exists())


def disk_bytes(paths: Iterable[Path]) -> int:
    """Return the disk use of the regular files among ``paths`` (allocated blocks)."""
    return sum(p.stat().st_blocks * BLOCK for p in paths if p.is_file())


def cache_directory(store: Path, name: str) -> Path | None:
    """Return an experiment's run-cache directory, or ``None`` (absent or a symlink)."""
    runs = store / name / RUNS
    return runs if runs.is_dir() and not runs.is_symlink() else None


@dataclass(frozen=True)
class CatalogRow:
    """One stored experiment in the catalog.

    Parameters
    ----------
    name
        The experiment's name.
    study
        The study it names, if any.
    config_file
        The committed configuration of that name, relative to the repository; ``None``
        without one.
    config_matches
        Whether the stored configuration equals the committed one as an
        ``ExperimentConfig``; ``None`` without one.
    axes
        The axes' paths, comma-separated.
    sample
        The sample's method, points and parameters, if any.
    mode
        ``"exact"`` or ``"simulate"``.
    replications
        The replications per grid point.
    seed
        The experiment seed.
    population_runs
        The number of population runs.
    reference_runs
        The number of reference runs.
    sample_points
        The number of sample points.
    interval_rows
        The rows of the intervals table.
    path_rows
        The rows of the time-paths table.
    cross_check_rows
        The rows of the cross-checks table.
    agent_rows
        The rows of the agent table.
    agent_interval_rows
        The rows of the agents' intervals table.
    table_bytes
        The results tables' disk use.
    cache_records
        The experiment's run-cache records.
    cache_bytes
        The run cache's disk use.
    commits
        The rows' distinct commits, comma-separated.
    fingerprints
        The rows' distinct code fingerprints, comma-separated.
    dirty
        Whether any row comes from an uncommitted or unknown tree.
    current_code
        Whether today's code fingerprint is the only one.
    first_run
        When the first run started.
    last_run
        When the last run started.
    """

    name: str
    study: str | None
    config_file: str | None
    config_matches: bool | None
    axes: str
    sample: str | None
    mode: str
    replications: int
    seed: int
    population_runs: int
    reference_runs: int
    sample_points: int
    interval_rows: int
    path_rows: int
    cross_check_rows: int
    agent_rows: int
    agent_interval_rows: int
    table_bytes: int
    cache_records: int
    cache_bytes: int
    commits: str
    fingerprints: str
    dirty: bool
    current_code: bool
    first_run: str
    last_run: str


def _row(
    store: Path,
    name: str,
    committed: dict[str, tuple[Path, ExperimentConfig]],
    fingerprint_today: str,
) -> CatalogRow:
    experiment = load_results(store, name)
    config, table = experiment.config, experiment.table
    directory = store / name
    arms = table[~table["reference"].astype(bool)]
    sample = config.sample
    file, matches = None, None
    if name in committed:
        path, committed_config = committed[name]
        file, matches = path.as_posix(), committed_config == config
    fingerprints = distinct(table["code_fingerprint"])
    runs = cache_directory(store, name)
    cache = list(runs.glob("*.json")) if runs is not None else []
    return CatalogRow(
        name=name,
        study=config.study,
        config_file=file,
        config_matches=matches,
        axes=", ".join(a.path for a in config.axis_list),
        sample=None
        if sample is None
        else f"{sample.method}, {sample.points()} points: {', '.join(config.sample_paths)}",
        mode="exact" if config.simulation is None else "simulate",
        replications=config.replications,
        seed=config.seed,
        population_runs=len(arms),
        reference_runs=len(table) - len(arms),
        sample_points=len(experiment.sample),
        interval_rows=len(experiment.intervals),
        path_rows=len(experiment.paths),
        cross_check_rows=len(experiment.cross_checks),
        agent_rows=len(experiment.agents),
        agent_interval_rows=len(experiment.agent_intervals),
        table_bytes=disk_bytes([*directory.glob("*.parquet"), directory / CONFIG]),
        cache_records=len(cache),
        cache_bytes=disk_bytes(cache),
        commits=", ".join(distinct(table["commit"])),
        fingerprints=", ".join(fingerprints),
        dirty=any_dirty(table),
        current_code=fingerprints == (fingerprint_today,),
        first_run=str(table["started_at"].min()),
        last_run=str(table["started_at"].max()),
    )


def catalog(store: Path, repo: Path) -> pd.DataFrame:
    """Return the catalog of the experiments in ``store``: one :class:`CatalogRow` each.

    Parameters
    ----------
    store
        The store directory.
    repo
        The project directory, whose settings say where its committed configurations
        live (:func:`committed_configs`).

    Returns
    -------
    pandas.DataFrame
        One :class:`CatalogRow` per experiment.

    Raises
    ------
    StoreIndexError
        As :func:`stored_names` and :func:`committed_configs`.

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
    >>> from barnet.experiments.index import catalog
    >>> table = catalog(store, repo=Path(tmp.name))
    >>> table[["name", "mode", "population_runs", "reference_runs"]]
      name   mode  population_runs  reference_runs
    0    w  exact                1               1
    >>> tmp.cleanup()
    """
    names = stored_names(store)
    committed = committed_configs(repo)
    today = code_fingerprint()
    rows = [asdict(_row(store, name, committed, today)) for name in names]
    return pd.DataFrame(rows, columns=[f.name for f in fields(CatalogRow)])
