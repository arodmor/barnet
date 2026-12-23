"""SQL over the store through DuckDB: views over the Parquet tables in place.

The views: ``experiments`` (the catalog); ``runs`` (the population rows of every results
table, columns unioned by name, with ``experiment``); ``reference_runs`` (``references``
is reserved in SQL); ``unique_runs`` (one row per run id, from the first experiment by
name); ``intervals``, ``paths``, ``samples``, ``cross_checks`` and ``agents`` (each
unioned, with ``experiment``, over the experiments that have rows in that table). Column names with
dots need quotes: ``"population.depth"``.

Only a single SELECT statement is run, so a query cannot write files. It can still read
any file DuckDB can open (``read_csv('...')``): queries are the user's own.
"""

from pathlib import Path

import duckdb
import pandas as pd

from barnet.experiments.index.catalog import StoreIndexError, catalog
from barnet.experiments.store import (
    AGENT_INTERVALS,
    AGENTS,
    CROSS_CHECKS,
    INTERVALS,
    PATHS,
    RESULTS,
    SAMPLE,
)

#: Each optional view: its Parquet file and the catalog column counting its rows.
OPTIONAL_VIEWS = {
    "intervals": (INTERVALS, "interval_rows"),
    "paths": (PATHS, "path_rows"),
    "samples": (SAMPLE, "sample_points"),
    "cross_checks": (CROSS_CHECKS, "cross_check_rows"),
    "agents": (AGENTS, "agent_rows"),
    "agent_intervals": (AGENT_INTERVALS, "agent_interval_rows"),
}
#: The SQL column naming a row's experiment: its Parquet file's directory.
EXPERIMENT_COLUMN = r"regexp_extract(filename, '([^/\\]+)[/\\][^/\\]+$', 1) as experiment"


def _empty_view(connection: duckdb.DuckDBPyConnection, name: str) -> None:
    connection.execute(f"create view {name} as select null::varchar as experiment where false")


def _union(connection: duckdb.DuckDBPyConnection, name: str, files: list[Path]) -> None:
    """Create view ``name`` over ``files`` (unioned by name), with ``experiment``.

    The paths reach DuckDB through its relation API, never as SQL text.
    """
    if not files:
        _empty_view(connection, name)
        return
    raw = f"_{name}_files"
    connection.read_parquet(
        [str(f) for f in files], union_by_name=True, filename=True
    ).create_view(raw)
    connection.execute(
        f"create view {name} as select * exclude (filename), {EXPERIMENT_COLUMN} from {raw}"
    )


def connect(store: Path, repo: Path) -> duckdb.DuckDBPyConnection:
    """Return an in-memory DuckDB connection with the store's views (module docstring).

    Parameters
    ----------
    store
        The store directory.
    repo
        The project directory.

    Returns
    -------
    duckdb.DuckDBPyConnection
        The connection, with the views.

    Raises
    ------
    StoreIndexError
        As :func:`catalog`.
    """
    table = catalog(store, repo)
    connection = duckdb.connect()
    connection.register("experiments", table)
    names = table["name"].tolist()
    if names:
        _union(connection, "_all_results", [store / n / RESULTS for n in names])
        connection.execute("create view runs as select * from _all_results where not reference")
        connection.execute(
            "create view reference_runs as select * from _all_results where reference"
        )
        connection.execute(
            "create view unique_runs as select * from runs "
            "qualify row_number() over (partition by run_id order by experiment) = 1"
        )
    else:
        for view in ("runs", "reference_runs", "unique_runs"):
            _empty_view(connection, view)
    for view, (file, column) in OPTIONAL_VIEWS.items():
        with_rows = table.loc[table[column] > 0, "name"].tolist()
        _union(connection, view, [store / n / file for n in with_rows])
    return connection


def query(store: Path, repo: Path, sql: str) -> pd.DataFrame:
    """Return the result of the SELECT statement ``sql`` over the store's views.

    Parameters
    ----------
    store
        The store directory.
    repo
        The project directory.
    sql
        A single SELECT statement.

    Returns
    -------
    pandas.DataFrame
        The query's result.

    Raises
    ------
    StoreIndexError
        As :func:`connect`; if ``sql`` is not a single SELECT statement; or if the query
        fails (the message carries DuckDB's).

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
    >>> from barnet.experiments.index import query
    >>> query(store, Path(tmp.name), "SELECT experiment, replication, trade_rate FROM runs")
      experiment  replication  trade_rate
    0          w            0         0.8
    >>> tmp.cleanup()
    """
    connection = connect(store, repo)
    try:
        statements = connection.extract_statements(sql)
    except duckdb.Error as error:
        raise StoreIndexError(f"query failed: {error}") from None
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise StoreIndexError("only SELECT queries are run (one statement)")
    try:
        return connection.execute(sql).df()
    except duckdb.Error as error:
        raise StoreIndexError(f"query failed: {error}") from None
