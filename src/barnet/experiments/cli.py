"""The ``barnet`` command.

- ``barnet run <config> [--store DIR] [--jobs N] [--require-clean] [--replace]`` runs an
  experiment (``--replace`` lets it replace a stored table it changes);
- ``barnet analyze <config> [--store DIR] [--allow-mixed] [--all-counterexamples]``
  reports its study;
- ``barnet index``, ``query``, ``evidence`` and ``prune`` work on the whole store.

Every command first imports the plugins of the project in ``--repo`` (default: the
current directory), from its ``[tool.barnet]`` settings (:mod:`barnet.experiments.project`).
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from barnet.analysis import AnalysisError, LatexNotFoundError, analyze
from barnet.analysis.figure_style import DEFAULT_FORMATS, FORMATS
from barnet.experiments.config import ExperimentConfig
from barnet.experiments.index import (
    StoreIndexError,
    catalog,
    evidence_files,
    prune,
    query,
    trace_evidence,
)
from barnet.experiments.project import ProjectError, load_plugins
from barnet.experiments.provenance import ProvenanceError
from barnet.experiments.runner import ExperimentResults, experiment_size, run_experiment
from barnet.experiments.store import RESULTS, TableReplacementError, load_results
from barnet.markdown import markdown_table

#: Rows of a query's result printed by default.
PRINTED_ROWS = 50


def _add_repo_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(),
        help="the project: its pyproject.toml [tool.barnet] names plugins, configurations "
        "and evidence files (default: the current directory)",
    )


def _store_and_repo(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--store", type=Path, default=Path("experiments"), help="results store (experiments/)"
    )
    _add_repo_argument(parser)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``barnet`` command.

    The command-line reference is generated from it (``sphinx-argparse``).

    Returns
    -------
    argparse.ArgumentParser
        The parser, with one subcommand per command.
    """
    parser = argparse.ArgumentParser(prog="barnet", description="Run barnet experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment configuration file")
    run.add_argument("config", type=Path, help="the experiment configuration (JSON)")
    run.add_argument(
        "--store", type=Path, default=Path("experiments"), help="results store (experiments/)"
    )
    run.add_argument("--jobs", type=int, default=1, help="parallel processes (default 1)")
    run.add_argument(
        "--require-clean",
        action="store_true",
        help="refuse to run with uncommitted changes (for published results)",
    )
    run.add_argument(
        "--replace",
        action="store_true",
        help="replace the stored results table even if this run changes it "
        "(other code or configuration); refused otherwise",
    )
    _add_repo_argument(run)
    index = commands.add_parser("index", help="print the catalog of the stored experiments")
    _store_and_repo(index)
    trace = commands.add_parser(
        "evidence", help="trace the evidence lines of the conjectures and notes to the store"
    )
    _store_and_repo(trace)
    trace.add_argument("--write", type=Path, help="also write the report to this file")
    cleanup = commands.add_parser(
        "prune", help="report disk use and remove run-cache records no table references"
    )
    _store_and_repo(cleanup)
    cleanup.add_argument("--apply", action="store_true", help="delete them (default: a dry run)")
    select = commands.add_parser("query", help="run a SELECT over the store's views (DuckDB)")
    select.add_argument("sql", help="the SELECT statement (column names with dots in quotes)")
    _store_and_repo(select)
    select.add_argument("--csv", type=Path, help="write the result as CSV")
    select.add_argument("--parquet", type=Path, help="write the result as Parquet")
    select.add_argument(
        "--limit",
        type=int,
        default=PRINTED_ROWS,
        help=f"rows printed (default {PRINTED_ROWS}; files get all)",
    )
    analyze = commands.add_parser("analyze", help="report the study of a stored experiment")
    analyze.add_argument("config", type=Path, help="the experiment configuration (JSON)")
    analyze.add_argument(
        "--store", type=Path, default=Path("experiments"), help="results store (experiments/)"
    )
    analyze.add_argument(
        "--allow-mixed",
        action="store_true",
        help="accept rows from several code versions or dirty trees (stated in the report)",
    )
    analyze.add_argument(
        "--figures",
        type=Path,
        help="write the study's figures (PDF and PNG) into this directory",
    )
    analyze.add_argument(
        "--pgf",
        action="store_true",
        help="with --figures, also write each figure as PGF for LaTeX (needs pdflatex)",
    )
    analyze.add_argument(
        "--twin",
        help="the exact twin of a simulated experiment (default: <name>-exact)",
    )
    analyze.add_argument(
        "--all-counterexamples",
        action="store_true",
        help="list every counterexample of every claim, with its market axes",
    )
    _add_repo_argument(analyze)
    return parser


def main(argv: Sequence[str]) -> int:
    """Run the command line ``argv`` and return its exit code.

    - 0 on success;
    - 1 if the run cannot start (``--require-clean`` outside a clean git checkout of
      barnet, or a stored table it would change without ``--replace``), or the analysis
      cannot be made (no stored results, no study, mixed code), or the project's
      settings or plugins are invalid, or a store command
      fails;
    - 2 for an unreadable or invalid configuration, or ``--pgf`` without ``--figures``;
    - 3 if a cross-check failed (the results are still written).
    """
    arguments = build_parser().parse_args(argv)
    try:
        load_plugins(arguments.repo)
    except ProjectError as error:
        print(f"barnet {arguments.command}: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    if arguments.command in _STORE_COMMANDS:
        return _STORE_COMMANDS[arguments.command](arguments)
    try:
        config = ExperimentConfig.model_validate_json(arguments.config.read_text())
    except (OSError, ValidationError) as error:
        print(f"invalid experiment configuration {arguments.config}:\n{error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 2
    if arguments.command == "analyze":
        return _analyze(
            config,
            arguments.config,
            arguments.store,
            allow_mixed=arguments.allow_mixed,
            all_counterexamples=arguments.all_counterexamples,
            twin_name=arguments.twin,
            figures=arguments.figures,
            pgf=arguments.pgf,
        )
    population, references = experiment_size(config)
    print(  # noqa: T201  reason: command-line output
        f"{config.name}: {population + references} runs "
        f"({population} population, {references} reference)"
    )
    try:
        results = run_experiment(
            config,
            arguments.store,
            jobs=arguments.jobs,
            require_clean=arguments.require_clean,
            replace=arguments.replace,
        )
    except (ProvenanceError, TableReplacementError) as error:
        print(f"barnet run: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    return report(config, results)


def _index(arguments: argparse.Namespace) -> int:
    """Print the catalog of the store (exit 1 without a store)."""
    try:
        table = catalog(arguments.store, arguments.repo)
    except StoreIndexError as error:
        print(f"barnet index: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    print("\n".join(markdown_table(table)))  # noqa: T201  reason: command-line output
    return 0


def _evidence(arguments: argparse.Namespace) -> int:
    """Print (and optionally write) the evidence trace (exit 1 without a store)."""
    store, repo, write = arguments.store, arguments.repo, arguments.write
    try:
        report = trace_evidence(evidence_files(repo), store, repo).markdown()
    except StoreIndexError as error:
        print(f"barnet evidence: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    if write is not None:
        write.write_text(report + "\n")
    print(report)  # noqa: T201  reason: command-line output
    return 0


def _query(arguments: argparse.Namespace) -> int:
    """Run a query; print it, or write CSV or Parquet (exit 1 if it fails)."""
    try:
        result = query(arguments.store, arguments.repo, arguments.sql)
    except StoreIndexError as error:
        print(f"barnet query: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    if arguments.csv is not None:
        result.to_csv(arguments.csv, index=False)
    if arguments.parquet is not None:
        result.to_parquet(arguments.parquet, index=False)
    if arguments.csv is None and arguments.parquet is None:
        shown = result.head(arguments.limit)
        print("\n".join(markdown_table(shown)))  # noqa: T201  reason: command-line output
        if len(result) > len(shown):
            print(f"({len(shown)} of {len(result)} rows; --csv or --parquet for all)")  # noqa: T201  reason: command-line output
    return 0


def _prune(arguments: argparse.Namespace) -> int:
    """Print the prune report, deleting with ``--apply`` (exit 1 without a store)."""
    try:
        report = prune(arguments.store, arguments.repo, apply=arguments.apply)
    except StoreIndexError as error:
        print(f"barnet prune: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    print(report.markdown())  # noqa: T201  reason: command-line output
    return 0


#: Commands over the whole store and repository, by name.
_STORE_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "index": _index,
    "query": _query,
    "evidence": _evidence,
    "prune": _prune,
}


def _analyze(
    config: ExperimentConfig,
    path: Path,
    store: Path,
    *,
    allow_mixed: bool,
    all_counterexamples: bool,
    twin_name: str | None = None,
    figures: Path | None = None,
    pgf: bool = False,
) -> int:
    """Print the report of ``config``'s study on its stored results (exit 1 if it fails).

    ``pgf`` without ``figures`` is a usage error (exit 2).

    A simulated experiment's exact twin is ``twin_name`` if given (it must exist), else
    ``<name>-exact`` if stored.
    """
    if pgf and figures is None:
        print("barnet analyze: --pgf needs --figures DIR", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 2
    try:
        stored = load_results(store, config.name)
        if stored.config != config:
            raise AnalysisError(
                f"the stored experiment {config.name!r} differs from {path}; run it again"
            )
        twin = None
        if twin_name is not None:
            twin = load_results(store, twin_name)
        elif config.simulation is not None and (store / f"{config.name}-exact").exists():
            twin = load_results(store, f"{config.name}-exact")
        study = analyze(
            stored,
            day=date.today(),
            config_path=path.as_posix(),
            allow_mixed=allow_mixed,
            all_counterexamples=all_counterexamples,
            twin=twin,
            figures_dir=figures,
            figure_formats=FORMATS if pgf else DEFAULT_FORMATS,
        )
    except (FileNotFoundError, AnalysisError, LatexNotFoundError) as error:
        print(f"barnet analyze: {error}", file=sys.stderr)  # noqa: T201  reason: command-line output
        return 1
    print(study.markdown, end="")  # noqa: T201  reason: command-line output
    return 0


def report(config: ExperimentConfig, results: ExperimentResults) -> int:
    """Print an experiment's summary and return its exit code (3 if a check failed)."""
    print(  # noqa: T201  reason: command-line output
        f"{config.name}: {results.computed} runs computed, {results.reused} reused; "
        f"table: {results.directory / RESULTS}"
    )
    if results.replaced is not None:
        held = (
            "which could not be read"
            if results.replaced.runs is None
            else f"of {results.replaced.runs} runs"
        )
        print(  # noqa: T201  reason: command-line output
            f"replaced the stored table {held}; its run-cache records stay until "
            "`barnet prune --apply`"
        )
    checked = results.cross_checks["run_id"].nunique()
    if checked:
        failed = len(results.failed_checks)
        print(  # noqa: T201  reason: command-line output
            f"cross-checks: {checked - failed} passed, {failed} failed "
            f"(chance of a spurious failure at most {results.false_failure_probability:.1e})"
        )
    for rid in results.failed_checks:
        print(f"barnet run: cross-check failed for run {rid}", file=sys.stderr)  # noqa: T201  reason: command-line output
    return 3 if results.failed_checks else 0


def console() -> None:
    """Entry point of the ``barnet`` console script."""
    sys.exit(main(sys.argv[1:]))
