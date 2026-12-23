"""Pruning the store: run-cache records that no results table references.

A results table is written when its experiment finishes, so records of runs in flight
are unreferenced until then: do not prune while an experiment is running. A run-cache
directory that is a symbolic link is never followed.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from barnet.experiments.index.catalog import (
    cache_directory,
    committed_configs,
    disk_bytes,
    stored_names,
)
from barnet.experiments.store import RESULTS
from barnet.markdown import markdown_table

#: Bytes in a megabyte, as reports show sizes.
MEGABYTE = 1e6


@dataclass(frozen=True)
class PruneEntry:
    """One experiment's disk use, its prunable run-cache files, and whether it is committed.

    Parameters
    ----------
    experiment
        The experiment's name.
    total_bytes
        Its disk use.
    unreferenced
        Run-cache files no stored table references.
    unreferenced_bytes
        Their disk use.
    partial
        Run-cache files left by an interrupted write.
    partial_bytes
        Their disk use.
    committed
        Whether a committed configuration names the experiment.
    """

    experiment: str
    total_bytes: int
    unreferenced: int
    unreferenced_bytes: int
    partial: int
    partial_bytes: int
    committed: bool


@dataclass(frozen=True)
class PruneReport:
    """What :func:`prune` found, and whether it deleted the prunable files.

    Parameters
    ----------
    entries
        One entry per experiment.
    applied
        Whether the prunable files were deleted.
    """

    entries: tuple[PruneEntry, ...]
    applied: bool

    def markdown(self) -> str:
        """Return the report as markdown: one row per experiment, then the totals.

        Returns
        -------
        str
            The report in Markdown.
        """
        rows = pd.DataFrame(
            [
                {
                    "experiment": e.experiment,
                    "disk MB": f"{e.total_bytes / MEGABYTE:.1f}",
                    "unreferenced records": e.unreferenced,
                    "unreferenced MB": f"{e.unreferenced_bytes / MEGABYTE:.1f}",
                    "partial writes": e.partial,
                    "committed configuration": "yes" if e.committed else "no",
                }
                for e in self.entries
            ]
        )
        freed = sum(e.unreferenced_bytes + e.partial_bytes for e in self.entries)
        files = sum(e.unreferenced + e.partial for e in self.entries)
        action = "deleted" if self.applied else "would delete (dry run; --apply to delete)"
        orphans = [e.experiment for e in self.entries if not e.committed]
        lines = [
            *markdown_table(rows),
            "",
            f"{action}: {files} files, {freed / MEGABYTE:.1f} MB of disk.",
        ]
        if orphans:
            lines.append(f"Without a committed configuration (kept): {', '.join(orphans)}.")
        return "\n".join(lines)


def prune(store: Path, repo: Path, *, apply: bool = False) -> PruneReport:
    """Find (and with ``apply``, delete) the store's prunable run-cache files (module docstring).

    Parameters
    ----------
    store
        The store directory.
    repo
        The project directory.
    apply
        Whether to delete the prunable files.

    Returns
    -------
    PruneReport
        What was found, and whether it was deleted.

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
    >>> from barnet.experiments.index import prune
    >>> report = prune(store, Path(tmp.name))  # a dry run
    >>> report.entries[0].experiment, report.entries[0].unreferenced, report.applied
    ('w', 0, False)
    >>> tmp.cleanup()
    """
    committed = committed_configs(repo)
    entries: list[PruneEntry] = []
    for name in stored_names(store):
        directory = store / name
        referenced = set(
            pd.read_parquet(directory / RESULTS, columns=["run_id"])["run_id"].astype(str)
        )
        runs = cache_directory(store, name)
        records = sorted(runs.glob("*.json")) if runs is not None else []
        unreferenced = [p for p in records if p.stem not in referenced]
        partial = sorted(runs.glob("*.partial")) if runs is not None else []
        entries.append(
            PruneEntry(
                experiment=name,
                total_bytes=disk_bytes(directory.rglob("*")),
                unreferenced=len(unreferenced),
                unreferenced_bytes=disk_bytes(unreferenced),
                partial=len(partial),
                partial_bytes=disk_bytes(partial),
                committed=name in committed,
            )
        )
        if apply:
            for path in (*unreferenced, *partial):
                path.unlink()
    return PruneReport(tuple(entries), apply)
