"""What produced a results table: commits, code fingerprints, dirty trees and versions.

Evidence must come from one version of the code and from committed trees, so analysis
refuses a table that mixes code fingerprints or has rows from a dirty tree, unless told
to allow it; even then the mixture is stated in every evidence line.
"""

from dataclasses import dataclass

import pandas as pd

from barnet.experiments import ExperimentConfig
from barnet.experiments.provenance import PACKAGES, any_dirty, distinct


class AnalysisError(ValueError):
    """A stored experiment cannot be analyzed as asked."""


@dataclass(frozen=True)
class TableProvenance:
    """The commits, code fingerprints, dirtiness and versions of a table's rows.

    Parameters
    ----------
    commits
        The rows' distinct commits.
    fingerprints
        The rows' distinct code fingerprints.
    dirty
        Whether any row comes from a dirty or unknown tree.
    versions
        The package versions recorded.
    """

    commits: tuple[str, ...]
    fingerprints: tuple[str, ...]
    dirty: bool
    versions: str

    def describe(self) -> str:
        """Return the provenance for an evidence line: commits, then any mixture.

        Returns
        -------
        str
            The provenance as an evidence line states it.
        """
        commits = ", ".join(commit[:7] for commit in self.commits) or "no commit"
        parts = [f"commit{'s' if len(self.commits) > 1 else ''} {commits}"]
        if len(self.fingerprints) > 1:
            parts.append(f"{len(self.fingerprints)} code fingerprints")
        if self.dirty:
            parts.append("dirty tree")
        parts.append(self.versions)
        return ", ".join(parts)


def table_provenance(table: pd.DataFrame, *, allow_mixed: bool = False) -> TableProvenance:
    """Return the provenance of ``table``'s rows.

    Parameters
    ----------
    table
        A results table.
    allow_mixed
        Whether rows may come from several fingerprints or a dirty tree.

    Returns
    -------
    TableProvenance
        The rows' provenance.

    Raises
    ------
    AnalysisError
        Unless ``allow_mixed``, if the rows come from more than one code fingerprint or
        any row from a dirty (or unknown) tree.
    """
    fingerprints = distinct(table["code_fingerprint"])
    dirty = any_dirty(table)
    if not allow_mixed:
        if len(fingerprints) > 1:
            raise AnalysisError(f"the rows come from {len(fingerprints)} code fingerprints")
        if dirty:
            raise AnalysisError("some rows come from a dirty tree, or one outside git")
    versions = [("Python", distinct(table["python"]))]
    versions += [(package, distinct(table[f"version.{package}"])) for package in PACKAGES]
    described = ", ".join(f"{name} {'/'.join(found)}" for name, found in versions)
    return TableProvenance(distinct(table["commit"]), fingerprints, dirty, described)


def check_seeds(one: pd.DataFrame, other: pd.DataFrame, keys: list[str]) -> None:
    """Raise if rows of two tables matched on ``keys`` have different run seeds.

    Twins (exact and float, or simulated and exact) are compared run by run; matched
    runs must have drawn the same market and draws, which their run seeds identify.

    Raises
    ------
    AnalysisError
        If any matched pair of runs has different run seeds.
    """
    matched: pd.DataFrame = one[[*keys, "run_seed"]].merge(
        other[[*keys, "run_seed"]], on=keys, suffixes=("_one", "_other")
    )
    if (matched["run_seed_one"] != matched["run_seed_other"]).any():
        raise AnalysisError("matched runs have different run seeds: they drew different markets")


def twin_design(config: ExperimentConfig, *, simulation: bool = False) -> str:
    """Return ``config`` without what an exact twin may change, as JSON.

    A twin (``GLOSSARY.md``) may differ in name, replications, study and arithmetic, and
    with ``simulation`` also in its simulation block.
    """
    update: dict[str, object] = {
        "name": "twin",
        "replications": 1,
        "study": None,
        "base": config.base.model_copy(update={"arithmetic": "float"}),
    }
    if simulation:
        update["simulation"] = None
    return config.model_copy(update=update).model_dump_json()


def refuse_sampled(config: ExperimentConfig, analysis: str) -> None:
    """Raise if ``config`` has a sample: ``analysis`` treats replications as its units.

    In a sampled experiment an arm's runs at one replication are spread over the sample
    points, so arm means over replications would mix parameter values; such experiments
    are analyzed by the ``sensitivity`` study.

    Raises
    ------
    AnalysisError
        If ``config`` has a ``sample`` block.
    """
    if config.sample is not None:
        raise AnalysisError(
            f"{analysis} does not apply to a sampled experiment ({config.name!r}); "
            "use the sensitivity study"
        )


def match_keys(config: ExperimentConfig) -> list[str]:
    """Return the columns that identify a run of ``config`` among its twin's runs."""
    return [
        "grid_point",
        "sample_point",
        "replication",
        *(a.path for a in config.axis_list),
        *config.sample_paths,
    ]
