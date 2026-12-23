"""Provenance: what code, from which commit, with which packages, produced a run.

Clock and git reads happen here and in the runner, never in the model code
(``scientific-code``, Reproducibility).
"""

import hashlib
import importlib
import json
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any

import pandas as pd

import barnet

#: The packages whose versions every run records.
PACKAGES = ("barnet", "numpy", "networkx", "pydantic", "sympy", "pandas", "pyarrow")
SOURCE = Path(barnet.__file__).parent


class ProvenanceError(RuntimeError):
    """A run was asked to come from a clean commit and cannot."""


def code_fingerprint(source: Path = SOURCE) -> str:
    """Return the SHA-256 of barnet's source files: their paths and contents, sorted.

    Any change to the package's code changes it; docs and tests do not.

    Parameters
    ----------
    source
        The package directory; by default barnet's own.

    Returns
    -------
    str
        The fingerprint, a hex digest.
    """
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class GitState:
    """The commit of a working tree and whether its tracked files have changes.

    Both are ``None`` outside a git repository.
    """

    commit: str | None
    dirty: bool | None


def git_state(repository: Path) -> GitState:
    """Return the git state of the working tree that contains ``repository``."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repository), *args], capture_output=True, text=True, check=False
        )

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return GitState(None, None)
    status = git("status", "--porcelain", "--untracked-files=no")
    return GitState(head.stdout.strip(), bool(status.stdout.strip()))


def state_of(install_record: str | None, source: Path, build: GitState | None = None) -> GitState:
    """Return the git state of barnet's own source, given its install record.

    ``install_record`` is the PEP 610 ``direct_url.json`` of the installed barnet
    (``None`` if it has none), and ``build`` the record its build wrote
    (:func:`build_record`).
    - An editable install runs from a checkout, whose git state (commit, and whether
      tracked files changed) is that of ``source``.
    - An install from a git commit records that commit, and its files are that commit's.
    - Any other install (a release from an index, a directory copied in) has the commit
      and dirty flag of its ``build`` record, or none without one. Its source may sit
      inside an unrelated git repository, such as the ``.venv`` of the project that
      uses barnet, whose state is never taken as barnet's.
    """
    record: dict[str, Any] = {} if install_record is None else json.loads(install_record)
    directory: dict[str, Any] = record.get("dir_info", {})
    if directory.get("editable") is True:
        return git_state(source)
    vcs: dict[str, Any] = record.get("vcs_info", {})
    commit = vcs.get("commit_id")
    if vcs.get("vcs") == "git" and isinstance(commit, str) and commit:
        return GitState(commit, dirty=False)
    if build is not None:
        return GitState(build.commit, build.dirty)
    return GitState(None, None)


def build_record() -> GitState | None:
    """Return the record the build of the running barnet wrote, or ``None`` without one.

    A build writes ``barnet/_build.py`` (``scripts/build_record.py``): the commit it came
    from and whether the tree was dirty, both ``None`` if the build had no git checkout.

    Raises
    ------
    ProvenanceError
        If the record exists but is malformed (a commit that is not a string, a dirty
        flag that is not a bool), rather than reading it as "no commit".
    """
    try:
        module = importlib.import_module("barnet._build")
    except ImportError:
        return None
    commit, dirty = getattr(module, "commit", None), getattr(module, "dirty", None)
    if not isinstance(commit, str | None) or not isinstance(dirty, bool | None):
        raise ProvenanceError(
            f"malformed build record barnet._build: commit {commit!r}, dirty {dirty!r}"
        )
    return GitState(commit, dirty)


def source_state() -> GitState:
    """Return the git state of the barnet that is running (see :func:`state_of`)."""
    try:
        record = distribution("barnet").read_text("direct_url.json")
    except PackageNotFoundError:
        record = None
    return state_of(record, SOURCE, build_record())


def require_clean(state: GitState, repository: Path) -> None:
    """Raise unless ``state`` is a commit with no uncommitted changes to tracked files.

    Raises
    ------
    ProvenanceError
        If no commit is known (``repository`` is not in a git repository and barnet
        was not installed from a git commit), or the tree is dirty.
    """
    if state.commit is None:
        raise ProvenanceError(
            f"{repository} is not in a git repository and barnet was not installed "
            "from a git commit, so no commit can be recorded"
        )
    if state.dirty:
        raise ProvenanceError(f"the working tree of {repository} has uncommitted changes")


def environment() -> dict[str, str]:
    """Return the Python version and every recorded package's version, as columns."""
    columns = {"python": platform.python_version()}
    columns |= {f"version.{package}": version(package) for package in PACKAGES}
    return columns


def any_dirty(table: pd.DataFrame) -> bool:
    """Whether any row of a results table comes from a dirty tree (or an unknown one)."""
    return bool(table["dirty"].fillna(True).astype(bool).any())


def distinct(column: "pd.Series[str]") -> tuple[str, ...]:
    """Return the distinct values of a results-table column, sorted, missing ones left out."""
    return tuple(sorted({str(value) for value in column.dropna()}))
