"""Shared inputs of the experiment tests: a small random market and git repositories."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

# A 3 x 3 random bipartite market configuration; each run seed draws its own market.
RANDOM_3X3: dict[str, Any] = {
    "topology": {"kind": "random_bipartite", "n_b": 3, "n_s": 3, "link_probability": 0.6},
    "types": {"kind": "uniform"},
    "delta": 0.9,
}


def git(repository: Path, *args: str) -> None:
    """Run ``git`` in ``repository`` with a fixed test identity."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run(
        ["git", "-C", str(repository), *identity, *args], check=True, capture_output=True
    )


def make_repository(path: Path) -> Path:
    """Create a git repository at ``path`` with one committed file, ``file.txt``."""
    path.mkdir()
    git(path, "init", "-q")
    (path / "file.txt").write_text("one\n")
    git(path, "add", "file.txt")
    git(path, "commit", "-q", "-m", "one")
    return path


def record_git_state_of(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make git, wherever it runs, see ``repository`` (through git's own variables).

    Experiments record the git state of barnet's source; git's ``GIT_DIR`` and
    ``GIT_WORK_TREE`` point it at a test repository instead.
    """
    monkeypatch.setenv("GIT_DIR", str(repository / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repository))
