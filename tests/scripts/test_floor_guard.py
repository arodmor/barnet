"""Behavior of the CONSTRAINTS.md floor guard against real git repositories."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[2] / "scripts" / "floor_guard.py"

CONSTRAINTS = """\
# Constraints

## Enforced with numbers

| Dimension | Rule | Checked by |
|-----------|------|------------|
| Coverage | Line and branch coverage >= 90% | pytest --cov |
| Test time | Full suite at most 90 s | make check |
"""


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "CONSTRAINTS.md").write_text(CONSTRAINTS)
    (tmp_path / "pkg.py").write_text("def f() -> int:\n    return 1\n")
    (tmp_path / "test_pkg.py").write_text(
        "def test_f():\n    assert f() == 1\n    assert f() > 0\n"
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "checkout", "-q", "-b", "work")
    return tmp_path


def _run(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GUARD), "--base", "main", "--repo", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )


def _edit(repo: Path, name: str, old: str, new: str) -> None:
    path = repo / name
    path.write_text(path.read_text().replace(old, new))


def test_clean_change_passes(repo: Path) -> None:
    _edit(repo, "pkg.py", "return 1", "return 2 - 1")
    result = _run(repo)
    assert result.returncode == 0
    assert "clean" in result.stdout


def test_suppression_without_reason_is_flagged(repo: Path) -> None:
    _edit(repo, "pkg.py", "return 1", "return 1  # type: ignore")
    result = _run(repo)
    assert result.returncode == 1
    assert "[silenced-checker-without-reason] pkg.py:2" in result.stderr


def test_suppression_with_reason_passes(repo: Path) -> None:
    _edit(repo, "pkg.py", "return 1", "return 1  # type: ignore[misc]  reason: stub lib")
    assert _run(repo).returncode == 0


def test_findings_never_echo_the_line(repo: Path) -> None:
    _edit(repo, "pkg.py", "return 1", "return 1  # noqa SECRETVALUE")
    assert "SECRETVALUE" not in _run(repo).stderr


def test_untracked_file_with_unfinished_work_is_flagged(repo: Path) -> None:
    (repo / "new.py").write_text("def g() -> int:\n    raise NotImplementedError\n")
    result = _run(repo)
    assert result.returncode == 1
    assert "[unfinished-work] new.py:2" in result.stderr


def test_added_skip_is_flagged(repo: Path) -> None:
    _edit(repo, "test_pkg.py", "def test_f", "@pytest.mark.skip\ndef test_f")
    assert "[test-made-easier]" in _run(repo).stderr


def test_deleted_test_file_is_flagged(repo: Path) -> None:
    _git(repo, "rm", "-q", "test_pkg.py")
    assert "[test-deleted] test_pkg.py" in _run(repo).stderr


def test_net_assertion_loss_is_flagged(repo: Path) -> None:
    _edit(repo, "test_pkg.py", "    assert f() > 0\n", "")
    assert "[assertions-removed] test_pkg.py (net -1)" in _run(repo).stderr


def test_rewritten_assertion_is_not_flagged(repo: Path) -> None:
    _edit(repo, "test_pkg.py", "assert f() > 0", "assert f() >= 1")
    assert _run(repo).returncode == 0


def test_loosened_minimum_is_flagged(repo: Path) -> None:
    _edit(repo, "CONSTRAINTS.md", ">= 90%", ">= 80%")
    assert "[threshold-loosened]" in _run(repo).stderr


def test_loosened_maximum_is_flagged(repo: Path) -> None:
    _edit(repo, "CONSTRAINTS.md", "at most 90 s", "at most 120 s")
    assert "[threshold-loosened]" in _run(repo).stderr


def test_tightened_threshold_passes(repo: Path) -> None:
    _edit(repo, "CONSTRAINTS.md", ">= 90%", ">= 95%")
    assert _run(repo).returncode == 0


def test_removed_rule_is_flagged(repo: Path) -> None:
    _edit(repo, "CONSTRAINTS.md", "| Test time | Full suite at most 90 s | make check |\n", "")
    assert "[rule-removed]" in _run(repo).stderr


def test_new_exception_row_is_flagged(repo: Path) -> None:
    path = repo / "CONSTRAINTS.md"
    row = "| E1 | coverage | src/x.py | slow | ARM | 2027-01-01 |"
    path.write_text(path.read_text() + f"\n{row}\n")
    assert "[new-exception]" in _run(repo).stderr


def test_ignored_path_is_exempt(repo: Path) -> None:
    (repo / ".floorguardignore").write_text("vendored/*\n")
    (repo / "vendored").mkdir()
    (repo / "vendored" / "lib.py").write_text("x = 1  # noqa\n")
    assert _run(repo).returncode == 0


def test_outside_a_repository_exits_2(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.returncode == 2
    assert "cannot run" in result.stderr


def test_except_pass_over_two_lines_is_flagged(repo: Path) -> None:
    (repo / "new.py").write_text(
        "def g() -> None:\n    try:\n        g()\n    except ValueError:\n"
        "        pass  # reason: not a reason for a silent fallback\n"
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "[unfinished-work] new.py:5" in result.stderr
