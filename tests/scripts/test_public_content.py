"""The public export and the public-content check (scripts/public_content.py).

This file and the script name the private paths and references they look for, so
the check exempts both (``SELF_EXEMPT``).
"""

import subprocess
from pathlib import Path

import pytest

from tests.script_support import load_script

pc = load_script("public_content")

KEPT = {
    "README.md": "# barnet\n",
    "src/pkg/__init__.py": '"""A package."""\n',
    "docs/index.md": "Start here.\n",
    ".claude/skills/tdd/SKILL.md": "Red, green, refactor.\n",
    "scripts/run.sh": "#!/bin/sh\necho ok\n",
}
LEFT_OUT = {
    ".scratch/launch/spec.md": "a spec\n",
    "SESSION_START.md": "status\n",
    "PLAN.md": "plan\n",
    "TODO.md": "todo\n",
    "docs/history/old.md": "history\n",
    ".claude/CLAUDE.md": "private notes\n",
    ".github/workflows/export.yml": "name: Export\n",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    _write(root, KEPT | LEFT_OUT)
    (root / "scripts/run.sh").chmod(0o755)
    (root / "logo.png").write_bytes(bytes(range(256)) * 4)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


# The export


def test_the_export_leaves_out_exactly_the_private_paths(repo: Path, tmp_path: Path):
    out = tmp_path / "public"
    pc.export(repo, "HEAD", out)
    exported = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert exported == sorted([*KEPT, "logo.png"])
    assert set(pc.PRIVATE_PATHS) == {
        ".scratch/",
        "SESSION_START.md",
        "PLAN.md",
        "TODO.md",
        "docs/history/",
        ".claude/CLAUDE.md",
        ".github/workflows/export.yml",
    }


def test_the_export_keeps_files_byte_identical_with_their_modes(repo: Path, tmp_path: Path):
    out = tmp_path / "public"
    pc.export(repo, "HEAD", out)
    for name in [*KEPT, "logo.png"]:
        assert (out / name).read_bytes() == (repo / name).read_bytes(), name
    assert (out / "scripts/run.sh").stat().st_mode & 0o111
    assert not (out / "README.md").stat().st_mode & 0o111


def test_the_export_takes_the_named_commit_not_the_working_tree(repo: Path, tmp_path: Path):
    first = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "README.md").write_text("# changed\n")
    _git(repo, "commit", "-q", "-am", "change")
    out = tmp_path / "public"
    pc.export(repo, first, out)
    assert (out / "README.md").read_text() == "# barnet\n"


def test_a_dirty_working_tree_is_refused(repo: Path, tmp_path: Path):
    (repo / "README.md").write_text("# edited, not committed\n")
    with pytest.raises(pc.PublicContentError, match="uncommitted"):
        pc.export(repo, "HEAD", tmp_path / "public")
    assert not (tmp_path / "public").exists()


def test_an_untracked_file_also_counts_as_dirty(repo: Path, tmp_path: Path):
    (repo / "notes.md").write_text("draft\n")
    with pytest.raises(pc.PublicContentError, match="uncommitted"):
        pc.export(repo, "HEAD", tmp_path / "public")


def test_the_export_refuses_a_non_empty_output_directory(repo: Path, tmp_path: Path):
    out = tmp_path / "public"
    out.mkdir()
    (out / "stale.md").write_text("old\n")
    with pytest.raises(pc.PublicContentError, match="not empty"):
        pc.export(repo, "HEAD", out)


def test_an_exported_tree_passes_the_check(repo: Path, tmp_path: Path):
    out = tmp_path / "public"
    pc.export(repo, "HEAD", out)
    assert pc.check(out) == []


# The public-content check

CLEAN = {
    "README.md": "# barnet\n\nSee CHANGELOG.md and the C0 example.\n",
    "src/pkg/mod.py": 'COLOR = "#C0C0C0"\nRULE = "C901"\n',
    "pyproject.toml": 'select = ["C4"]\n',
}
ALLOW = (
    "# ID  path glob  # reason\n"
    "C0 *  # the neutral example conjecture ID\n"
    "C4 pyproject.toml  # ruff's flake8-comprehensions rule code\n"
)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    _write(root, CLEAN)
    (root / pc.ALLOWLIST).write_text(ALLOW)
    return root


def _rules(root: Path) -> list[str]:
    return [f.rule for f in pc.check(root)]


def test_a_clean_tree_passes(tree: Path):
    assert pc.check(tree) == []


@pytest.mark.parametrize("name", sorted(LEFT_OUT))
def test_a_private_path_fails(tree: Path, name: str):
    _write(tree, {name: "x\n"})
    assert _rules(tree) == ["private-path"]


@pytest.mark.parametrize(
    "text",
    [
        "Moved to arodmor/barnet-research.\n",
        "Kept in .scratch/handoffs.\n",
        "Read SESSION_START.md first.\n",
        "The phase in PLAN.md.\n",
        "Listed in TODO.md.\n",
        "See docs/history/HANDOFF.md.\n",
    ],
)
def test_a_reference_to_private_material_fails(tree: Path, text: str):
    _write(tree, {"docs/page.md": text})
    assert _rules(tree) == ["private-reference"]


@pytest.mark.parametrize("text", ["As C6 says.\n", "C14 at depth k.\n", "(C4a)\n", "C4 here\n"])
def test_a_conjecture_id_outside_the_allowlist_fails(tree: Path, text: str):
    _write(tree, {"docs/page.md": text})
    assert _rules(tree) == ["conjecture-id"]


def test_an_allowlist_entry_without_a_reason_fails(tree: Path):
    (tree / pc.ALLOWLIST).write_text(ALLOW + "C99 tests/*\n")
    assert _rules(tree) == ["allowlist-entry"]


def test_an_allowlist_entry_without_a_glob_fails(tree: Path):
    (tree / pc.ALLOWLIST).write_text(ALLOW + "C99  # an ID and a reason, but no path glob\n")
    assert _rules(tree) == ["allowlist-entry"]


def test_a_git_failure_is_reported_as_a_refusal(tmp_path: Path):
    with pytest.raises(pc.PublicContentError, match="git"):
        pc.export(tmp_path, "HEAD", tmp_path / "out")


def test_a_pdf_fails_by_name_or_by_content(tree: Path):
    (tree / "paper.pdf").write_bytes(b"anything")
    (tree / "figure.bin").write_bytes(b"%PDF-1.7\n...")
    assert _rules(tree) == ["pdf", "pdf"]


def test_a_file_over_the_size_limit_fails(tree: Path):
    (tree / "data.json").write_bytes(b"0" * (pc.MAX_BYTES + 1))
    (tree / "ok.json").write_bytes(b"0" * pc.MAX_BYTES)
    assert _rules(tree) == ["size"]


def test_a_binary_file_is_not_read_as_text(tree: Path):
    (tree / "logo.png").write_bytes(b"\x89PNG\r\n" + b"C6 SESSION_START.md \xff" * 10)
    assert pc.check(tree) == []


def test_a_finding_names_the_rule_and_the_location_never_the_text(
    tree: Path, capsys: pytest.CaptureFixture[str]
):
    _write(tree, {"docs/page.md": "line one\nSecret: arodmor/barnet-research and C6.\n"})
    assert pc.main(["check", str(tree)]) == 1
    out = capsys.readouterr().out
    assert "[private-reference] docs/page.md:2" in out
    assert "[conjecture-id] docs/page.md:2" in out
    assert "barnet-research" not in out
    assert "C6" not in out
    assert "Secret" not in out


def test_the_check_reads_only_tracked_files_in_a_git_repository(tree: Path):
    _git(tree, "init", "-q")
    _git(tree, "add", "-A")
    _write(tree, {"docs/_build/page.md": "C6\n"})
    assert pc.check(tree) == []


def test_the_command_exits_zero_on_a_clean_tree(tree: Path, capsys: pytest.CaptureFixture[str]):
    assert pc.main(["check", str(tree)]) == 0
    assert "clean" in capsys.readouterr().out


def test_the_export_command_reports_a_refusal(repo: Path, tmp_path: Path):
    (repo / "README.md").write_text("dirty\n")
    assert pc.main(["export", str(repo), str(tmp_path / "out")]) == 2
