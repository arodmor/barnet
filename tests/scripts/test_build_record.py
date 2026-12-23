"""The build hook that records the commit a barnet build comes from."""

import sys
from pathlib import Path
from types import ModuleType

import pytest

from barnet.experiments.provenance import GitState, ProvenanceError, build_record
from tests.experiment_support import git, make_repository
from tests.script_support import load_script


def _hook() -> ModuleType:
    return load_script("build_record")


def _checkout(path: Path) -> Path:
    """A git checkout of a package laid out like barnet (``src/barnet``)."""
    root = make_repository(path)
    (root / "src" / "barnet").mkdir(parents=True)
    (root / "src" / "barnet" / "__init__.py").write_text("")
    (root / ".gitignore").write_text("src/barnet/_build.py\n")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "package")
    return root


def test_a_clean_checkout_records_its_commit_clean(tmp_path: Path):
    root = _checkout(tmp_path / "barnet")
    commit, dirty = _hook().checkout_state(root)
    assert commit is not None
    assert len(commit) == 40
    assert dirty is False


def test_changes_to_tracked_files_make_the_record_dirty(tmp_path: Path):
    root = _checkout(tmp_path / "barnet")
    (root / "file.txt").write_text("changed\n")
    assert _hook().checkout_state(root)[1] is True


def test_a_package_inside_another_repository_is_not_a_checkout(tmp_path: Path):
    enclosing = make_repository(tmp_path / "project")
    unpacked = enclosing / "build" / "barnet-0.1.0"
    (unpacked / "src" / "barnet").mkdir(parents=True)
    assert _hook().checkout_state(unpacked) is None
    assert _hook().checkout_state(tmp_path / "nowhere") is None


def test_the_record_is_written_from_a_checkout_and_kept_without_one(tmp_path: Path):
    hook = _hook()
    root = _checkout(tmp_path / "barnet")
    hook.write_record(root)
    record = (root / "src" / "barnet" / "_build.py").read_text()
    assert "commit = '" in record
    assert "dirty = False" in record
    # An unpacked sdist has no git: it keeps the record it carries.
    unpacked = tmp_path / "unpacked"
    (unpacked / "src" / "barnet").mkdir(parents=True)
    (unpacked / "PKG-INFO").write_text("Metadata-Version: 2.4\nName: barnet\n")
    (unpacked / "src" / "barnet" / "_build.py").write_text(record)
    hook.write_record(unpacked)
    assert (unpacked / "src" / "barnet" / "_build.py").read_text() == record


def test_a_build_with_neither_git_nor_a_record_writes_no_commit(tmp_path: Path):
    unpacked = tmp_path / "unpacked"
    (unpacked / "src" / "barnet").mkdir(parents=True)
    _hook().write_record(unpacked)
    record = (unpacked / "src" / "barnet" / "_build.py").read_text()
    assert "commit = None" in record
    assert "dirty = None" in record


def test_barnet_reads_the_record_its_build_wrote(monkeypatch: pytest.MonkeyPatch):
    built = ModuleType("barnet._build")
    built.__dict__.update(commit="2" * 40, dirty=False)
    monkeypatch.setitem(sys.modules, "barnet._build", built)
    assert build_record() == GitState("2" * 40, dirty=False)


def test_without_a_record_barnet_reads_none(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "barnet._build", None)
    assert build_record() is None


def test_a_malformed_record_is_an_error_not_a_missing_commit(monkeypatch: pytest.MonkeyPatch):
    built = ModuleType("barnet._build")
    built.__dict__.update(commit=40, dirty="no")
    monkeypatch.setitem(sys.modules, "barnet._build", built)
    with pytest.raises(ProvenanceError, match="malformed build record"):
        build_record()


def test_a_copied_source_tree_does_not_keep_a_stale_record(tmp_path: Path):
    """Without git, only an unpacked sdist (it has PKG-INFO) keeps the record it carries."""
    copied = tmp_path / "copied"
    (copied / "src" / "barnet").mkdir(parents=True)
    (copied / "src" / "barnet" / "_build.py").write_text("commit = 'stale'\ndirty = False\n")
    _hook().write_record(copied)
    assert "commit = None" in (copied / "src" / "barnet" / "_build.py").read_text()
