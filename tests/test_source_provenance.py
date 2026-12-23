"""Provenance of barnet's own source, however barnet is installed.

An installed barnet once reported the git state of whatever repository contained its
source: inside another project's ``.venv``, that project's commit. The install record
(PEP 610 ``direct_url.json``) now decides where barnet's commit comes from.
"""

import json
from pathlib import Path

import pytest

from barnet.experiments.provenance import (
    SOURCE,
    GitState,
    ProvenanceError,
    git_state,
    require_clean,
    source_state,
    state_of,
)
from tests.experiment_support import git, make_repository

COMMIT = "e5da7102e56ae224c600f6c5e079ac473a8811fe"
EDITABLE = json.dumps({"url": "file:///home/user/barnet", "dir_info": {"editable": True}})
FROM_GIT = json.dumps(
    {
        "url": "https://github.com/arodmor/barnet",
        "vcs_info": {"vcs": "git", "commit_id": COMMIT, "requested_revision": COMMIT},
    }
)
FROM_DIRECTORY = json.dumps({"url": "file:///home/user/barnet", "dir_info": {}})


@pytest.fixture
def installed_in_a_project(tmp_path: Path) -> Path:
    """barnet's source inside another project's git repository, as in its ``.venv``."""
    project = make_repository(tmp_path / "project")
    (project / ".gitignore").write_text(".venv/\n")
    git(project, "add", ".gitignore")
    git(project, "commit", "-q", "-m", "ignore the environment")
    source = project / ".venv" / "lib" / "site-packages" / "barnet"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    return source


def test_an_install_from_a_git_commit_reports_that_commit_not_the_enclosing_project(
    installed_in_a_project: Path,
):
    assert state_of(FROM_GIT, installed_in_a_project) == GitState(COMMIT, dirty=False)


@pytest.mark.parametrize("record", [None, FROM_DIRECTORY], ids=["wheel", "directory"])
def test_an_install_with_no_commit_reports_none_not_the_enclosing_project(
    installed_in_a_project: Path, record: str | None
):
    assert state_of(record, installed_in_a_project) == GitState(None, None)


def test_an_install_from_another_version_control_system_reports_no_commit(
    installed_in_a_project: Path,
):
    record = json.dumps({"url": "https://example.org/barnet", "vcs_info": {"vcs": "hg"}})
    assert state_of(record, installed_in_a_project) == GitState(None, None)


def test_an_editable_install_reports_the_checkout_including_changes(tmp_path: Path):
    checkout = make_repository(tmp_path / "barnet")
    assert state_of(EDITABLE, checkout) == git_state(checkout)
    assert state_of(EDITABLE, checkout).dirty is False
    (checkout / "file.txt").write_text("changed\n")
    assert state_of(EDITABLE, checkout).dirty is True


def test_this_test_run_reads_its_own_install_record():
    """The test suite runs on an editable install, so its state is the checkout's."""
    assert source_state() == git_state(SOURCE)


def test_require_clean_accepts_an_install_from_a_git_commit(installed_in_a_project: Path):
    require_clean(state_of(FROM_GIT, installed_in_a_project), installed_in_a_project)


def test_require_clean_refuses_an_install_with_no_commit(installed_in_a_project: Path):
    with pytest.raises(ProvenanceError, match="not installed from a git commit"):
        require_clean(state_of(None, installed_in_a_project), installed_in_a_project)


# A release installed from an index has no install record, or a directory one; its
# commit comes from the record its build wrote.

BUILT = GitState(commit="1" * 40, dirty=False)


@pytest.mark.parametrize("record", [None, FROM_DIRECTORY], ids=["wheel", "directory"])
def test_a_release_reports_the_commit_its_build_recorded(
    installed_in_a_project: Path, record: str | None
):
    assert state_of(record, installed_in_a_project, BUILT) == GitState("1" * 40, dirty=False)


def test_a_release_built_from_a_dirty_tree_is_recorded_dirty(installed_in_a_project: Path):
    dirty = GitState(commit="1" * 40, dirty=True)
    assert state_of(None, installed_in_a_project, dirty) == GitState("1" * 40, dirty=True)


def test_a_build_with_no_commit_records_none(installed_in_a_project: Path):
    unknown = GitState(commit=None, dirty=None)
    assert state_of(None, installed_in_a_project, unknown) == GitState(None, None)


def test_an_editable_or_git_install_ignores_the_build_record(tmp_path: Path):
    checkout = make_repository(tmp_path / "barnet")
    assert state_of(EDITABLE, checkout, BUILT) == git_state(checkout)
    assert state_of(FROM_GIT, checkout, BUILT) == GitState(COMMIT, dirty=False)


def test_require_clean_accepts_a_clean_release_and_refuses_a_dirty_one(
    installed_in_a_project: Path,
):
    require_clean(state_of(None, installed_in_a_project, BUILT), installed_in_a_project)
    dirty = state_of(None, installed_in_a_project, GitState("1" * 40, dirty=True))
    with pytest.raises(ProvenanceError, match="uncommitted changes"):
        require_clean(dirty, installed_in_a_project)
