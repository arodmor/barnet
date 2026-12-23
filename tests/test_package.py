"""The barnet package as installed in the project environment."""

import tomllib
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

from packaging.version import Version

import barnet

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_the_version_comes_from_git_through_the_package_metadata():
    """The version is dynamic (hatch-vcs: git tags), and barnet reports the installed one."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    assert "version" not in project
    assert "version" in project["dynamic"]
    assert barnet.__version__ == version("barnet")
    assert str(Version(barnet.__version__)) == barnet.__version__


def test_package_declares_that_it_ships_type_information():
    assert files("barnet").joinpath("py.typed").is_file()
