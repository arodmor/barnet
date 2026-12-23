"""Project settings: ``[tool.barnet]`` in the ``pyproject.toml`` of the project barnet runs in.

A project that uses barnet, such as a research repository, says three things there:

- ``plugins``: modules to import before a command runs, so the project registers its
  own studies and components (``register_study``, the component registries);
- ``configs``: the directory of its committed experiment configurations, which the
  catalog matches against the store;
- ``evidence``: glob patterns of the files whose evidence lines the evidence trace
  reads.

Paths are relative to the project directory. A project with no ``pyproject.toml``, or
none with a ``[tool.barnet]`` table, gets the defaults.
"""

import importlib
import sys
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

#: The file a project's settings live in, and their table.
PYPROJECT = "pyproject.toml"
TABLE = "[tool.barnet]"


class ProjectError(RuntimeError):
    """A project's settings are invalid, or one of its plugins cannot be imported."""


class ProjectSettings(BaseModel):
    """A project's barnet settings, from its ``[tool.barnet]`` table.

    Parameters
    ----------
    plugins
        Modules imported before a command runs.
    configs
        The directory of committed experiment configurations, relative to the project.
    evidence
        Glob patterns of the files the evidence trace reads, relative to the project.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plugins: tuple[str, ...] = ()
    configs: Path = Path("configs")
    evidence: tuple[str, ...] = ()


def project_settings(project: Path) -> ProjectSettings:
    r"""Return the settings of the project in directory ``project``.

    Parameters
    ----------
    project
        The project directory.

    Returns
    -------
    ProjectSettings
        Its settings; the defaults without a ``[tool.barnet]`` table.

    Raises
    ------
    ProjectError
        If its ``pyproject.toml`` cannot be parsed, or its ``[tool.barnet]`` table is
        not valid settings (an unknown key, a wrong type).

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from barnet.experiments import project_settings
    >>> project = Path(tempfile.mkdtemp())
    >>> _ = (project / "pyproject.toml").write_text(
    ...     '[tool.barnet]\nplugins = ["my_plugin"]\nevidence = ["notes/*.md"]\n'
    ... )
    >>> project_settings(project)
    ProjectSettings(plugins=('my_plugin',), configs=PosixPath('configs'), evidence=('notes/*.md',))
    """
    path = project / PYPROJECT
    if not path.is_file():
        return ProjectSettings()
    try:
        table = tomllib.loads(path.read_text()).get("tool", {}).get("barnet", {})
        return ProjectSettings.model_validate(table)
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise ProjectError(f"invalid {TABLE} settings in {path}:\n{error}") from error


def load_plugins(project: Path) -> None:
    r"""Import the plugins of the project in ``project``.

    The project directory is put on the import path first, so a plugin is a module or
    package in the project; it stays there for the rest of the process, as an imported
    plugin does. Importing a plugin twice is harmless: Python imports it once.

    Parameters
    ----------
    project
        The project directory.

    Raises
    ------
    ProjectError
        If the settings are invalid, or a plugin cannot be imported; the message names
        the module and the setting.

    Examples
    --------
    A project whose plugin registers a study:

    >>> import tempfile
    >>> from pathlib import Path
    >>> from barnet.analysis import study_named
    >>> from barnet.experiments import load_plugins
    >>> project = Path(tempfile.mkdtemp())
    >>> _ = (project / "pyproject.toml").write_text('[tool.barnet]\nplugins = ["my_studies"]\n')
    >>> _ = (project / "my_studies.py").write_text(
    ...     "from barnet.analysis import Study, register_study\n"
    ...     "register_study(Study('my-study', 'A study of my own'))\n"
    ... )
    >>> load_plugins(project)
    >>> study_named("my-study").description
    'A study of my own'
    """
    settings = project_settings(project)
    if settings.plugins:
        root = str(project.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
    for module in settings.plugins:
        try:
            importlib.import_module(module)
        except ImportError as error:
            raise ProjectError(
                f"cannot import {module!r}, listed in {TABLE} plugins of "
                f"{project / PYPROJECT}: {error}"
            ) from error
