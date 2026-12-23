"""Sphinx configuration for barnet's documentation."""

import sys
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.util import logging

logger = logging.getLogger(__name__)

project = "barnet"
author = "Antonio Rodriguez-Moral"
copyright = "2026, Antonio Rodriguez-Moral"
release = package_version("barnet")
version = release

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "numpydoc",
    "sphinxcontrib.autodoc_pydantic",
    "sphinxarg.ext",
    "sphinx_design",
]

# The documentation's own pages; the agents' notes and history stay in the repository.
exclude_patterns = [
    "_build",
    "agents/**",
    "history/**",
    "notation.md",
    "**.ipynb_checkpoints",
    # The tutorials' downloadable notebooks, generated from their MyST sources.
    "tutorials/notebooks/**",
]

source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}

# MyST: Markdown pages and notebooks (myst-nb). How-to notebooks execute at every build.
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 300

# API reference.
templates_path = ["_templates"]
autosummary_generate = True
autosummary_ignore_module_all = False
autosummary_imported_members = True
# Types live in the signatures; docstrings name and describe parameters without
# repeating their types, so the two cannot drift apart.
autodoc_typehints = "signature"
autodoc_member_order = "bysource"
autodoc_inherit_docstrings = True
# pydantic models document their fields in the class docstring (Parameters); the
# extension renders the models without its own field and validator listings.
autodoc_pydantic_model_show_json = False
autodoc_pydantic_model_show_config_summary = False
autodoc_pydantic_model_show_validator_summary = False
autodoc_pydantic_model_show_field_summary = False
autodoc_pydantic_model_members = False
autodoc_pydantic_settings_show_json = False
numpydoc_show_class_members = False
numpydoc_validation_checks = {
    "all",
    "GL01",  # the summary starts on the line of the opening quotes (house style)
    "ES01",  # an extended summary is not required
    "SA01",  # See Also is not required
    "EX01",  # Examples only on the main entry points
    "PR04",  # parameter types are in the signatures, not repeated in docstrings
}
numpydoc_validation_exclude = {
    # pydantic's model settings.
    r"\.model_config$",
    # Components' build/apply overrides without a docstring of their own: they inherit
    # their base class's, which the reference shows, but numpydoc validates only an
    # object's own. The bases and the overrides with their own docstrings are validated.
    r"^barnet\.(networks\.)?(?!(Topology|TypeAssignment|Population|LocalNetwork"
    r"|BoundaryRule|SidesRule|NetworkMeasure|AgentMeasure|AgentOutcome|MarketConfig"
    r"|ExplicitStrategies)\.)\w+\.(build|build_counted|apply|columns|column|values)$",
    # A Protocol's and an Enum's synthetic signatures (*args, **kwargs; *values).
    r"^barnet\.(Agent|PeriodEnd)$",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "networkx": ("https://networkx.org/documentation/stable", None),
}

html_theme = "pydata_sphinx_theme"
html_title = "barnet"
html_theme_options = {
    "github_url": "https://github.com/arodmor/barnet",
    "navigation_depth": 3,
    "show_toc_level": 2,
}

# While the repository is private, its own links resolve only for signed-in readers.
# The launch removes this exception.
linkcheck_ignore = [r"https://github\.com/arodmor/barnet.*"]


def _scripts(app: Sphinx) -> Path:
    """Put the repository's scripts/ on the import path, and return it."""
    scripts = Path(app.confdir).parent / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    return scripts


def _generate_pages(app: Sphinx) -> None:
    """Write the pages and files that come from code, before Sphinx reads the sources.

    The configuration reference and its schema, and each tutorial's downloadable
    notebook.
    """
    _scripts(app)
    import config_reference  # noqa: PLC0415  reason: scripts/ is on the path only now
    import docs_tutorials  # noqa: PLC0415  reason: scripts/ is on the path only now

    source = Path(app.srcdir)
    config_reference.write(source / "reference")
    docs_tutorials.write_notebooks(source / "tutorials", source / "tutorials" / "notebooks")


def _check_tutorial_budget(app: Sphinx, env: BuildEnvironment) -> None:
    """Warn (an error under -W) for every tutorial over its execution budget."""
    _scripts(app)
    import docs_tutorials  # noqa: PLC0415  reason: scripts/ is on the path only now

    if not hasattr(env, "nb_metadata"):
        # myst-nb keeps execution data there; without it the budget cannot be checked.
        logger.warning("no notebook execution data (myst-nb's env.nb_metadata) to check")
        return
    metadata: dict[str, dict[str, Any]] = env.nb_metadata  # pyright: ignore[reportAttributeAccessIssue]  reason: set by myst-nb
    runtimes = {
        name: (data.get("exec_data") or {}).get("runtime") for name, data in metadata.items()
    }
    for message in docs_tutorials.over_budget(runtimes):
        logger.warning(message)


def setup(app: Sphinx) -> None:
    """Generate pages from code before reading, and check the tutorials' budget after."""
    app.connect("builder-inited", _generate_pages)
    app.connect("env-check-consistency", _check_tutorial_budget)
