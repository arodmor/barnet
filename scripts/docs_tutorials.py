"""The tutorials' downloadable notebooks and their time budget.

The tutorials are MyST notebooks in ``docs/tutorials/``, executed at every docs build.
``docs/conf.py`` calls :func:`write_notebooks` before Sphinx reads the sources, so each
tutorial page can offer a Jupyter notebook to download (without outputs: the reader
runs it), and :func:`over_budget` once they have run, so a tutorial that takes longer
than its budget fails the build.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jupytext  # pyright: ignore[reportMissingTypeStubs]  reason: jupytext ships no types

#: The most a tutorial may take to execute, in seconds.
BUDGET_SECONDS = 60
#: The section of the site whose pages have a budget.
SECTION = "tutorials/"


def write_notebooks(sources: Path, out: Path) -> list[Path]:
    """Write a ``.ipynb`` of every tutorial in ``sources`` into ``out``.

    A tutorial is a MyST notebook other than the section's ``index.md``; its front matter
    declares a full Jupyter kernelspec (name, display name and language), which the
    notebook keeps. The notebooks keep every code cell, the hidden setup cell included,
    so a download runs as written.

    Parameters
    ----------
    sources
        The tutorials' directory.
    out
        Where to write the notebooks; created if needed.

    Returns
    -------
    list of Path
        The notebooks written, in the tutorials' order.
    """
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for source in sorted(sources.glob("*.md")):
        if source.name == "index.md":
            continue
        notebook: Any = jupytext.read(source, fmt="md:myst")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  reason: jupytext ships no types
        target = out / f"{source.stem}.ipynb"
        jupytext.write(notebook, target, fmt="ipynb")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  reason: jupytext ships no types
        written.append(target)
    return written


def over_budget(runtimes: Mapping[str, float | None], budget: float = BUDGET_SECONDS) -> list[str]:
    """Return a message for every tutorial that took longer than ``budget`` to execute.

    Parameters
    ----------
    runtimes
        Each page's execution time in seconds, by document name; ``None`` if it did not
        run (it was not changed since the last build).
    budget
        The most a tutorial may take, in seconds.

    Returns
    -------
    list of str
        One message per tutorial over the budget; pages outside the tutorials are
        ignored.
    """
    return [
        f"{name} took {runtime:g} s to execute; the budget is {budget:g} s"
        for name, runtime in sorted(runtimes.items())
        if name.startswith(SECTION) and runtime is not None and runtime > budget
    ]
