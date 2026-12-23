"""The shared look of barnet's figures, and typed views of the Matplotlib calls they use.

Style: one categorical palette, assigned in a fixed order and never cycled, validated for
color-vision deficiency on a white surface (adjacent pairs: CVD ΔE ≥ 11.8, normal vision
ΔE ≥ 20.5). Four of its hues fall below 3:1 contrast on white, so every series also has
its own marker and a legend names it. Settings apply inside :func:`styled` only, never
globally.

Matplotlib's own type stubs leave most keyword arguments untyped, which strict pyright
reports at every call. The protocols below declare, with full types, exactly the calls
barnet makes; :func:`new_figure` and :func:`styled` hand out these views (``cast``, no
runtime wrapper). Add a method or keyword only when a figure needs it. Nothing checks a
protocol against Matplotlib's real signatures: the figure tests, which draw every kind
of figure, are what catch a mismatch.
"""

import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import matplotlib as mpl
import numpy as np
from matplotlib.collections import Collection
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import Formatter, FuncFormatter

#: Categorical hues in their fixed order (blue, orange, aqua, yellow, magenta, green,
#: violet, red).
PALETTE = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
#: One marker per categorical slot: identity is never color alone.
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
#: Text, axes and recessive neutral marks.
INK = "#191919"
MUTED = "#666666"
NEUTRAL = "#b3b3b3"
SURFACE = "#ffffff"
#: Figure widths in inches: one column and two columns of a journal page.
WIDTHS = {"single": 3.5, "double": 7.0}
HEIGHT = 2.6
#: Matplotlib settings for every figure, applied inside :func:`styled` only.
STYLE: dict[str, Any] = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "legend.frameon": False,
    "figure.facecolor": SURFACE,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
}

type Width = Literal["single", "double"]


class AxesView(Protocol):
    """The Axes calls barnet's figures make, fully typed."""

    def errorbar(
        self,
        x: Sequence[float],
        y: Sequence[float],
        /,
        *,
        yerr: Sequence[Sequence[float]],
        color: str,
        marker: str,
        capsize: float,
        elinewidth: float,
        label: str,
    ) -> ErrorbarContainer:
        """Draw a line with error bars."""
        ...

    def plot(
        self,
        x: Sequence[float],
        y: Sequence[float],
        /,
        *,
        color: str,
        linewidth: float,
        linestyle: str = "-",
        alpha: float = 1.0,
        zorder: float = 2,
        gid: str | None = None,
        label: str | None = None,
    ) -> list[Line2D]:
        """Draw a line."""
        ...

    def add_collection(self, collection: Collection, /) -> Collection:
        """Add a collection (of edges, for example)."""
        ...

    def scatter(
        self,
        x: Sequence[float],
        y: Sequence[float],
        /,
        *,
        c: Sequence[str],
        s: float,
        marker: str,
        edgecolors: str,
        linewidths: float,
        zorder: float,
        gid: str | None = None,
        label: str | None = None,
        alpha: float = 1.0,
    ) -> Collection:
        """Draw points."""
        ...

    def annotate(
        self,
        text: str,
        /,
        xy: tuple[float, float],
        *,
        xycoords: Literal["data", "axes fraction"] = "data",
        xytext: tuple[float, float],
        textcoords: Literal["offset points"],
        ha: str,
        va: str,
        fontsize: float,
        color: str,
        zorder: float,
    ) -> Text:
        """Write text offset (in points) from a data position."""
        ...

    def bar(
        self,
        x: Sequence[float],
        height: Sequence[float],
        /,
        *,
        width: float,
        color: str,
        edgecolor: str,
        hatch: str | None = None,
        linewidth: float = 1.0,
        zorder: float = 2,
    ) -> BarContainer:
        """Draw bars."""
        ...

    def axhspan(
        self,
        ymin: float,
        ymax: float,
        /,
        *,
        color: str,
        alpha: float,
        linewidth: float,
        zorder: float,
    ) -> Rectangle:
        """Shade a horizontal band across the axes."""
        ...

    def set_xscale(self, value: Literal["linear", "log"], /) -> None:
        """Set the x scale."""
        ...

    def axvline(
        self, x: float, /, *, color: str, linestyle: str, linewidth: float, zorder: float
    ) -> Line2D:
        """Draw a vertical line across the axes."""
        ...

    def tick_params(self, *, axis: Literal["x", "y", "both"], labelrotation: float) -> None:
        """Rotate tick labels."""
        ...

    def set_xticks(self, ticks: Sequence[float], labels: Sequence[str], /) -> object:
        """Set the x ticks and their labels."""
        ...

    def set_yticks(self, ticks: Sequence[float], labels: Sequence[str], /) -> object:
        """Set the y ticks and their labels."""
        ...

    def set_xlabel(self, label: str, /) -> Text:
        """Label the x axis."""
        ...

    def set_ylabel(self, label: str, /) -> Text:
        """Label the y axis."""
        ...

    def set_title(
        self, label: str, /, *, loc: Literal["left", "center", "right"], pad: float = 6.0
    ) -> Text:
        """Title the axes."""
        ...

    def set_axis_off(self) -> None:
        """Hide the axes (for drawings)."""
        ...

    def set_aspect(self, aspect: Literal["equal", "auto"], /) -> None:
        """Fix the aspect ratio."""
        ...

    def set_xlim(self, left: float, right: float, /) -> object:
        """Set the x range."""
        ...

    def set_ylim(self, bottom: float, top: float, /) -> object:
        """Set the y range."""
        ...

    def legend(
        self,
        *,
        handles: Sequence[Any] | None = None,
        loc: str = "best",
        bbox_to_anchor: tuple[float, float] | None = None,
        ncols: int = 1,
        title: str | None = None,
    ) -> Legend:
        """Add a legend of the labeled artists (or of ``handles``)."""
        ...

    def get_legend(self) -> Legend | None:
        """Return the legend, if any."""
        ...


class _Matplotlib(Protocol):
    """The module-level Matplotlib call barnet makes."""

    def rc_context(self, rc: Mapping[str, Any]) -> AbstractContextManager[None]:
        """Apply settings within a ``with`` block."""
        ...


#: Characters of legend text that fit across a one-column figure.
LEGEND_WIDTH = 48
#: Characters taken by a legend entry's marker and the gap after it.
LEGEND_HANDLE = 6
#: Margin, in inches, around a saved figure cropped to what is drawn.
PAD = 0.03
#: Font sizes of node names and of values written beside nodes.
NAME_SIZE = 7
VALUE_SIZE = 6


def legend_columns(labels: Sequence[str], at_most: int) -> int:
    """Return how many legend columns fit ``labels`` across a one-column figure."""
    longest = max((len(label) for label in labels), default=0) + LEGEND_HANDLE
    return max(1, min(at_most, len(labels), LEGEND_WIDTH // longest))


def legend_above(
    axes: AxesView, labels: Sequence[str], at_most: int = 3, title: str | None = None
) -> Legend:
    """Put the legend above the plot area, clear of the data, in as many columns as fit."""
    return axes.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncols=legend_columns(labels, at_most),
        title=title,
    )


def short_path(path: str) -> str:
    """Return a configuration path as shown in figures: its last field (``delta``)."""
    return path.rsplit(".", 1)[-1]


#: How figures write depth infinity (``None``); text reports write "infinity".
INFINITY = "∞"


def cells_label(cells: Mapping[str, object]) -> str:
    """Return axis cells as written in figures: ``depth=1, delta=0.9``, ``depth=∞``."""
    return ", ".join(
        f"{short_path(path)}={INFINITY if v is None else v}" for path, v in cells.items()
    )


def styled() -> AbstractContextManager[None]:
    """Return a context in which barnet's figure settings apply."""
    return cast(_Matplotlib, mpl).rc_context(STYLE)


def new_figure(width: Width, height: float = HEIGHT) -> tuple[Figure, AxesView]:
    """Return a new figure with one axes (call inside :func:`styled`)."""
    figure = Figure(figsize=(WIDTHS[width], height), layout="constrained")
    return figure, cast(AxesView, figure.add_subplot())


def new_grid(
    width: Width, rows: int, columns: int, row_height: float, *, share_y: bool | Literal["row"]
) -> tuple[Figure, list[list[AxesView]]]:
    """Return a new figure with a grid of axes, by row (call inside :func:`styled`)."""
    figure = Figure(figsize=(WIDTHS[width], row_height * rows), layout="constrained")
    grid = np.asarray(figure.subplots(rows, columns, squeeze=False, sharey=share_y), dtype=object)
    return figure, [[cast(AxesView, grid[r, c]) for c in range(columns)] for r in range(rows)]


class _FigureView(Protocol):
    """The Figure call barnet makes to write files."""

    def savefig(
        self,
        fname: Path,
        /,
        *,
        format: str,
        dpi: float,
        metadata: Mapping[str, str | None],
        bbox_inches: Literal["tight"],
        pad_inches: float,
    ) -> None:
        """Write the figure to ``fname``."""
        ...


class _PgfView(Protocol):
    """The Figure call barnet makes to write PGF (the backend takes no metadata)."""

    def savefig(
        self,
        fname: Path,
        /,
        *,
        format: str,
        bbox_inches: Literal["tight"],
        pad_inches: float,
    ) -> None:
        """Write the figure to ``fname``."""
        ...


type FigureFormat = Literal["pdf", "png", "pgf"]

#: The formats a figure is written in unless asked otherwise.
DEFAULT_FORMATS: tuple[FigureFormat, ...] = ("pdf", "png")
#: Every format the writer knows, in the order of its error messages.
FORMATS: tuple[FigureFormat, ...] = ("pdf", "png", "pgf")
#: The TeX engine that measures a PGF figure's text: the most common one, so the
#: figure compiles in any LaTeX document.
PGF_ENGINE = "pdflatex"
#: Characters barnet draws, set as LaTeX math in PGF figures: pdflatex cannot set them
#: as text, and a paper may be compiled by any engine.
LATEX_SYMBOLS = {
    "\u221e": r"$\infty$",  # infinity
    "\u03b4": r"$\delta$",
    "\u0394": r"$\Delta$",
    "\u03c7": r"$\chi$",
    "\u03c1": r"$\rho$",
}
#: Characters with a meaning in LaTeX text, escaped outside math in PGF figures (metric
#: and axis names have underscores; matplotlib's PGF output would need the reader's
#: document to load the underscore package otherwise).
LATEX_SPECIALS = {"_": r"\_", "&": r"\&", "#": r"\#"}


def _write_pdf(figure: Figure, path: Path, title: str, provenance: str) -> None:
    cast(_FigureView, figure).savefig(
        path,
        format="pdf",
        dpi=STYLE["savefig.dpi"],
        bbox_inches="tight",
        pad_inches=PAD,
        metadata={
            "Title": title,
            "Subject": provenance,
            "Creator": "barnet",
            "CreationDate": None,
            "ModDate": None,
        },
    )


def _write_png(figure: Figure, path: Path, title: str, provenance: str) -> None:
    cast(_FigureView, figure).savefig(
        path,
        format="png",
        dpi=STYLE["savefig.dpi"],
        bbox_inches="tight",
        pad_inches=PAD,
        metadata={"Title": title, "Description": provenance, "Software": "barnet"},
    )


def _latex_safe_text(text: str) -> str:
    """Escape LaTeX specials and set barnet's symbols as math in plain text."""
    for special, escaped in LATEX_SPECIALS.items():
        text = re.sub(rf"(?<!\\){re.escape(special)}", lambda _, e=escaped: e, text)
    for symbol, latex in LATEX_SYMBOLS.items():
        text = text.replace(symbol, latex)
    return text


def _latex_safe(text: str) -> str:
    """Return ``text`` with barnet's symbols as math and LaTeX specials escaped.

    Math segments (between unescaped ``$``) are left as they are, so ``$S_T$`` keeps
    its subscript.
    """
    # Splitting on the dollar signs (kept) alternates text and math, starting with text.
    parts = re.split(r"(?<!\\)(\$)", text)
    out: list[str] = []
    inside = False
    for part in parts:
        if part == "$":
            inside = not inside
            out.append(part)
        else:
            out.append(part if inside else _latex_safe_text(part))
    return "".join(out)


class LatexNotFoundError(RuntimeError):
    """A PGF figure was asked for, and LaTeX (``pdflatex``) is not installed."""


def _require_latex() -> None:
    if shutil.which(PGF_ENGINE) is None:
        raise LatexNotFoundError(
            f"writing a figure as PGF needs LaTeX: {PGF_ENGINE} was not found. Install a "
            f"LaTeX distribution with {PGF_ENGINE} and the pgf package (TeX Live or MiKTeX; "
            "on Debian or Ubuntu, texlive-latex-base, texlive-latex-recommended and "
            "texlive-pictures)"
        )


def _latex_safe_labels(formatter: Formatter) -> Callable[[float, int | None], str]:
    def label(x: float, pos: int | None) -> str:
        return _latex_safe(str(formatter(x, pos)))

    return label


def _make_latex_safe(figure: Figure) -> Callable[[], None]:
    """Set barnet's symbols in ``figure``'s texts as LaTeX math; return the undo.

    Free texts (titles, labels, legends) are changed in place. Tick labels are drawn
    anew from their axis's formatter at every draw, so each formatter is wrapped.
    """
    texts = [t for t in figure.findobj(Text) if _latex_safe(t.get_text()) != t.get_text()]
    originals = [t.get_text() for t in texts]
    for text, original in zip(texts, originals, strict=True):
        text.set_text(_latex_safe(original))
    axes_formatters = [
        (axis, axis.get_major_formatter())
        for axes in figure.axes
        for axis in (axes.xaxis, axes.yaxis)
    ]
    for axis, formatter in axes_formatters:
        axis.set_major_formatter(FuncFormatter(_latex_safe_labels(formatter)))

    def undo() -> None:
        for text, original in zip(texts, originals, strict=True):
            text.set_text(original)
        for axis, formatter in axes_formatters:
            axis.set_major_formatter(formatter)

    return undo


def _write_pgf(figure: Figure, path: Path, title: str, provenance: str) -> None:
    """Write the PGF file, then put the provenance in a comment header.

    matplotlib's PGF backend keeps no metadata, so the provenance is written as comment
    lines at the top (``%%``), which LaTeX ignores.
    """
    undo = _make_latex_safe(figure)
    try:
        with mpl.rc_context({"pgf.texsystem": PGF_ENGINE}):  # pyright: ignore[reportUnknownMemberType]  reason: matplotlib's rc_context is partly untyped
            cast(_PgfView, figure).savefig(path, format="pgf", bbox_inches="tight", pad_inches=PAD)
    finally:
        undo()
    header = f"%% barnet figure: {_one_line(title)}\n%% provenance: {_one_line(provenance)}\n"
    path.write_text(header + path.read_text())


def _one_line(text: str) -> str:
    return " ".join(text.split())


#: Each format's writer.
_WRITERS: dict[str, Callable[[Figure, Path, str, str], None]] = {
    "pdf": _write_pdf,
    "png": _write_png,
    "pgf": _write_pgf,
}


def save_figure(
    figure: Figure,
    stem: Path,
    *,
    title: str,
    provenance: str,
    formats: Sequence[FigureFormat] = DEFAULT_FORMATS,
) -> tuple[Path, ...]:
    r"""Write ``figure`` to ``stem`` in each of ``formats``, with its provenance, reproducibly.

    The same figure gives byte-identical files every time: creation dates are left out.
    Files are cropped to what is drawn (legends above the plot included), never clipped.
    Each format carries the title and the provenance: PDF in its Title and Subject, PNG
    in its Title and Description, and PGF in a comment header. A PGF figure's text is
    typeset by the LaTeX document that includes it (``\input{stem.pgf}``, with
    ``\usepackage{pgf}``), in that document's fonts. barnet's symbols (``LATEX_SYMBOLS``)
    are written as math and ``_``, ``&`` and ``#`` are escaped outside math, so barnet's
    own figures compile in a plain document; other LaTeX special characters (``%``,
    ``{``, ``^``, ...) in a label of your own must be escaped by you. PGF figures are
    measured and tested with pdflatex.

    Parameters
    ----------
    figure
        The figure to write.
    stem
        The files' path without a suffix; each format adds its own. Its directory is
        created if needed.
    title
        The figure's title, recorded in each file.
    provenance
        What produced the figure (the experiment's citation), recorded in each file.
    formats
        Any of ``"pdf"``, ``"png"`` and ``"pgf"``; by default PDF and PNG.

    Returns
    -------
    tuple of Path
        The files written, in the order of ``formats``.

    Raises
    ------
    ValueError
        If a format is unknown.
    LatexNotFoundError
        If PGF is asked for and LaTeX (pdflatex) is not installed; nothing is written.
    """
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise ValueError(f"unknown figure format {unknown[0]!r}; known: {', '.join(FORMATS)}")
    if "pgf" in formats:
        _require_latex()  # before anything is written
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for kind in formats:
        path = stem.with_suffix(f".{kind}")
        _WRITERS[kind](figure, path, title, provenance)
        written.append(path)
    return tuple(written)
