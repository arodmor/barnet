"""Network drawings of markets, and stored runs rebuilt to draw them.

A drawing shows a market's bipartite network: buyers as circles, sellers as squares,
each labeled with its name. Nodes are colored by one of:

- ``submarket``: Talamàs's limit submarket (``solve_limit``), palette slots from the
  highest price down; limit dummies (in no submarket) neutral;
- ``cutoff``: the full-information cutoff rho of each agent, on a one-hue sequential ramp,
  with the value written under the node;
- ``cutoff_error``: each agent's own local cutoff at her depth (her local model, built
  with the population's local network and boundary rule) minus her full-information
  cutoff, on a diverging ramp with a neutral gray at 0, the value written under the
  node;
- an agent-level measure (any :class:`~barnet.AgentMeasure`, such as betweenness): each
  agent's value on the sequential ramp, the value written beside the node; agents where
  the measure is undefined are neutral.

With an outcome, links are drawn by trade frequency (the share of periods with a trade
on the link: width ``EDGE_BASE + EDGE_SCALE`` times the frequency over the largest), and
links that never trade are dashed.

A stored run is rebuilt from its grid point's run configuration and its run seed and
re-evaluated exactly (``Outcome.of_run``): cheap for the small markets one draws.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import networkx as nx
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from barnet.agents import FullyRational, LocalTalamas, Population
from barnet.analysis.claims import Claim, MarketSweep, Undefined, sweeps
from barnet.analysis.figure_style import (
    INK,
    MUTED,
    NAME_SIZE,
    NEUTRAL,
    PALETTE,
    VALUE_SIZE,
    AxesView,
    Width,
    legend_columns,
    new_figure,
    styled,
)
from barnet.analysis.provenance import AnalysisError, refuse_sampled, table_provenance
from barnet.analysis.summaries import Cell
from barnet.arithmetic import FLOAT
from barnet.experiments import StoredExperiment
from barnet.local_models import local_cutoffs
from barnet.market import BuyerSellerMarket, Link
from barnet.metrics import Outcome
from barnet.network_measures import AgentMeasure
from barnet.run_config import RunConfig
from barnet.talamas import solve, solve_limit

type Coloring = Literal["submarket", "cutoff", "cutoff_error"]
#: A node coloring: a named one, or any agent-level measure.
type NodeColoring = Coloring | AgentMeasure
type Layout = Literal["bipartite", "spring"]
type Position = tuple[float, float]

#: Sequential ramp (light to dark blue) for cutoffs.
SEQUENTIAL = ("#cce3fd", "#0e3d7e")
#: Diverging ramp for cutoff errors: below 0 (red), 0 (neutral gray), above 0 (blue).
DIVERGING = ("#ec4647", "#efefef", "#1b64be")
#: Edge widths: a traded link's width is EDGE_BASE + EDGE_SCALE * frequency / largest.
EDGE_BASE = 0.6
EDGE_SCALE = 3.0
NODE_SIZE = 170.0
#: Labels sit this many points from their node's center (clear of the marker).
LABEL_OFFSET = 9.0
#: Space around the drawing, as a share of its extent (plus the same in data units).
MARGIN = 0.15
DRAWING_HEIGHT = 2.4


@dataclass(frozen=True)
class NodeColors:
    """Each agent's value under a coloring (``None``: no value) and her node's color."""

    coloring: NodeColoring
    values: dict[str, float | None]
    colors: dict[str, str]


def _mix(low: str, high: str, t: float) -> str:
    """Return the color a share ``t`` of the way from ``low`` to ``high`` (sRGB)."""
    (r0, g0, b0), (r1, g1, b1) = to_rgb(low), to_rgb(high)
    return to_hex((r0 + (r1 - r0) * t, g0 + (g1 - g0) * t, b0 + (b1 - b0) * t))


def _cutoff_errors(market: BuyerSellerMarket, population: Population) -> dict[str, float]:
    if isinstance(population, FullyRational):
        return dict.fromkeys(market.agents, 0.0)
    if not isinstance(population, LocalTalamas):
        raise ValueError(
            f"cutoff errors are defined for local models, not {type(population).__name__}"
        )
    rho = solve(market).rho
    depths = population.depths(market)
    errors: dict[str, float] = {}
    for agent in market.agents:
        own = local_cutoffs(
            market, agent, depths[agent], population.local_network, population.boundary, FLOAT
        ).own
        errors[agent] = own - rho[agent]
    return errors


def _sequential(values: Mapping[str, float | None]) -> dict[str, str]:
    """Return colors on the sequential ramp from the smallest to the largest value."""
    defined = [v for v in values.values() if v is not None]
    low, high = (min(defined), max(defined)) if defined else (0.0, 0.0)
    span = high - low
    return {
        a: NEUTRAL if v is None else _mix(*SEQUENTIAL, 0.5 if span == 0 else (v - low) / span)
        for a, v in values.items()
    }


def _measure_values(market: BuyerSellerMarket, measure: AgentMeasure) -> dict[str, float | None]:
    measured = measure.values(market.network)
    values: dict[str, float | None] = {}
    for agent in market.agents:
        value = measured[agent]
        values[agent] = None if value is None else float(value)
    return values


def node_colors(
    market: BuyerSellerMarket, coloring: NodeColoring, population: Population | None = None
) -> NodeColors:
    """Return each agent's value and color under ``coloring`` (module docstring).

    Raises
    ------
    ValueError
        If ``coloring`` is ``cutoff_error`` without a ``population``, or with one that is
        neither fully rational nor of local models.
    """
    if isinstance(coloring, AgentMeasure):
        values = _measure_values(market, coloring)
        return NodeColors(coloring, values, _sequential(values))
    if coloring == "submarket":
        decomposition = solve_limit(market)
        values: dict[str, float | None] = dict.fromkeys(market.agents)
        for index, submarket in enumerate(decomposition.submarkets):
            for agent in submarket.agents:
                values[agent] = index
        colors = {
            agent: NEUTRAL if v is None or v >= len(PALETTE) else PALETTE[int(v)]
            for agent, v in values.items()
        }
        return NodeColors(coloring, values, colors)
    if coloring == "cutoff":
        rho: dict[str, float | None] = dict(solve(market).rho)
        return NodeColors(coloring, rho, _sequential(rho))
    if population is None:
        raise ValueError("cutoff errors need the population whose local models err")
    errors = _cutoff_errors(market, population)
    largest = max(abs(e) for e in errors.values())
    colors = {
        a: DIVERGING[1]
        if e == 0 or largest == 0
        else _mix(DIVERGING[1], DIVERGING[2] if e > 0 else DIVERGING[0], abs(e) / largest)
        for a, e in errors.items()
    }
    return NodeColors(coloring, dict(errors), colors)


def trade_frequencies(outcome: Outcome) -> dict[Link, float]:
    """Return the share of periods with a trade on each link that trades, by link order."""
    frequencies: dict[Link, float] = {}
    for record in outcome.trades:
        link = outcome.pair(record)
        frequencies[link] = frequencies.get(link, 0.0) + record.weight
    order = {link: i for i, link in enumerate(outcome.market.links)}
    return dict(sorted(frequencies.items(), key=lambda item: order[item[0]]))


def _bipartite(market: BuyerSellerMarket) -> dict[str, Position]:
    """Buyers in a row above sellers, ordered to keep links short (barycenters)."""
    sellers = list(market.sellers)
    buyers = list(market.buyers)
    for _ in range(2):
        rank = {s: i for i, s in enumerate(sellers)}
        buyers.sort(
            key=lambda b: (
                sum(rank[s] for s in market.neighbors(b)) / max(len(market.neighbors(b)), 1)
            )
        )
        rank = {b: i for i, b in enumerate(buyers)}
        sellers.sort(
            key=lambda s: (
                sum(rank[b] for b in market.neighbors(s)) / max(len(market.neighbors(s)), 1)
            )
        )

    def row(agents: Sequence[str], y: float) -> dict[str, Position]:
        width = max(len(market.buyers), len(market.sellers)) - 1
        offset = (width - (len(agents) - 1)) / 2
        return {a: (offset + i, y) for i, a in enumerate(agents)}

    return row(buyers, 1.0) | row(sellers, 0.0)


def _spring(market: BuyerSellerMarket, seed: int) -> dict[str, Position]:
    graph = nx.Graph()
    graph.add_nodes_from(market.agents)
    graph.add_edges_from(market.links)
    layout = nx.spring_layout(graph, seed=seed)
    return {a: (float(p[0]), float(p[1])) for a, p in layout.items()}


_TITLES: Mapping[Coloring, str] = {
    "submarket": "nodes: limit submarket",
    "cutoff": r"nodes: full-information cutoff $\rho$",
    "cutoff_error": "nodes: local minus full-information cutoff",
}


def coloring_title(coloring: NodeColoring) -> str:
    """Return the title naming a drawing's node coloring, such as ``nodes: betweenness``.

    Parameters
    ----------
    coloring
        A named coloring or an agent-level measure.

    Returns
    -------
    str
        The title.
    """
    if isinstance(coloring, AgentMeasure):
        return f"nodes: {coloring.column()}"
    return _TITLES[coloring]


def _draw_edges(
    axes: AxesView,
    market: BuyerSellerMarket,
    positions: Mapping[str, Position],
    outcome: Outcome | None,
) -> None:
    if outcome is None:
        segments = [[positions[b], positions[s]] for b, s in market.links]
        axes.add_collection(
            LineCollection(segments, colors=MUTED, linewidths=EDGE_BASE, zorder=1, gid="links")
        )
        return
    frequencies = trade_frequencies(outcome)
    top = max(frequencies.values(), default=0.0)
    traded = [[positions[b], positions[s]] for b, s in frequencies]
    widths = [EDGE_BASE + EDGE_SCALE * f / top for f in frequencies.values()]
    untraded = [[positions[b], positions[s]] for b, s in market.links if (b, s) not in frequencies]
    axes.add_collection(
        LineCollection(traded, colors=MUTED, linewidths=widths, zorder=1, gid="traded")
    )
    axes.add_collection(
        LineCollection(
            untraded,
            colors=NEUTRAL,
            linewidths=EDGE_BASE,
            linestyles="dashed",
            zorder=0,
            gid="untraded",
        )
    )


def network_figure(
    market: BuyerSellerMarket,
    *,
    outcome: Outcome | None = None,
    coloring: NodeColoring = "submarket",
    population: Population | None = None,
    layout: Layout = "bipartite",
    width: Width = "single",
    seed: int = 0,
) -> Figure:
    """Return a drawing of ``market``'s network (module docstring).

    Parameters
    ----------
    market
        The market to draw.
    outcome
        Its outcome, to draw links by trade frequency (links that never trade dashed);
        without it, every link is drawn alike.
    coloring
        ``"submarket"``, ``"cutoff"``, ``"cutoff_error"``, or an agent-level measure
        (module docstring).
    population
        The population whose local cutoffs ``"cutoff_error"`` compares; needed for that
        coloring only.
    layout
        ``"bipartite"`` (buyers above sellers) or ``"spring"`` (a force layout seeded by
        ``seed``).
    width
        ``"single"`` or ``"double"``: a single- or double-column figure.
    seed
        The seed of the spring layout.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, in barnet's figure style.

    Raises
    ------
    ValueError
        As :func:`node_colors`.
    """
    colors = node_colors(market, coloring, population)
    positions = _bipartite(market) if layout == "bipartite" else _spring(market, seed)
    with styled():
        figure, axes = new_figure(width, DRAWING_HEIGHT)
        _draw_edges(axes, market, positions, outcome)
        for side, agents, marker in (
            ("buyers", market.buyers, "o"),
            ("sellers", market.sellers, "s"),
        ):
            axes.scatter(
                [positions[a][0] for a in agents],
                [positions[a][1] for a in agents],
                c=[colors.colors[a] for a in agents],
                s=NODE_SIZE,
                marker=marker,
                edgecolors=INK,
                linewidths=0.6,
                zorder=3,
                gid=side,
            )
        for agent, xy in positions.items():
            # Names away from the links (above buyers, below sellers in two rows), values
            # to the right.
            outward = 1.0 if layout == "spring" or market.side(agent) == "buyer" else -1.0
            axes.annotate(
                agent,
                xy,
                xytext=(0.0, LABEL_OFFSET * outward),
                textcoords="offset points",
                ha="center",
                va="bottom" if outward > 0 else "top",
                fontsize=NAME_SIZE,
                color=INK,
                zorder=4,
            )
            value = colors.values[agent]
            if coloring != "submarket" and value is not None:
                axes.annotate(
                    f"{value:.3g}",
                    xy,
                    xytext=(LABEL_OFFSET, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=VALUE_SIZE,
                    color=MUTED,
                    zorder=4,
                )
        if coloring == "submarket":
            decomposition = solve_limit(market)
            handles: list[Line2D] = [
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    markerfacecolor=PALETTE[i] if i < len(PALETTE) else NEUTRAL,
                    markeredgecolor=INK,
                    label=f"price {s.price:.3g}",
                )
                for i, s in enumerate(decomposition.submarkets)
            ]
            if decomposition.dummies:
                handles.append(
                    Line2D(
                        [],
                        [],
                        marker="o",
                        linestyle="none",
                        markerfacecolor=NEUTRAL,
                        markeredgecolor=INK,
                        label="no submarket",
                    )
                )
            axes.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(0.0, 1.0),
                ncols=legend_columns([str(h.get_label()) for h in handles], 3),
            )
        else:
            axes.set_title(coloring_title(coloring), loc="left")
        xs = [x for x, _ in positions.values()]
        ys = [y for _, y in positions.values()]
        pad_x = MARGIN * (max(xs) - min(xs)) + MARGIN
        pad_y = MARGIN * (max(ys) - min(ys)) + MARGIN
        axes.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
        axes.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
        axes.set_axis_off()
    return figure


@dataclass(frozen=True)
class StoredRun:
    """A stored run rebuilt: its configuration, seed, market and exact outcome."""

    run: RunConfig
    seed: int
    market: BuyerSellerMarket
    outcome: Outcome


def stored_run(experiment: StoredExperiment, *, grid_point: int, replication: int) -> StoredRun:
    """Rebuild the run of ``grid_point`` and ``replication`` from its configuration and seed.

    Raises
    ------
    AnalysisError
        If the experiment is sampled, or has no such run.
    """
    refuse_sampled(experiment.config, "rebuilding a run by grid point")
    table = experiment.table
    rows = table[
        (~table["reference"].astype(bool))
        & (table["grid_point"] == grid_point)
        & (table["replication"] == replication)
    ]
    if rows.empty:
        raise AnalysisError(f"no run at grid point {grid_point}, replication {replication}")
    seed = int(rows.iloc[0]["run_seed"])
    point = next(p for p in experiment.config.grid() if p.index == grid_point)
    return StoredRun(
        point.run, seed, point.run.market.build(seed), Outcome.of_run(point.run, seed)
    )


def failing_sweeps(
    experiment: StoredExperiment, claim: Claim, swept: str = "population.depth"
) -> list[MarketSweep]:
    """Return the sweeps on which ``claim`` fails, in :func:`sweeps` order."""
    return [
        s
        for s in sweeps(experiment, swept)
        if not isinstance(verdict := claim(s), Undefined) and not verdict.holds
    ]


def counterexample_run(
    experiment: StoredExperiment,
    claim: Claim,
    *,
    index: int,
    arm: Cell,
    swept: str = "population.depth",
    allow_mixed: bool = False,
) -> StoredRun:
    """Rebuild the run at ``arm`` of the ``index``-th sweep on which ``claim`` fails.

    Sweeps are in :func:`sweeps` order, as the claim reports list them.

    Raises
    ------
    AnalysisError
        If there are not ``index + 1`` counterexamples, the sweep has no run at ``arm``,
        or as :func:`sweeps`.
    """
    table_provenance(experiment.table, allow_mixed=allow_mixed)
    failing = failing_sweeps(experiment, claim, swept)
    if index >= len(failing):
        raise AnalysisError(f"the claim has {len(failing)} counterexamples, not {index + 1}")
    rows = failing[index].rows
    column = rows[swept]
    mask = column.isna() if arm is None else (column == arm).fillna(value=False)
    matched = rows.loc[mask.astype(bool)]
    if matched.empty:
        raise AnalysisError(f"the counterexample has no run at {swept}={arm!r}")
    row = matched.iloc[0]
    return stored_run(
        experiment, grid_point=int(row["grid_point"]), replication=int(row["replication"])
    )
