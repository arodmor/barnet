"""Network drawings of markets, and stored runs rebuilt for them."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from matplotlib.collections import Collection, LineCollection, PathCollection
from matplotlib.colors import to_hex

from barnet.agents import ExplicitStrategies, FullyRational, LocalTalamas
from barnet.analysis import AnalysisError, check_sweeps
from barnet.analysis.figure_style import PALETTE
from barnet.analysis.networks import (
    DIVERGING,
    counterexample_run,
    network_figure,
    node_colors,
    stored_run,
    trade_frequencies,
)
from barnet.arithmetic import EXACT
from barnet.examples import talamas_w
from barnet.local_models import InducedSubgraph, Truncation, local_cutoffs
from barnet.metrics import Outcome, price_mean, rates
from barnet.run_config import RunConfig
from barnet.talamas import solve
from tests.plot_support import constant_trade_rate, experiment_of

W = talamas_w(delta=0.95).build(run_seed=0)


def _outcome(population: FullyRational | LocalTalamas) -> Outcome:
    run = RunConfig.model_validate(
        {"market": talamas_w(delta=0.95).model_dump(mode="json"), "population": population}
    )
    return Outcome.of_run(run, 0)


def _collection(figure_axes: list[Collection], gid: str) -> Collection:
    (found,) = [c for c in figure_axes if c.get_gid() == gid]
    return found


def test_nodes_are_colored_by_limit_submarket():
    # Market W: {b1, s1} at price 50, then {b2, b3, s2} at about 40 (Talamas 2019,
    # Example 1.1); submarkets take palette slots from the highest price down.
    colors = node_colors(W, "submarket")
    assert colors.values == {"b1": 0, "s1": 0, "b2": 1, "b3": 1, "s2": 1}
    assert colors.colors["b1"] == PALETTE[0]
    assert colors.colors["b3"] == PALETTE[1]
    figure = network_figure(W, coloring="submarket")
    collections = list(figure.axes[0].collections)
    buyers = _collection(collections, "buyers")
    assert isinstance(buyers, PathCollection)
    faces = np.asarray(buyers.get_facecolor(), dtype=np.float64)
    drawn = [to_hex((float(r), float(g), float(b), float(a))) for r, g, b, a in faces]
    assert drawn == [PALETTE[0], PALETTE[1], PALETTE[1]]  # b1, b2, b3


def test_cutoffs_are_the_full_information_cutoffs():
    colors = node_colors(W, "cutoff")
    equilibrium = solve(W)
    for agent, rho in equilibrium.rho.items():
        value = colors.values[agent]
        assert value is not None
        assert abs(value - rho) < 1e-12


def test_cutoff_errors_are_zero_at_full_rationality():
    colors = node_colors(W, "cutoff_error", FullyRational())
    assert set(colors.values.values()) == {0.0}
    assert set(colors.colors.values()) == {DIVERGING[1]}


def test_cutoff_errors_at_depth_1_match_the_local_models():
    # Each agent's own local cutoff minus her full-information cutoff, recomputed here
    # in exact arithmetic (an independent path from the float drawing).
    population = LocalTalamas(depth=1)
    colors = node_colors(W, "cutoff_error", population)
    rho = solve(W, arithmetic="exact").rho
    for agent in W.agents:
        own = local_cutoffs(W, agent, 1, InducedSubgraph(), Truncation(), EXACT).own
        value = colors.values[agent]
        assert value is not None
        # Float against exact solves of cutoffs near 50: rounding is about 1e-13.
        assert abs(value - float(own - rho[agent])) < 1e-9
    # b3 is the one agent whose depth-1 model errs on Market W (by -12.3 at delta 0.95).
    assert abs(colors.values["b3"] or 0.0) > 1.0


def test_edges_follow_trade_frequencies_and_untraded_links_are_dashed():
    # Depth 1 on Market W: b3 trades with no one, so b3's two links are untraded.
    outcome = _outcome(LocalTalamas(depth=1))
    frequencies = trade_frequencies(outcome)
    assert set(frequencies) == {("b1", "s1"), ("b2", "s2")}
    assert abs(sum(frequencies.values()) - rates(outcome).trade) < 1e-12
    figure = network_figure(W, outcome=outcome)
    collections = list(figure.axes[0].collections)
    traded = _collection(collections, "traded")
    untraded = _collection(collections, "untraded")
    assert isinstance(traded, LineCollection)
    assert isinstance(untraded, LineCollection)
    assert len(traded.get_segments()) == 2
    assert len(untraded.get_segments()) == 2
    # A more frequent link is drawn wider, and every traded link wider than the untraded
    # ones (an ordering, not the width formula).
    widths: list[float] = np.atleast_1d(
        np.asarray(traded.get_linewidth(), dtype=np.float64)
    ).tolist()
    by_frequency = sorted(zip(frequencies.values(), widths, strict=True))
    assert all(a[1] <= b[1] for a, b in itertools.pairwise(by_frequency))
    dashed = np.atleast_1d(np.asarray(untraded.get_linewidth(), dtype=np.float64)).tolist()
    assert min(widths) > max(dashed)


def test_a_spring_layout_is_reproducible():
    first = network_figure(W, layout="spring", seed=3)
    second = network_figure(W, layout="spring", seed=3)
    for gid in ("buyers", "sellers"):
        a = _collection(list(first.axes[0].collections), gid)
        b = _collection(list(second.axes[0].collections), gid)
        assert isinstance(a, PathCollection)
        assert isinstance(b, PathCollection)
        assert a.get_offsets().tolist() == b.get_offsets().tolist()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  reason: Matplotlib's untyped offsets


def test_a_stored_run_is_rebuilt_from_its_configuration_and_seed(tmp_path: Path):
    experiment = experiment_of(tmp_path)
    row = experiment.table[
        (~experiment.table["reference"])
        & (experiment.table["grid_point"] == 0)
        & (experiment.table["replication"] == 3)
    ].iloc[0]
    run = stored_run(experiment, grid_point=0, replication=3)
    assert run.seed == int(row["run_seed"])
    assert rates(run.outcome).trade == row["trade_rate"]
    mean = price_mean(run.outcome)
    assert (mean is None and row["price_mean"] != row["price_mean"]) or mean == row["price_mean"]
    with pytest.raises(AnalysisError, match="no run"):
        stored_run(experiment, grid_point=0, replication=99)


def test_a_counterexample_is_selected_by_claim_and_index(tmp_path: Path):
    experiment = experiment_of(tmp_path)
    report = check_sweeps(
        experiment,
        constant_trade_rate,
        conjecture="test",
        description="constant",
        allow_mixed=True,
    )
    first = report.counterexamples[0]
    run = counterexample_run(experiment, constant_trade_rate, index=0, arm=1, allow_mixed=True)
    assert run.seed == first.run_seed
    assert run.run.population.model_dump()["depth"] == 1
    with pytest.raises(AnalysisError, match="counterexample"):
        counterexample_run(
            experiment,
            constant_trade_rate,
            index=len(report.counterexamples),
            arm=1,
            allow_mixed=True,
        )


def test_without_an_outcome_every_link_is_drawn_alike():
    figure = network_figure(W, coloring="cutoff")
    links = _collection(list(figure.axes[0].collections), "links")
    assert isinstance(links, LineCollection)
    assert len(links.get_segments()) == len(W.links)


def test_cutoff_errors_need_the_population():
    with pytest.raises(ValueError, match="need the population"):
        node_colors(W, "cutoff_error")


def test_a_counterexample_needs_a_run_at_the_arm(tmp_path: Path):
    experiment = experiment_of(tmp_path)
    with pytest.raises(AnalysisError, match=r"no run at population\.depth=3"):
        counterexample_run(experiment, constant_trade_rate, index=0, arm=3, allow_mixed=True)


def test_cutoff_errors_refuse_populations_without_local_models():
    strategies = ExplicitStrategies.model_validate(
        {"strategies": {a: {"cutoff": 0.0} for a in W.agents}}
    )
    with pytest.raises(ValueError, match="defined for local models"):
        node_colors(W, "cutoff_error", strategies)
