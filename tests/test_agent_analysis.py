"""An agent outcome against an agent measure; drawings colored by a measure."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.stats import pearsonr, rankdata, spearmanr

from barnet import BipartiteNetwork, BuyerSellerMarket, MarketConfig
from barnet.analysis import (
    AgentFigure,
    AgentSpec,
    AnalysisError,
    Study,
    agent_figure,
    agent_summary,
    analyze,
    cluster_ols,
    market_correlation,
    network_figure,
    register_study,
)
from barnet.analysis.agent_analysis import Correlation
from barnet.analysis.figure_style import NEUTRAL
from barnet.analysis.networks import node_colors
from barnet.analysis.plots import BINNED, POINTS
from barnet.analysis.summaries import t_interval
from barnet.experiments import ExperimentConfig, StoredExperiment, load_results, run_experiment
from barnet.network_measures import Betweenness, Eccentricity
from tests.approx import assert_close

DEPTH = "population.depth"

# --- the per-market correlation --------------------------------------------------------


def test_spearman_averages_tied_ranks():
    # Ranks of the outcome (1, 2.5, 2.5, 4) against (1, 2, 3, 4): centered (-1.5, 0, 0,
    # 1.5) and (-1.5, -0.5, 0.5, 1.5); covariance 4.5, norms sqrt(4.5) and sqrt(5).
    got = market_correlation([0.1, 0.5, 0.5, 0.9], [1.0, 2.0, 3.0, 4.0])
    assert got is not None
    assert_close(got, 4.5 / np.sqrt(4.5 * 5), 1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_correlations_match_scipy_on_constructed_data(seed: int) -> None:
    rng = np.random.default_rng(seed)
    measure = rng.integers(0, 4, size=25).astype(float)  # many ties
    outcome = 0.3 * measure + rng.normal(size=25)
    spearman = market_correlation(outcome.tolist(), measure.tolist())
    pearson = market_correlation(outcome.tolist(), measure.tolist(), "pearson")
    assert spearman is not None
    assert pearson is not None
    assert_close(spearman, float(spearmanr(outcome, measure).statistic), 1e-12)
    assert_close(pearson, float(pearsonr(outcome, measure).statistic), 1e-12)


@pytest.mark.parametrize(
    ("outcome", "measure"),
    [([1.0], [2.0]), ([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]), ([1.0, 2.0], [5.0, 5.0])],
)
def test_a_market_without_variation_has_no_correlation(
    outcome: list[float], measure: list[float]
) -> None:
    assert market_correlation(outcome, measure) is None


# --- on a stored experiment ------------------------------------------------------------


def _config(name: str = "agent-analysis", **extra: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": name,
        "seed": 11,
        "base": {
            "market": {
                "topology": {
                    "kind": "random_bipartite",
                    "n_b": 6,
                    "n_s": 6,
                    "link_probability": 0.45,
                },
                "types": {"kind": "uniform"},
                "delta": 0.9,
            },
            "population": {"kind": "local_talamas", "depth": 1},
        },
        "axes": [{"path": DEPTH, "values": [1, 2]}],
        "replications": 5,
        "metrics": [{"kind": "rates"}],
        "agents": {"measures": [{"kind": "degree"}, {"kind": "betweenness"}]},
    }
    return ExperimentConfig.model_validate(data | extra)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory: pytest.TempPathFactory) -> StoredExperiment:
    store = tmp_path_factory.mktemp("store")
    run_experiment(_config(), store)
    return load_results(store, "agent-analysis")


def _agents(experiment: StoredExperiment, depth: int) -> pd.DataFrame:
    """Return the agents of the population runs at ``depth``, with their replication."""
    table = experiment.table[~experiment.table["reference"]]
    runs = table.loc[table[DEPTH] == depth, ["run_id", "replication"]]
    return experiment.agents.merge(runs, on="run_id")


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_a_constant_column_has_no_correlation_whatever_its_rounding(method: Correlation) -> None:
    # 0.1 is not a binary fraction: the mean of [0.1] * 3 is not exactly 0.1, so the
    # centered column is not exactly zero.
    assert market_correlation([0.1] * 3, [0.0, 1.0, 2.0], method=method) is None
    assert market_correlation([0.0, 1.0, 2.0], [0.1] * 3, method=method) is None


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_per_market_correlations_match_direct_computation(
    experiment: StoredExperiment, method: Correlation
) -> None:
    summary = agent_summary(
        experiment, "cutoff_error", "betweenness", method=method, allow_mixed=True
    )
    assert [arm.arm for arm in summary.arms] == [{DEPTH: 1}, {DEPTH: 2}]
    for arm, depth in zip(summary.arms, (1, 2), strict=True):
        agents = _agents(experiment, depth)
        expected: list[float] = []
        undefined = 0
        for _, market in agents.groupby("run_id"):
            y: npt.NDArray[np.float64] = market["cutoff_error"].to_numpy(dtype=float)
            x: npt.NDArray[np.float64] = market["betweenness"].to_numpy(dtype=float)
            if np.ptp(y) == 0 or np.ptp(x) == 0:
                undefined += 1
            else:
                if method == "spearman":
                    y, x = rankdata(y), rankdata(x)
                expected.append(float(np.corrcoef(y, x)[0, 1]))
        assert arm.undefined == undefined
        assert arm.correlation is not None
        reference = t_interval(expected)
        assert arm.correlation.units == len(expected) == 5 - undefined
        assert_close(arm.correlation.estimate, reference.estimate, 1e-12)
        assert reference.low is not None
        assert arm.correlation.low is not None
        assert_close(arm.correlation.low, reference.low, 1e-12)


def test_the_pooled_slope_is_clustered_by_market(experiment: StoredExperiment):
    summary = agent_summary(experiment, "surplus", "degree", allow_mixed=True)
    agents = _agents(experiment, 1)
    fit = cluster_ols(
        agents["surplus"].astype(float).tolist(),
        [agents["degree"].astype(float).tolist()],
        agents["replication"].tolist(),
    )
    assert summary.arms[0].slope == fit.interval(1)
    assert summary.arms[0].slope.units == 5
    assert summary.arms[0].observations == len(agents) == 5 * 12
    assert sum(b.mean.units for b in summary.arms[0].bins) == len(agents)


def test_controls_enter_the_pooled_regression(experiment: StoredExperiment):
    summary = agent_summary(
        experiment, "surplus", "betweenness", controls=("degree",), allow_mixed=True
    )
    agents = _agents(experiment, 2)
    fit = cluster_ols(
        agents["surplus"].astype(float).tolist(),
        [agents["betweenness"].astype(float).tolist(), agents["degree"].astype(float).tolist()],
        agents["replication"].tolist(),
    )
    assert summary.arms[1].slope == fit.interval(1)


def test_an_experiment_without_an_agent_table_is_refused(tmp_path: Path):
    run_experiment(_config("no-agents", agents=None), tmp_path)
    with pytest.raises(AnalysisError, match="no agent table"):
        agent_summary(load_results(tmp_path, "no-agents"), "surplus", "degree", allow_mixed=True)


def test_an_absent_column_is_refused(experiment: StoredExperiment):
    with pytest.raises(AnalysisError, match="no column closeness"):
        agent_summary(experiment, "surplus", "closeness", allow_mixed=True)


def test_the_figure_draws_every_agent_and_binned_means(experiment: StoredExperiment):
    figure = agent_figure(experiment, "cutoff_error", "betweenness", bins=3, allow_mixed=True)
    (axes,) = figure.axes
    points = [c for c in axes.collections if c.get_gid() == POINTS]
    assert sum(len(c.get_offsets()) for c in points) == 2 * 5 * 12  # pyright: ignore[reportArgumentType]  reason: matplotlib stubs
    assert sum(1 for line in axes.lines if line.get_gid() == BINNED) == 2
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("betweenness", "cutoff_error")


def test_analyze_reports_and_draws_agent_specs(tmp_path: Path):
    register_study(
        Study(
            "agent-test",
            "Cutoff errors against betweenness",
            agents=(
                AgentSpec("Cutoff error and betweenness", "cutoff_error", "betweenness"),
                AgentSpec("Absent column", "cutoff_error", "closeness"),
            ),
            figures=(
                AgentFigure("cutoff_error", "betweenness", bins=3),
                AgentFigure("cutoff_error", "closeness"),
            ),
        )
    )
    store = tmp_path / "store"
    run_experiment(_config(study="agent-test"), store)
    report = analyze(
        load_results(store, "agent-analysis"),
        day=date(2026, 12, 3),
        config_path="configs/agent-analysis.json",
        allow_mixed=True,
        figures_dir=tmp_path / "figures",
    )
    assert "## Cutoff error and betweenness" in report.markdown
    assert "mean spearman" in report.markdown
    assert "(the agent table has no column closeness)" in report.markdown
    (line,) = report.evidence
    assert line.startswith(
        "2026-12-03 · simulation · Cutoff error and betweenness: cutoff_error against "
        "betweenness: population.depth 1: spearman mean "
    )
    assert "(`barnet run configs/agent-analysis.json`, R = 5, seed 11" in line
    drawn, skipped = report.figures
    assert {p.suffix for p in drawn.files} == {".pdf", ".png"}
    assert skipped.files == ()
    assert "no column closeness" in skipped.caption


# --- drawings colored by an agent measure ----------------------------------------------


def _market(link_probability: float = 0.5, seed: int = 3) -> BuyerSellerMarket:
    config = MarketConfig.model_validate(
        {
            "topology": {
                "kind": "random_bipartite",
                "n_b": 5,
                "n_s": 5,
                "link_probability": link_probability,
            },
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    return config.build(seed)


def test_a_drawing_colored_by_betweenness_renders():
    market = _market()
    figure = network_figure(market, coloring=Betweenness())
    (axes,) = figure.axes
    assert axes.get_title(loc="left") == "nodes: betweenness"
    colors = node_colors(market, Betweenness())
    values = Betweenness().values(market.network)
    assert colors.values == {a: float(v or 0) for a, v in values.items()}
    # The most central agent is darkest; ties share a color.
    largest = max(colors.values, key=lambda a: colors.values[a] or 0.0)
    assert colors.colors[largest] == "#0e3d7e"
    FigureCanvasAgg(figure).draw()


def test_agents_without_a_value_are_neutral():
    market = _market(0.15, 1)
    assert isinstance(market.network, BipartiteNetwork)
    colors = node_colors(market, Eccentricity())
    undefined = [a for a, v in colors.values.items() if v is None]
    assert undefined  # sparse: disconnected, so eccentricity is undefined
    assert all(colors.colors[a] == NEUTRAL for a in undefined)


def test_without_population_axes_one_arm_pools_every_run(tmp_path: Path):
    config = _config(
        "one-arm", axes=[{"path": "market.topology.link_probability", "values": [0.4, 0.6]}]
    )
    run_experiment(config, tmp_path)
    summary = agent_summary(
        load_results(tmp_path, "one-arm"), "surplus", "degree", allow_mixed=True
    )
    (arm,) = summary.arms
    assert arm.arm == {}
    assert arm.observations == 2 * 5 * 12


def test_an_arm_undefined_in_every_market_says_so(experiment: StoredExperiment):
    summary = agent_summary(experiment, "surplus", "degree", allow_mixed=True)
    blank = replace(summary, arms=(replace(summary.arms[0], correlation=None),))
    line = blank.evidence_line(date(2026, 12, 3), "c.json", "d")
    assert "spearman undefined in every market; pooled slope" in line


def test_bins_must_be_positive(experiment: StoredExperiment):
    with pytest.raises(AnalysisError, match="at least 1"):
        agent_summary(experiment, "surplus", "degree", bins=0, allow_mixed=True)


def test_a_group_keeps_only_its_agents(experiment: StoredExperiment):
    # A trade's price is one number for both sides, so a buyer's and a seller's
    # centrality relate to it with opposite signs: analyze one side at a time.
    summary = agent_summary(experiment, "surplus", "degree", group="seller", allow_mixed=True)
    assert summary.group == "seller"
    agents = _agents(experiment, 1)
    sellers = agents[agents["group"] == "seller"]
    fit = cluster_ols(
        sellers["surplus"].astype(float).tolist(),
        [sellers["degree"].astype(float).tolist()],
        sellers["replication"].tolist(),
    )
    assert summary.arms[0].slope == fit.interval(1)
    assert summary.arms[0].observations == len(sellers) == 5 * 6
    line = summary.evidence_line(date(2026, 12, 3), "c.json", "d")
    assert "surplus against degree (seller group only)" in line
    figure = agent_figure(experiment, "surplus", "degree", group="seller", allow_mixed=True)
    points = [c for c in figure.axes[0].collections if c.get_gid() == POINTS]
    assert sum(len(c.get_offsets()) for c in points) == 2 * 5 * 6  # pyright: ignore[reportArgumentType]  reason: matplotlib stubs


def test_an_unknown_group_is_refused(experiment: StoredExperiment):
    with pytest.raises(AnalysisError, match="no agents in group 'middlemen'"):
        agent_summary(experiment, "surplus", "degree", group="middlemen", allow_mixed=True)
