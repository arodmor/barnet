"""Coverage of the per-agent intervals by the exact twin's agent table.

Stationary agents are evaluated exactly by the twin, so its agent outcomes are the truth
each simulated per-agent 95% interval should cover about 95% of the time.
"""

from pathlib import Path
from typing import Any

import pytest
from scipy.stats import binom

from barnet.analysis import AnalysisError, agent_coverage
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from tests.experiment_support import RANDOM_3X3

SIMULATION: dict[str, Any] = {
    "chains": 4,
    "initial_periods": 2_000,
    "max_periods": 2_000,
    "batches": 20,
    "target": {"metric": "trade_rate", "half_width": 1.0},
}


def _base(agents: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "agents-simulated",
        "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, None]}],
        "replications": 15,
        "seed": 21,
        "metrics": [{"kind": "rates"}],
    }
    if agents:
        data["agents"] = {"measures": [{"kind": "degree"}]}
    return data


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("store")
    base = _base()
    run_experiment(ExperimentConfig.model_validate(base | {"simulation": SIMULATION}), directory)
    run_experiment(ExperimentConfig.model_validate(base | {"name": "agents-exact"}), directory)
    return directory


def test_per_agent_intervals_cover_the_exact_values(store: Path):
    # 30 runs of random 3 x 3 markets, six agents each. Agents of one market share its
    # history, so their misses can be correlated, and the report's binomial flag is not a
    # calibrated test here. Instead, in the worst case every agent of a market misses
    # together: then the markets with a miss are binomial(30, 0.05), and Bonferroni over
    # the 8 columns bounds them; each such market costs at most its 6 agents.
    report = agent_coverage(
        load_results(store, "agents-simulated"),
        load_results(store, "agents-exact"),
        allow_mixed=True,  # tests run in a working copy
    )
    columns = {m.metric: m for m in report.metrics}
    assert set(columns) == {
        "cutoff",
        "true_cutoff",
        "cutoff_error",
        "acceptance_probability",
        "proposer_trade_probability",
        "trade_probability",
        "mean_price",
        "surplus",
    }
    assert report.without_intervals == ("proposes",)
    markets, agents_per_market = 30, 6
    worst = binom.isf(1e-6 / len(columns), markets, 0.05)
    assert all(m.compared - m.covered <= worst * agents_per_market for m in report.metrics)
    # Cutoffs come from the agents' strategies: zero-width intervals that cover exactly.
    assert columns["cutoff"].covered == columns["cutoff"].compared > 0
    assert columns["trade_probability"].compared > 0


def test_agent_coverage_needs_agent_tables(tmp_path: Path):
    base = _base(agents=False)
    run_experiment(ExperimentConfig.model_validate(base | {"simulation": SIMULATION}), tmp_path)
    run_experiment(ExperimentConfig.model_validate(base | {"name": "plain-exact"}), tmp_path)
    with pytest.raises(AnalysisError, match="agent table"):
        agent_coverage(
            load_results(tmp_path, "agents-simulated"), load_results(tmp_path, "plain-exact")
        )


def test_agent_coverage_compares_a_simulated_experiment_with_an_exact_one(store: Path):
    exact = load_results(store, "agents-exact")
    with pytest.raises(AnalysisError, match="simulated experiment with an exact one"):
        agent_coverage(exact, exact)
