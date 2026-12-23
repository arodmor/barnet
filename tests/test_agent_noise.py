"""The agent analysis allows for simulation noise: the noise share and refusals."""

import math
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from barnet.analysis import (
    AgentFigure,
    AnalysisError,
    Study,
    agent_figure,
    agent_summary,
    analyze,
    register_study,
)
from barnet.experiments import ExperimentConfig, StoredExperiment, load_results, run_experiment
from barnet.experiments.store import AGENT_INTERVAL_COLUMNS
from tests.experiment_support import RANDOM_3X3

#: The false-failure rate of a statistical assertion (scientific-code skill).
FALSE_FAILURE = 1e-6


def _simulation(periods: int) -> dict[str, Any]:
    return {
        "chains": 2,
        "initial_periods": periods,
        "max_periods": periods,
        "batches": 10,
        "target": {"metric": "trade_rate", "half_width": 1.0},
    }


def _config(name: str, replications: int = 12, **extra: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": name,
        "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
        "replications": replications,
        "seed": 31,
        "metrics": [{"kind": "rates"}],
        "agents": {"measures": [{"kind": "degree"}]},
    }
    return ExperimentConfig.model_validate(data | extra)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("store")
    run_experiment(_config("short", simulation=_simulation(500)), directory)
    run_experiment(_config("long", simulation=_simulation(8_000)), directory)
    run_experiment(_config("exact"), directory)
    run_experiment(_config("many", replications=60), directory)
    return directory


def _summary(experiment: StoredExperiment, outcome: str, measure: str, **kw: Any):
    return agent_summary(experiment, outcome, measure, allow_mixed=True, **kw)


def test_an_exact_experiment_has_no_noise_share(store: Path):
    summary = _summary(load_results(store, "exact"), "trade_probability", "degree")
    assert summary.arms[0].noise_share is None
    assert "noise share" not in summary.evidence_line(pd.Timestamp(0).date(), "x.json", "test")


def test_the_noise_share_falls_with_the_periods_simulated(store: Path):
    short = _summary(load_results(store, "short"), "trade_probability", "degree")
    long = _summary(load_results(store, "long"), "trade_probability", "degree")
    share_short, share_long = short.arms[0].noise_share, long.arms[0].noise_share
    assert share_short is not None
    assert share_long is not None
    # The share is noise / (signal + noise), so its odds share / (1 - share) are noise
    # over signal. The two experiments play the same markets (same seeds), so the signal
    # is the same, and a pooled estimate's variance falls like 1 / periods: 16 times the
    # periods divides the odds by about 16. Each odds' noise is a mean of squared
    # batch-means standard errors, with 2 x 10 - 2 = 18 degrees of freedom per agent;
    # over 12 markets, even with a market's agents perfectly correlated, its relative
    # standard error is at most sqrt(2 / (18 x 12)) = 0.096, so the log of the ratio of
    # two of them has standard deviation at most 0.14, and a cut to a quarter of the
    # expected 16 (log 4 = 1.39 short) is 10 of them away, room left for the short
    # run's batch-length bias.
    odds_short = share_short / (1 - share_short)
    odds_long = share_long / (1 - share_long)
    assert 0 < 4 * odds_long < odds_short


def test_the_noise_share_is_about_one_for_pure_noise(store: Path):
    # Replace an exact column by a constant plus independent N(0, sigma^2) noise and
    # declare that standard error: all of the column's spread is then noise.
    exact = load_results(store, "many")
    sigma = 0.1
    rng = np.random.default_rng(7)
    agents = exact.agents.copy()
    played = ~agents["reference"]
    agents.loc[played, "surplus"] = 1.0 + rng.normal(0.0, sigma, int(played.sum()))
    rows = agents.loc[played, ["run_id", "agent", "surplus"]]
    intervals = pd.DataFrame(
        {
            "run_id": rows["run_id"],
            "agent": rows["agent"],
            "column": "surplus",
            "estimate": rows["surplus"],
            "low": rows["surplus"] - 1.96 * sigma,
            "high": rows["surplus"] + 1.96 * sigma,
            "half_width": 1.96 * sigma,
            "standard_error": sigma,
            "batches": 20,
            "effective_batches": 20.0,
            "rhat": 1.0,
        },
        columns=list(AGENT_INTERVAL_COLUMNS),
    )
    noisy = replace(exact, agents=agents, agent_intervals=intervals)
    share = _summary(noisy, "surplus", "degree").arms[0].noise_share
    assert share is not None
    # The share is sigma^2 over the mean within-market sample variance. Each market's
    # sample variance of n independent N(c, sigma^2) values is sigma^2 chi2(n - 1) / (n - 1),
    # so over M markets of n agents 1 / share is chi2(M (n - 1)) / (M (n - 1)) exactly.
    sizes = agents.loc[played].groupby("run_id").size()
    assert (sizes == sizes.iloc[0]).all()
    freedom = len(sizes) * (int(sizes.iloc[0]) - 1)
    low = chi2.ppf(FALSE_FAILURE / 2, freedom) / freedom
    high = chi2.isf(FALSE_FAILURE / 2, freedom) / freedom
    assert low <= 1 / share <= high


def test_the_noise_share_on_known_values(store: Path):
    # Each market's agents get surplus 0, 1, ..., n - 1, with standard error 0.5: the
    # sample variance (n - 1 in the denominator) is n (n + 1) / 12, so the share is
    # 0.25 / (n (n + 1) / 12) in every market, and in their ratio of means.
    exact = load_results(store, "many")
    agents = exact.agents.copy()
    played = ~agents["reference"]
    agents.loc[played, "surplus"] = agents.loc[played].groupby("run_id").cumcount().astype(float)
    sizes = agents.loc[played].groupby("run_id").size()
    assert (sizes == sizes.iloc[0]).all()
    n = int(sizes.iloc[0])
    rows = agents.loc[played, ["run_id", "agent", "surplus"]]
    intervals = pd.DataFrame(
        {
            "run_id": rows["run_id"],
            "agent": rows["agent"],
            "column": "surplus",
            "estimate": rows["surplus"],
            "low": rows["surplus"] - 1.0,
            "high": rows["surplus"] + 1.0,
            "half_width": 1.0,
            "standard_error": 0.5,
            "batches": 20,
            "effective_batches": 20.0,
            "rhat": 1.0,
        },
        columns=list(AGENT_INTERVAL_COLUMNS),
    )
    noisy = replace(exact, agents=agents, agent_intervals=intervals)
    share = _summary(noisy, "surplus", "degree").arms[0].noise_share
    assert share is not None
    expected = 0.25 / (n * (n + 1) / 12)
    # Sums of exact quarters and integers: only rounding separates the two.
    assert math.isclose(share, expected, rel_tol=1e-12)


def test_a_column_with_a_missing_half_width_counts_as_noisy(store: Path):
    # An estimate without an interval is not known to be exact.
    simulated = load_results(store, "short")
    intervals = simulated.agent_intervals.copy()
    cutoffs = intervals["column"] == "cutoff"
    intervals.loc[cutoffs.idxmax(), "half_width"] = math.nan
    with pytest.raises(AnalysisError, match="errors in variables"):
        _summary(
            replace(simulated, agent_intervals=intervals), "surplus", "degree", controls=["cutoff"]
        )


def test_a_noisy_column_is_refused_as_the_measure(store: Path):
    with pytest.raises(AnalysisError, match="errors in variables"):
        _summary(load_results(store, "short"), "degree", "surplus")


def test_a_noisy_column_is_refused_as_a_control(store: Path):
    with pytest.raises(AnalysisError, match="errors in variables"):
        _summary(load_results(store, "short"), "surplus", "degree", controls=["trade_probability"])


def test_a_column_without_noise_is_accepted_as_a_control(store: Path):
    # Cutoffs come from the agents' strategies: zero-width intervals, no noise.
    summary = _summary(load_results(store, "short"), "surplus", "degree", controls=["cutoff"])
    assert summary.arms[0].noise_share is not None


def test_the_evidence_line_and_figure_report_the_noise_share(store: Path):
    summary = _summary(load_results(store, "short"), "trade_probability", "degree")
    line = summary.evidence_line(pd.Timestamp(0).date(), "x.json", "test")
    assert "noise share" in line
    assert "toward 0" in line
    figure = agent_figure(
        load_results(store, "short"), "trade_probability", "degree", allow_mixed=True
    )
    assert "noise share" in figure.axes[0].get_ylabel()


def test_a_study_figure_caption_reports_the_noise_share(store: Path, tmp_path: Path):
    register_study(
        Study(
            "noise-caption-test",
            "Trade probability against degree",
            figures=(AgentFigure("trade_probability", "degree"),),
        )
    )
    simulated = load_results(store, "short")
    config = simulated.config.model_copy(update={"study": "noise-caption-test"})
    report = analyze(
        replace(simulated, config=config),
        day=date(2026, 12, 8),
        config_path="configs/short.json",
        allow_mixed=True,
        figures_dir=tmp_path,
    )
    (drawn,) = report.figures
    assert "noise share" in drawn.caption
    assert "toward 0" in drawn.caption
