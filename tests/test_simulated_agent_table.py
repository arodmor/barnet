"""The agent table for simulated runs: pooled estimates and per-agent intervals."""

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from scipy.stats import t as student_t

from barnet.agent_table import Activity, AgentTableConfig, Cutoffs, Prices
from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from barnet.experiments.index import catalog, query
from barnet.experiments.store import AGENT_INTERVAL_COLUMNS
from barnet.rounding import tie_tolerance

#: The false-failure rate of a statistical test (scientific-code skill).
FALSE_FAILURE = 1e-6

W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")
SIMULATION: dict[str, Any] = {
    "chains": 2,
    "initial_periods": 4_000,
    "max_periods": 4_000,
    "batches": 10,
    "target": {"metric": "trade_rate", "half_width": 0.5},
}
KEYS = ["population.depth", "replication", "agent"]


def _config(name: str, simulated: bool = True) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": name,
        "seed": 3,
        "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2]}],
        "replications": 2,
        "metrics": [{"kind": "rates"}],
        "agents": {"measures": [{"kind": "degree"}]},
    }
    if simulated:
        data["simulation"] = SIMULATION
    return ExperimentConfig.model_validate(data)


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    store = tmp_path_factory.mktemp("store")
    run_experiment(_config("simulated"), store)
    run_experiment(_config("exact", simulated=False), store)
    return store


def _with_keys(store: Path, name: str) -> pd.DataFrame:
    """The agent table of the played runs, with their depth and replication."""
    stored = load_results(store, name)
    runs = stored.table[["run_id", "population.depth", "replication"]]
    agents = stored.agents[~stored.agents["reference"]]
    return agents.merge(runs, on="run_id")


def test_the_simulated_agent_table_has_the_exact_tables_columns(stored: Path):
    simulated = load_results(stored, "simulated").agents
    exact = load_results(stored, "exact").agents
    assert list(simulated.columns) == list(exact.columns)
    assert dict(simulated.dtypes) == dict(exact.dtypes)


def test_reference_rows_stay_exact(stored: Path):
    simulated = load_results(stored, "simulated")
    exact = load_results(stored, "exact")
    references = [
        table.agents[table.agents["reference"]].drop(columns="run_id").reset_index(drop=True)
        for table in (simulated, exact)
    ]
    pd.testing.assert_frame_equal(references[0], references[1])


def test_the_agent_intervals_table(stored: Path):
    stored_simulated = load_results(stored, "simulated")
    intervals = stored_simulated.agent_intervals
    assert list(intervals.columns) == list(AGENT_INTERVAL_COLUMNS)
    played = stored_simulated.table.loc[~stored_simulated.table["reference"], "run_id"]
    assert set(intervals["run_id"]) == set(played)
    config = AgentTableConfig.model_validate({})
    smooth = {c for outcome in config.outcomes for c in outcome.smooth_columns()}
    assert set(intervals["column"]) <= smooth
    assert "proposes" not in set(intervals["column"])
    assert load_results(stored, "exact").agent_intervals.empty


def test_estimates_agree_with_the_exact_twin(stored: Path):
    simulated = _with_keys(stored, "simulated")
    exact = _with_keys(stored, "exact")
    intervals = load_results(stored, "simulated").agent_intervals
    pairs = simulated.merge(exact, on=KEYS, suffixes=("", ".exact"))
    assert len(pairs) == len(simulated) == len(exact)
    columns = ("trade_probability", "proposer_trade_probability", "surplus", "mean_price")
    comparisons: list[tuple[float, float, float, int]] = []
    for column in columns:
        rows = intervals[intervals["column"] == column]
        keys = zip(rows["run_id"].tolist(), rows["agent"].tolist(), strict=True)
        errors = dict(
            zip(keys, zip(rows["standard_error"], rows["batches"], strict=True), strict=True)
        )
        for _, row in pairs.iterrows():
            truth = row[f"{column}.exact"]
            if pd.isna(truth):
                assert pd.isna(row[column])
                continue
            error, batches = errors[(row["run_id"], row["agent"])]
            comparisons.append((float(row[column]), float(truth), float(error), int(batches)))
    assert comparisons
    # (estimate - truth) / standard error is approximately t with batches - 1 degrees of
    # freedom (batch means). Bonferroni over every comparison keeps the chance of any
    # false failure below FALSE_FAILURE, however the agents' errors are correlated. A
    # zero standard error means no noise: the estimate equals the truth up to rounding.
    level = FALSE_FAILURE / len(comparisons)
    for estimate, truth, error, batches in comparisons:
        bound = student_t.isf(level / 2, batches - 1) * error
        assert abs(estimate - truth) <= bound + tie_tolerance(truth)


def test_cutoffs_are_exact_with_zero_width_intervals(stored: Path):
    simulated = _with_keys(stored, "simulated")
    exact = _with_keys(stored, "exact")
    pairs = simulated.merge(exact, on=KEYS, suffixes=("", ".exact"))
    assert (pairs["cutoff"] == pairs["cutoff.exact"]).all()
    intervals = load_results(stored, "simulated").agent_intervals
    cutoffs = intervals[intervals["column"] == "cutoff"]
    assert (cutoffs["half_width"] == 0).all()
    assert (cutoffs["rhat"] == 1).all()


def test_the_agent_intervals_can_be_queried_and_are_counted(stored: Path, tmp_path: Path):
    expected = len(load_results(stored, "simulated").agent_intervals)
    counted = query(stored, tmp_path, "SELECT count(*) AS n FROM agent_intervals")
    assert int(counted["n"].iloc[0]) == expected
    rows = catalog(stored, tmp_path).set_index("name")["agent_interval_rows"]
    assert rows.to_dict() == {"exact": 0, "simulated": expected}


def test_smooth_columns_default_to_every_column():
    assert Cutoffs().smooth_columns() == Cutoffs().columns()
    assert Prices().smooth_columns() == Prices().columns()
    activity = Activity()
    assert "proposes" not in activity.smooth_columns()
    assert set(activity.smooth_columns()) == set(activity.columns()) - {"proposes"}


def test_an_agent_who_never_trades_has_no_mean_price_and_no_interval(tmp_path: Path):
    # A buyer whose value is below every cost never trades: her mean price is missing in
    # the exact run and in every simulated history.
    market = {
        "topology": {
            "kind": "explicit",
            "buyers": ["b1", "b2"],
            "sellers": ["s1"],
            "links": [["b1", "s1"], ["b2", "s1"]],
        },
        "types": {"kind": "explicit", "v": {"b1": 1.0, "b2": 0.1}, "c": {"s1": 0.5}},
        "delta": 0.9,
    }
    config = ExperimentConfig.model_validate(
        {
            "name": "idle",
            "seed": 1,
            "base": {"market": market, "population": {"kind": "local_talamas", "depth": 1}},
            "metrics": [{"kind": "rates"}],
            "agents": {},
            "simulation": SIMULATION | {"initial_periods": 500, "max_periods": 500},
        }
    )
    run_experiment(config, tmp_path)
    stored = load_results(tmp_path, "idle")
    played = stored.agents[~stored.agents["reference"]].set_index("agent")
    assert math.isnan(dict(zip(played.index, played["mean_price"].tolist(), strict=True))["b2"])
    prices = stored.agent_intervals[stored.agent_intervals["column"] == "mean_price"]
    assert "b2" not in set(prices["agent"])
    assert "b1" in set(prices["agent"])


def test_too_few_periods_for_a_batch_give_estimates_without_intervals(tmp_path: Path):
    # Five periods cannot be cut into ten batches: the pooled estimates stand alone.
    short = SIMULATION | {"initial_periods": 5, "max_periods": 5}
    data = _config("short").model_dump(mode="json") | {"name": "short", "simulation": short}
    run_experiment(ExperimentConfig.model_validate(data), tmp_path)
    stored = load_results(tmp_path, "short")
    assert stored.agent_intervals.empty
    played = stored.agents[~stored.agents["reference"]]
    assert played["cutoff"].notna().all()
