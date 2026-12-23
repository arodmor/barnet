"""The agent table: one row per run and agent."""

import math
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
from pydantic import ValidationError

from barnet import FullyRational, RunConfig, talamas_w
from barnet.agent_table import (
    AGENT_COLUMNS,
    AgentTableConfig,
    agent_outcomes,
    default_agent_outcomes,
    play,
)
from barnet.experiments import (
    ExperimentConfig,
    TableReplacementError,
    load_results,
    run_experiment,
)
from barnet.experiments.index import catalog, query
from barnet.experiments.runner import RESULTS_SCHEMA_VERSION, digest, run_id
from barnet.metrics import Outcome, agent_surplus, rates, welfare
from barnet.testing import check_agent_outcome
from tests.approx import assert_close

#: Sums of a few terms each at most 1 in float rounding: far above 10 ulp of 1.
SUM_TOL = 1e-12

MARKET = {
    "topology": {"kind": "random_bipartite", "n_b": 5, "n_s": 5, "link_probability": 0.5},
    "types": {"kind": "uniform"},
    "delta": 0.9,
}


def _config(name: str = "agents", **extra: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": name,
        "seed": 4,
        "base": {"market": MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2]}],
        "replications": 2,
        "metrics": [{"kind": "rates"}, {"kind": "welfare"}],
        "agents": {"measures": [{"kind": "degree"}, {"kind": "betweenness"}]},
    }
    return ExperimentConfig.model_validate(data | extra)


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ExperimentConfig]:
    store = tmp_path_factory.mktemp("store")
    config = _config()
    run_experiment(config, store)
    return store, config


# --- the table -------------------------------------------------------------------------


def test_the_table_has_a_row_per_run_and_agent(stored: tuple[Path, ExperimentConfig]):
    store, _ = stored
    experiment = load_results(store, "agents")
    table, agents = experiment.table, experiment.agents
    assert list(agents.columns[: len(AGENT_COLUMNS)]) == list(AGENT_COLUMNS)
    counts = agents.groupby("run_id").size()
    assert set(counts.index) == set(table["run_id"])
    assert (counts == 10).all()
    flags = table.set_index("run_id")["reference"]
    assert (agents["reference"] == agents["run_id"].map(flags)).all()
    assert agents["reference"].any()


def test_per_agent_trade_probabilities_sum_to_twice_the_trade_rate(
    stored: tuple[Path, ExperimentConfig],
):
    store, _ = stored
    experiment = load_results(store, "agents")
    totals = experiment.agents.groupby("run_id")["trade_probability"].sum()
    for _, row in experiment.table.iterrows():
        assert_close(totals[row["run_id"]], 2 * row["trade_rate"], SUM_TOL)


def test_surplus_sums_to_welfare(stored: tuple[Path, ExperimentConfig]):
    store, _ = stored
    experiment = load_results(store, "agents")
    totals = experiment.agents.groupby("run_id")["surplus"].sum()
    for _, row in experiment.table.iterrows():
        assert_close(totals[row["run_id"]], row["welfare"], SUM_TOL)


def test_depths_match_the_configuration(stored: tuple[Path, ExperimentConfig]):
    store, _ = stored
    experiment = load_results(store, "agents")
    depth_of = experiment.table.set_index("run_id")["population.depth"]
    references = experiment.table.set_index("run_id")["reference"]
    for rid, rows in experiment.agents.groupby("run_id"):
        if references[rid]:
            assert rows["depth"].isna().all()
        else:
            assert (rows["depth"] == depth_of[rid]).all()


def test_cutoff_errors_are_zero_under_full_rationality(stored: tuple[Path, ExperimentConfig]):
    store, _ = stored
    agents = load_results(store, "agents").agents
    reference = agents[agents["reference"]]
    assert (reference["cutoff_error"] == 0).all()
    assert (reference["cutoff"] == reference["true_cutoff"]).all()
    arms = agents[~agents["reference"]]
    assert (arms["cutoff_error"] == arms["cutoff"] - arms["true_cutoff"]).all()


def test_groups_and_types_come_from_the_market(stored: tuple[Path, ExperimentConfig]):
    store, config = stored
    experiment = load_results(store, "agents")
    first = experiment.table.iloc[0]
    market = config.base.market.build(int(first["run_seed"]))
    agents = experiment.agents
    selected: pd.DataFrame = agents[agents["run_id"] == str(first["run_id"])]
    rows = cast("list[dict[str, Any]]", selected.to_dict("records"))
    for row in rows:
        agent = str(row["agent"])
        assert row["group"] == market.side(agent)
        expected = market.v[agent] if row["group"] == "buyer" else market.c[agent]
        assert row["type"] == expected
        assert row["degree"] == len(market.neighbors(agent))


def test_activity_and_prices_follow_the_outcome():
    run = RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.95).model_dump(mode="json"),
            "population": {"kind": "local_talamas", "depth": 1},
        }
    )
    played = play(run, 0)
    reference = play(run.model_copy(update={"population": FullyRational()}), 0)
    outcome = Outcome.of_run(run, 0)
    assert played.outcome == outcome
    table = AgentTableConfig()
    rows: dict[str, dict[str, Any]] = {
        str(row["agent"]): row for row in table.rows(played, reference)
    }
    for record in outcome.records:
        row = rows[record.proposer]
        assert row["proposes"] == (record.receiver is not None)
        if record.receiver is None:
            assert row["acceptance_probability"] is None
        else:
            assert row["acceptance_probability"] == (1.0 if record.accepted else 0.0)
        mass = record.weight if record.accepted else 0.0
        assert row["proposer_trade_probability"] == mass
    surplus = agent_surplus(outcome)
    for agent, row in rows.items():
        assert row["surplus"] == surplus[agent]
        trades = [r for r in outcome.trades if agent in outcome.pair(r)]
        if not trades:
            assert row["mean_price"] is None
        else:
            mass = math.fsum(r.weight for r in trades)
            mean = math.fsum(r.weight * (r.price or 0.0) for r in trades) / mass
            assert_close(row["mean_price"], mean, SUM_TOL)
    total = math.fsum(row["trade_probability"] for row in rows.values())
    assert_close(total, 2 * rates(outcome).trade, SUM_TOL)
    assert_close(math.fsum(row["surplus"] for row in rows.values()), welfare(outcome), SUM_TOL)


def test_the_true_cutoff_is_missing_without_a_fully_rational_reference():
    run = RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.95).model_dump(mode="json"),
            "population": {"kind": "local_talamas", "depth": 1},
        }
    )
    played = play(run, 0)
    rows = AgentTableConfig().rows(played, played)
    assert all(row["true_cutoff"] is None and row["cutoff_error"] is None for row in rows)
    assert all(isinstance(row["cutoff"], float) for row in rows)


def test_exact_runs_give_float_cutoffs():
    run = RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.95).model_dump(mode="json"),
            "population": {"kind": "local_talamas", "depth": 1},
            "arithmetic": "exact",
        }
    )
    reference = play(run.model_copy(update={"population": FullyRational()}), 0)
    rows = AgentTableConfig().rows(play(run, 0), reference)
    assert all(type(row["cutoff"]) is float for row in rows)
    assert all(type(row["true_cutoff"]) is float for row in rows)


# --- configuration ---------------------------------------------------------------------


def test_every_built_in_outcome_is_on_by_default():
    assert {type(o) for o in AgentTableConfig().outcomes} == set(agent_outcomes.classes().values())
    assert AgentTableConfig().outcomes == default_agent_outcomes()


@pytest.mark.parametrize("outcome", default_agent_outcomes(), ids=lambda o: o.kind)
def test_every_built_in_outcome_meets_the_contract(outcome: Any) -> None:
    check_agent_outcome(outcome)


def test_columns_must_not_repeat():
    with pytest.raises(ValidationError, match="'degree' appears twice"):
        AgentTableConfig.model_validate({"measures": [{"kind": "degree"}, {"kind": "degree"}]})
    with pytest.raises(ValidationError, match="'surplus' appears twice"):
        AgentTableConfig.model_validate({"outcomes": [{"kind": "surplus"}, {"kind": "surplus"}]})


def test_the_agent_table_is_accepted_with_simulation():
    # Once refused: a simulated run's agent rows now hold pooled estimates, and the
    # agents' intervals go beside them (tests/test_simulated_agent_table.py).
    config = _config(
        simulation={
            "chains": 2,
            "initial_periods": 400,
            "max_periods": 1_600,
            "batches": 10,
            "target": {"metric": "trade_rate", "half_width": 0.1},
        }
    )
    assert config.agents is not None
    assert config.simulation is not None


# --- the store -------------------------------------------------------------------------


def test_experiments_without_agents_are_unchanged(tmp_path: Path):
    plain = _config(name="plain")
    data = plain.model_dump(mode="json")
    del data["agents"]
    without = ExperimentConfig.model_validate(data)
    assert without.agents is None
    with_table = run_experiment(plain, tmp_path).table
    results = run_experiment(without, tmp_path / "other")
    assert not (results.directory / "agents.parquet").exists()
    assert results.agents.empty
    assert set(with_table["run_id"]).isdisjoint(results.table["run_id"])
    # The run ids without an agent table are those of the release before it.
    assert "agents" not in without.model_dump(mode="json", exclude_none=True)


def test_run_ids_without_agents_are_keyed_as_before():
    config = _config()
    data = config.model_dump(mode="json")
    del data["agents"]
    plain = ExperimentConfig.model_validate(data)
    run = plain.base
    dumped = run.model_dump(mode="json")
    del dumped["market"]["breakdown_cost"]  # zero costs are not keyed
    keyed = {
        "run": dumped,
        "run_seed": 3,
        "reference": plain.reference.model_dump(mode="json"),
        "metrics": [m.model_dump(mode="json") for m in plain.metrics],
        "code_fingerprint": "f",
        "results_schema_version": RESULTS_SCHEMA_VERSION,
    }
    assert run_id(plain, run, 3, "f") == digest(keyed)
    assert run_id(config, run, 3, "f") != digest(keyed)


def test_a_cached_rerun_restores_the_same_agent_rows(tmp_path: Path):
    config = _config()
    first = run_experiment(config, tmp_path)
    second = run_experiment(config, tmp_path)
    assert second.computed == 0
    pd.testing.assert_frame_equal(first.agents, second.agents)
    pd.testing.assert_frame_equal(load_results(tmp_path, "agents").agents, second.agents)


def test_the_guard_covers_the_agent_table(tmp_path: Path):
    config = _config()
    run_experiment(config, tmp_path, fingerprint="old")
    with pytest.raises(TableReplacementError, match="code changed"):
        run_experiment(config, tmp_path, fingerprint="new")
    changed = _config(agents={"measures": [{"kind": "degree"}]})
    with pytest.raises(TableReplacementError, match="configuration changed"):
        run_experiment(changed, tmp_path, fingerprint="old")
    replaced = run_experiment(changed, tmp_path, fingerprint="old", replace=True)
    stored = load_results(tmp_path, "agents").agents
    assert "betweenness" not in stored.columns
    assert set(stored["run_id"]) == set(replaced.table["run_id"])


def test_replacing_with_no_agent_table_removes_the_stale_file(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    data = _config().model_dump(mode="json")
    del data["agents"]
    run_experiment(ExperimentConfig.model_validate(data), tmp_path, replace=True)
    assert not (tmp_path / "agents" / "agents.parquet").exists()
    assert load_results(tmp_path, "agents").agents.empty


def test_barnet_query_reads_the_agents_view(tmp_path: Path):
    store = tmp_path / "experiments"
    run_experiment(_config(name="one"), store)
    run_experiment(_config(name="two", seed=5), store)
    data = _config(name="none").model_dump(mode="json")
    del data["agents"]
    run_experiment(ExperimentConfig.model_validate(data), store)
    counts = query(
        store,
        tmp_path,
        "SELECT experiment, count(*) AS n FROM agents GROUP BY experiment ORDER BY experiment",
    )
    assert counts.to_dict("list") == {"experiment": ["one", "two"], "n": [60, 60]}
    rows = catalog(store, tmp_path).set_index("name")["agent_rows"]
    assert rows.to_dict() == {"none": 0, "one": 60, "two": 60}
