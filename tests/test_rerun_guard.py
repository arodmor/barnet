"""The rerun guard: a stored table that would change is not replaced silently."""

from pathlib import Path
from typing import Any

import pytest

from barnet.experiments import (
    ExperimentConfig,
    Replacement,
    TableReplacementError,
    load_results,
    run_experiment,
)
from tests.experiment_support import RANDOM_3X3

#: Runs of ``_config()``: 2 grid points x 2 replications, plus 2 reference runs.
RUNS = 6


def _config(**fields: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "guarded",
        "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2]}],
        "replications": 2,
        "seed": 3,
    }
    return ExperimentConfig.model_validate(data | fields)


def _snapshot(store: Path) -> dict[str, bytes]:
    """Every file of the store, by relative path, with its bytes."""
    return {
        p.relative_to(store).as_posix(): p.read_bytes() for p in store.rglob("*") if p.is_file()
    }


def test_a_rerun_under_other_code_is_refused_and_changes_nothing(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    before = _snapshot(tmp_path)
    with pytest.raises(TableReplacementError) as refused:
        run_experiment(_config(), tmp_path, fingerprint="other-code")
    assert _snapshot(tmp_path) == before
    message = str(refused.value)
    assert "'guarded'" in message
    assert f"{RUNS} of its {RUNS} stored runs" in message
    assert f"{RUNS} runs would be computed" in message
    assert "code changed" in message
    assert "configuration changed" not in message
    assert "--replace" in message
    assert "the guide 'Replace and restore a stored experiment'" in message


def test_a_changed_configuration_under_the_same_name_is_refused(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    with pytest.raises(TableReplacementError) as refused:
        run_experiment(_config(seed=4), tmp_path)
    message = str(refused.value)
    assert "configuration changed" in message
    assert "code changed" not in message


def test_both_reasons_are_given_when_both_changed(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    with pytest.raises(TableReplacementError) as refused:
        run_experiment(_config(seed=4), tmp_path, fingerprint="other-code")
    message = str(refused.value)
    assert "code changed" in message
    assert "configuration changed" in message


def test_other_differences_are_stated_as_neither(tmp_path: Path):
    """Run ids that differ with the code and configuration unchanged (a schema bump)."""
    run_experiment(_config(), tmp_path)
    table = tmp_path / "guarded" / "results.parquet"
    stored = load_results(tmp_path, "guarded").table
    stored["run_id"] = [f"{i:064x}" for i in range(len(stored))]
    stored.to_parquet(table, index=False)
    with pytest.raises(TableReplacementError, match="neither the code nor the configuration"):
        run_experiment(_config(), tmp_path)


def test_adding_runs_to_a_stored_experiment_is_a_change(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    with pytest.raises(TableReplacementError, match="0 of its 6 stored runs"):
        run_experiment(_config(replications=3), tmp_path)


def test_replace_writes_the_new_table_and_keeps_the_old_records(tmp_path: Path):
    old = run_experiment(_config(), tmp_path)
    new = run_experiment(_config(), tmp_path, fingerprint="other-code", replace=True)
    assert new.replaced == Replacement(runs=RUNS)
    assert (new.computed, new.reused) == (RUNS, 0)
    stored = load_results(tmp_path, "guarded").table
    assert set(stored["code_fingerprint"]) == {"other-code"}
    records = {p.stem for p in (tmp_path / "guarded" / "runs").glob("*.json")}
    assert set(old.table["run_id"]) <= records


def test_a_first_run_passes(tmp_path: Path):
    assert run_experiment(_config(), tmp_path).replaced is None


def test_an_unchanged_rerun_passes_and_reuses_every_run(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    again = run_experiment(_config(), tmp_path)
    assert again.replaced is None
    assert again.reused == RUNS


def test_a_resumed_run_passes(tmp_path: Path):
    """An interrupted first run has cache records but no table yet."""
    run_experiment(_config(), tmp_path)
    (tmp_path / "guarded" / "results.parquet").unlink()
    next((tmp_path / "guarded" / "runs").glob("*.json")).unlink()
    resumed = run_experiment(_config(), tmp_path)
    assert resumed.replaced is None
    assert (resumed.computed, resumed.reused) == (1, RUNS - 1)


def test_a_configuration_change_that_keeps_every_run_id_passes(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    relabeled = _config(study="k_sweep")
    assert run_experiment(relabeled, tmp_path).replaced is None
    assert load_results(tmp_path, "guarded").config == relabeled


def _damage(store: Path, damage: str) -> None:
    table = store / "guarded" / "results.parquet"
    if damage == "not parquet":
        table.write_text("not a table")
    else:
        load_results(store, "guarded").table.drop(columns="run_id").to_parquet(table)


@pytest.mark.parametrize("damage", ["not parquet", "no run ids"])
def test_a_damaged_stored_table_is_refused(tmp_path: Path, damage: str):
    run_experiment(_config(), tmp_path)
    _damage(tmp_path, damage)
    with pytest.raises(TableReplacementError, match="cannot be read"):
        run_experiment(_config(), tmp_path)


def test_replace_overwrites_a_damaged_table_and_says_it_was_unreadable(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    _damage(tmp_path, "not parquet")
    assert run_experiment(_config(), tmp_path, replace=True).replaced == Replacement(runs=None)
