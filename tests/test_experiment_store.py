"""Experiments: run ids, provenance, the run cache and resuming."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from barnet.examples import talamas_w
from barnet.experiments import (
    ExperimentConfig,
    ProvenanceError,
    code_fingerprint,
    load_results,
    run_experiment,
)
from tests.experiment_support import RANDOM_3X3, make_repository, record_git_state_of

W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")
RANDOM_MARKET = RANDOM_3X3


def _config(**fields: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "cached",
        "base": {"market": RANDOM_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2]}],
        "replications": 2,
        "seed": 3,
    }
    return ExperimentConfig.model_validate(data | fields)


def _cache(store: Path, name: str = "cached") -> list[Path]:
    return sorted((store / name / "runs").glob("*.json"))


def test_a_second_identical_call_computes_nothing(tmp_path: Path):
    first = run_experiment(_config(), tmp_path)
    second = run_experiment(_config(), tmp_path)
    # 2 grid points x 2 replications, plus one reference run per replication.
    assert (first.computed, first.reused) == (6, 0)
    assert (second.computed, second.reused) == (0, 6)
    pd.testing.assert_frame_equal(first.table, second.table)


def test_new_replications_and_values_compute_only_the_new_runs(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    more = run_experiment(_config(replications=3), tmp_path, replace=True)
    # One more replication: two arms and one reference run.
    assert (more.computed, more.reused) == (3, 6)
    wider = run_experiment(
        _config(replications=3, axes=[{"path": "population.depth", "values": [1, 2, 3]}]),
        tmp_path,
        replace=True,
    )
    assert (wider.computed, wider.reused) == (3, 9)


def test_another_code_fingerprint_recomputes_everything(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    again = run_experiment(_config(), tmp_path, fingerprint="0" * 64, replace=True)
    assert (again.computed, again.reused) == (6, 0)
    assert set(again.table["code_fingerprint"]) == {"0" * 64}


def test_an_interrupted_experiment_resumes(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    for record in _cache(tmp_path)[:2]:
        record.unlink()
    resumed = run_experiment(_config(), tmp_path)
    assert (resumed.computed, resumed.reused) == (2, 4)


def _run_ids(config: ExperimentConfig, store: Path) -> list[str]:
    return list(run_experiment(config, store, replace=True).table["run_id"])


def test_the_run_id_changes_with_every_keyed_input_and_nothing_else(tmp_path: Path):
    base = _run_ids(_config(), tmp_path / "base")
    assert len(set(base)) == len(base)
    # The name and the order of nothing keyed: the same runs under another name.
    assert _run_ids(_config(name="renamed"), tmp_path / "renamed") == base
    for changed in (
        _config(seed=4),
        _config(reference={"kind": "local_talamas", "depth": 3}),
        _config(metrics=[{"kind": "welfare"}]),
        _config(
            base={
                "market": RANDOM_MARKET | {"delta": 0.95},
                "population": {"kind": "local_talamas", "depth": 1},
            }
        ),
        _config(pairing="independent"),
    ):
        assert set(_run_ids(changed, tmp_path / "changed")).isdisjoint(base)


def test_every_row_carries_its_provenance(tmp_path: Path):
    table = run_experiment(_config(), tmp_path).table
    assert table["run_id"].str.fullmatch("[0-9a-f]{64}").all()
    assert set(table["code_fingerprint"]) == {code_fingerprint()}
    for column in (
        "commit",
        "dirty",
        "python",
        "version.barnet",
        "version.numpy",
        "version.pandas",
    ):
        assert table[column].notna().all()
    assert (table["wall_time"] >= 0).all()
    assert table["started_at"].str.endswith("+00:00").all()


def test_the_code_fingerprint_changes_with_the_code_only(tmp_path: Path):
    source = tmp_path / "package"
    (source / "sub").mkdir(parents=True)
    (source / "module.py").write_text("x = 1\n")
    (source / "sub" / "other.py").write_text("y = 2\n")
    before = code_fingerprint(source)
    assert before == code_fingerprint(source)
    (source / "README.md").write_text("docs\n")
    assert code_fingerprint(source) == before
    (source / "sub" / "other.py").write_text("y = 3\n")
    assert code_fingerprint(source) != before


def test_load_results_returns_the_stored_table(tmp_path: Path):
    results = run_experiment(_config(), tmp_path)
    stored = load_results(tmp_path, "cached")
    assert stored.config == _config()
    pd.testing.assert_frame_equal(stored.table, results.table)


def test_load_results_of_a_missing_experiment_is_an_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="no experiment 'absent'"):
        load_results(tmp_path, "absent")


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = make_repository(tmp_path / "repository")
    record_git_state_of(path, monkeypatch)
    return path


def test_require_clean_refuses_a_dirty_tree_before_writing(tmp_path: Path, repository: Path):
    (repository / "file.txt").write_text("two\n")
    store = tmp_path / "store"
    with pytest.raises(ProvenanceError, match="uncommitted changes"):
        run_experiment(_config(), store, require_clean=True)
    assert not store.exists()
    # Without the requirement it runs and records the dirty tree.
    table = run_experiment(_config(), store).table
    assert set(table["dirty"]) == {True}


@pytest.mark.usefixtures("repository")
def test_require_clean_runs_on_a_clean_tree(tmp_path: Path):
    table = run_experiment(_config(), tmp_path, require_clean=True).table
    assert set(table["dirty"]) == {False}
    assert table["commit"].str.fullmatch("[0-9a-f]{40}").all()


def test_require_clean_refuses_a_tree_outside_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    record_git_state_of(outside, monkeypatch)
    with pytest.raises(ProvenanceError, match="not in a git repository"):
        run_experiment(_config(), tmp_path / "store", require_clean=True)
    table = run_experiment(_config(), tmp_path / "store").table
    assert table["commit"].isna().all()


def test_a_table_stored_before_sampled_experiments_loads_with_empty_sample_points(
    tmp_path: Path,
):
    """Tables from before sampled experiments lack ``sample_point``; analysis needs it."""
    run_experiment(_config(), tmp_path)
    path = tmp_path / "cached" / "results.parquet"
    pd.read_parquet(path).drop(columns="sample_point").to_parquet(path, index=False)
    table = load_results(tmp_path, "cached").table
    assert str(table["sample_point"].dtype) == "Int64"
    assert table["sample_point"].isna().all()
