"""Experiments: parallel runs and the ``barnet run`` command."""

from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from barnet.experiments import ExperimentConfig, run_experiment
from barnet.experiments.cli import console, main
from tests.experiment_support import RANDOM_3X3, make_repository, record_git_state_of

RANDOM_MARKET = RANDOM_3X3
CONFIG: dict[str, Any] = {
    "name": "parallel",
    "base": {"market": RANDOM_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
    "axes": [{"path": "population.depth", "values": [1, 2, None]}],
    "replications": 3,
    "seed": 5,
}
TIMES = ["wall_time", "started_at"]


def test_parallel_runs_give_the_serial_table(tmp_path: Path):
    config = ExperimentConfig.model_validate(CONFIG)
    serial = run_experiment(config, tmp_path / "serial", jobs=1).table
    parallel = run_experiment(config, tmp_path / "parallel", jobs=2).table
    pd.testing.assert_frame_equal(serial.drop(columns=TIMES), parallel.drop(columns=TIMES))


def test_an_interrupted_parallel_experiment_resumes(tmp_path: Path):
    config = ExperimentConfig.model_validate(CONFIG)
    first = run_experiment(config, tmp_path, jobs=2)
    for record in sorted((tmp_path / "parallel" / "runs").glob("*.json"))[:4]:
        record.unlink()
    resumed = run_experiment(config, tmp_path, jobs=2)
    assert (resumed.computed, resumed.reused) == (4, first.computed - 4)
    pd.testing.assert_frame_equal(
        first.table.drop(columns=TIMES).sort_values("run_id", ignore_index=True),
        resumed.table.drop(columns=TIMES).sort_values("run_id", ignore_index=True),
    )


def _config_file(tmp_path: Path, **fields: Any) -> Path:
    path = tmp_path / "experiment.json"
    path.write_text(ExperimentConfig.model_validate(CONFIG | fields).model_dump_json())
    return path


def test_barnet_run_writes_the_store_and_prints_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    store = tmp_path / "store"
    assert main(["run", str(_config_file(tmp_path)), "--store", str(store), "--jobs", "2"]) == 0
    assert (store / "parallel" / "results.parquet").exists()
    assert (store / "parallel" / "config.json").exists()
    output = capsys.readouterr().out
    # 3 grid points x 3 replications, plus 3 reference runs.
    assert "12 runs computed, 0 reused" in output
    assert str(store / "parallel" / "results.parquet") in output
    assert main(["run", str(_config_file(tmp_path)), "--store", str(store)]) == 0
    assert "0 runs computed, 12 reused" in capsys.readouterr().out


def test_barnet_run_reports_an_invalid_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "bad.json"
    path.write_text('{"name": "bad", "seed": 0}')
    store = tmp_path / "store"
    assert main(["run", str(path), "--store", str(store)]) == 2
    assert "invalid experiment configuration" in capsys.readouterr().err
    assert not store.exists()


def test_barnet_run_require_clean_refuses_a_dirty_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    repository = make_repository(tmp_path / "repository")
    (repository / "file.txt").write_text("two\n")
    record_git_state_of(repository, monkeypatch)
    store = tmp_path / "store"
    code = main(["run", str(_config_file(tmp_path)), "--store", str(store), "--require-clean"])
    assert code == 1
    assert "uncommitted changes" in capsys.readouterr().err
    assert not store.exists()


def test_barnet_run_reports_a_missing_configuration_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    assert main(["run", str(tmp_path / "absent.json"), "--store", str(tmp_path)]) == 2
    assert "invalid experiment configuration" in capsys.readouterr().err


def test_the_barnet_console_script_is_installed():
    scripts = {e.name: e.value for e in entry_points(group="console_scripts")}
    assert scripts["barnet"] == "barnet.experiments.cli:console"


def test_the_console_script_exits_with_the_command_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = str(_config_file(tmp_path))
    monkeypatch.setattr("sys.argv", ["barnet", "run", config, "--store", str(tmp_path / "s")])
    with pytest.raises(SystemExit) as stopped:
        console()
    assert stopped.value.code == 0


def test_barnet_run_refuses_to_replace_a_table_it_would_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """The rerun guard on the command line."""
    store = tmp_path / "store"
    assert main(["run", str(_config_file(tmp_path)), "--store", str(store)]) == 0
    table = (store / "parallel" / "results.parquet").read_bytes()
    capsys.readouterr()
    assert main(["run", str(_config_file(tmp_path, seed=6)), "--store", str(store)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("barnet run: this run would replace the stored experiment")
    assert "configuration changed" in error
    assert "--replace" in error
    assert (store / "parallel" / "results.parquet").read_bytes() == table


def test_barnet_run_replace_writes_the_table_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    store = tmp_path / "store"
    assert main(["run", str(_config_file(tmp_path)), "--store", str(store)]) == 0
    capsys.readouterr()
    code = main(["run", str(_config_file(tmp_path, seed=6)), "--store", str(store), "--replace"])
    assert code == 0
    output = capsys.readouterr().out
    assert "replaced the stored table of 12 runs" in output
    assert "barnet prune" in output


def test_barnet_run_replace_says_when_the_replaced_table_was_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    store = tmp_path / "store"
    assert main(["run", str(_config_file(tmp_path)), "--store", str(store)]) == 0
    (store / "parallel" / "results.parquet").write_text("not a table")
    capsys.readouterr()
    assert main(["run", str(_config_file(tmp_path)), "--store", str(store), "--replace"]) == 0
    assert "replaced the stored table which could not be read" in capsys.readouterr().out
