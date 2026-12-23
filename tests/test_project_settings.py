"""Project settings and plugins: ``[tool.barnet]`` in a project's ``pyproject.toml``.

A project (such as a research repository) tells barnet which plugin
modules to import, where its committed configurations live, and which files the
evidence trace reads.
"""

import uuid
from pathlib import Path
from typing import Any

import pytest

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.experiments.cli import main
from barnet.experiments.index import catalog, evidence_files
from barnet.experiments.project import (
    ProjectError,
    ProjectSettings,
    load_plugins,
    project_settings,
)

W_MARKET: dict[str, Any] = talamas_w(delta=0.95).model_dump(mode="json")


def _config(name: str, **fields: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": name,
        "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "replications": 1,
        "seed": 4,
        "metrics": [{"kind": "rates"}],
    }
    return ExperimentConfig.model_validate(data | fields)


def _project(path: Path, settings: str = "") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "pyproject.toml").write_text(f'[project]\nname = "p"\n\n{settings}')
    return path


def _plugin(project: Path, body: str) -> str:
    """Write a plugin module with a unique name into ``project``; return its name."""
    name = f"plugin_{uuid.uuid4().hex}"
    (project / f"{name}.py").write_text(body)
    return name


def test_without_settings_the_defaults_apply(tmp_path: Path):
    assert project_settings(_project(tmp_path)) == ProjectSettings()
    assert project_settings(tmp_path / "no-pyproject") == ProjectSettings()
    assert ProjectSettings() == ProjectSettings(plugins=(), configs=Path("configs"), evidence=())


def test_invalid_settings_are_an_error_naming_the_table(tmp_path: Path):
    project = _project(tmp_path, '[tool.barnet]\nconfig = "typo"\n')
    with pytest.raises(ProjectError, match=r"\[tool\.barnet\]"):
        project_settings(project)


def test_a_plugin_registers_a_study_that_analyze_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    project = _project(tmp_path / "project")
    study = f"toy_{uuid.uuid4().hex[:8]}"
    module = _plugin(
        project,
        "from barnet.analysis.studies import Study, register_study\n"
        f'register_study(Study("{study}", "A study registered by a plugin"))\n',
    )
    _project(project, f'[tool.barnet]\nplugins = ["{module}"]\n')
    config = _config("toy", study=study)
    store = tmp_path / "store"
    run_experiment(config, store)
    path = tmp_path / "toy.json"
    path.write_text(config.model_dump_json())
    arguments = ["analyze", str(path), "--store", str(store), "--repo", str(project)]
    arguments.append("--allow-mixed")  # the test run may come from a dirty tree
    assert main(arguments) == 0
    assert "A study registered by a plugin" in capsys.readouterr().out


def test_a_plugin_registers_a_metric_that_experiments_record(tmp_path: Path):
    project = _project(tmp_path / "project")
    kind = f"toy_{uuid.uuid4().hex[:8]}"
    module = _plugin(
        project,
        "from typing import Literal\n"
        "from barnet import Metric\n"
        "from barnet.metrics import rates\n"
        "from barnet.registries import metrics\n"
        "@metrics.register\n"
        "class Toy(Metric):\n"
        f'    kind: Literal["{kind}"] = "{kind}"\n'
        "    def columns(self):\n"
        '        return ("toy_trade_rate",)\n'
        "    def values(self, outcome, reference):\n"
        '        return {"toy_trade_rate": rates(outcome).trade}\n',
    )
    _project(project, f'[tool.barnet]\nplugins = ["{module}"]\n')
    load_plugins(project)
    results = run_experiment(
        _config("toy_metric", metrics=[{"kind": "rates"}, {"kind": kind}]), tmp_path / "store"
    )
    assert (results.table["toy_trade_rate"] == results.table["trade_rate"]).all()


@pytest.mark.parametrize("command", ["run", "analyze", "index", "evidence"])
def test_a_plugin_that_cannot_be_imported_is_a_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
):
    project = _project(tmp_path / "project", '[tool.barnet]\nplugins = ["no_such_plugin"]\n')
    store = tmp_path / "store"
    store.mkdir()
    path = tmp_path / "toy.json"
    path.write_text(_config("toy").model_dump_json())
    config = [str(path)] if command in {"run", "analyze"} else []
    assert main([command, *config, "--store", str(store), "--repo", str(project)]) == 1
    error = capsys.readouterr().err
    assert "no_such_plugin" in error
    assert "[tool.barnet] plugins" in error


def test_the_catalog_finds_committed_configurations_where_the_settings_say(tmp_path: Path):
    store = tmp_path / "store"
    run_experiment(_config("alpha"), store)
    project = _project(tmp_path / "project", '[tool.barnet]\nconfigs = "setups"\n')
    (project / "setups").mkdir()
    (project / "setups" / "alpha.json").write_text(_config("alpha").model_dump_json())
    (row,) = catalog(store, project).to_dict("records")
    assert row["config_file"] == "setups/alpha.json"
    assert bool(row["config_matches"])


def test_by_default_committed_configurations_are_in_configs(tmp_path: Path):
    store = tmp_path / "store"
    run_experiment(_config("alpha"), store)
    project = _project(tmp_path / "project")
    (project / "configs").mkdir()
    (project / "configs" / "alpha.json").write_text(_config("alpha").model_dump_json())
    (row,) = catalog(store, project).to_dict("records")
    assert row["config_file"] == "configs/alpha.json"


def test_the_evidence_files_are_the_configured_patterns_in_order(tmp_path: Path):
    project = _project(
        tmp_path, '[tool.barnet]\nevidence = ["claims.md", "notes/*.md", "missing.md"]\n'
    )
    (project / "notes").mkdir()
    for name in ("b.md", "a.md"):
        (project / "notes" / name).write_text("")
    (project / "claims.md").write_text("")
    assert [p.relative_to(project).as_posix() for p in evidence_files(project)] == [
        "claims.md",
        "notes/a.md",
        "notes/b.md",
    ]


def test_with_no_evidence_setting_no_files_are_traced(tmp_path: Path):
    project = _project(tmp_path)
    (project / "analytical").mkdir()
    (project / "analytical" / "conjectures.md").write_text("")
    assert evidence_files(project) == []
