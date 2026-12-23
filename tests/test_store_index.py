"""The index over a store: the catalog of experiments."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from barnet.experiments.cli import main
from barnet.experiments.index import StoreIndexError, catalog, prune, query
from barnet.experiments.provenance import code_fingerprint
from tests.experiment_support import RANDOM_3X3, make_repository, record_git_state_of

W_MARKET: dict[str, Any] = talamas_w(delta=0.95).model_dump(mode="json")


def _alpha(**fields: Any) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "alpha",
            "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, 2]}],
            "replications": 2,
            "seed": 4,
            "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
            "study": "k_sweep",
        }
        | fields
    )


def _beta() -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "beta",
            "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, None]}],
            "replications": 3,
            "seed": 5,
            "metrics": [{"kind": "rates"}],
            "sample": {
                "method": "random",
                "size": 4,
                "parameters": [{"path": "market.delta", "low": 0.8, "high": 0.95}],
            },
        }
    )


def _commit_config(repo: Path, config: ExperimentConfig) -> Path:
    path = repo / "configs" / "phase-x" / f"{config.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.model_dump_json(indent=2))
    return path


@pytest.fixture
def stored(tmp_path: Path) -> tuple[Path, Path]:
    """A store with alpha and beta, and a repository committing alpha's configuration."""
    store, repo = tmp_path / "store", tmp_path / "repo"
    run_experiment(_alpha(), store)
    run_experiment(_beta(), store)
    _commit_config(repo, _alpha())
    return store, repo


def _row(table: pd.DataFrame, name: str) -> "pd.Series[Any]":
    row = table.set_index("name").loc[name]
    assert isinstance(row, pd.Series)
    return row


def test_the_catalog_has_one_row_per_experiment_with_its_design(stored: tuple[Path, Path]):
    store, repo = stored
    table = catalog(store, repo)
    assert sorted(table["name"]) == ["alpha", "beta"]
    alpha, beta = _row(table, "alpha"), _row(table, "beta")
    assert (alpha["study"], alpha["axes"]) == ("k_sweep", "population.depth")
    assert pd.isna(alpha["sample"])
    assert (alpha["mode"], alpha["replications"], alpha["seed"]) == ("exact", 2, 4)
    assert beta["sample"] == "random, 4 points: market.delta"
    assert pd.isna(beta["study"])


def test_the_catalog_counts_runs_and_bytes(stored: tuple[Path, Path]):
    store, repo = stored
    alpha = _row(catalog(store, repo), "alpha")
    # Two depths x two replications; Market W is fixed, so one reference per seed.
    assert (alpha["population_runs"], alpha["reference_runs"]) == (4, 2)
    assert alpha["cache_records"] == 6
    assert alpha["table_bytes"] > 0
    assert alpha["cache_bytes"] > 0
    assert _row(catalog(store, repo), "beta")["sample_points"] == 4


def test_a_matching_committed_configuration_is_found(stored: tuple[Path, Path]):
    store, repo = stored
    alpha = _row(catalog(store, repo), "alpha")
    assert alpha["config_file"] == "configs/phase-x/alpha.json"
    assert bool(alpha["config_matches"])


def test_a_changed_committed_configuration_is_flagged(stored: tuple[Path, Path]):
    store, repo = stored
    _commit_config(repo, _alpha(seed=99))
    assert not bool(_row(catalog(store, repo), "alpha")["config_matches"])


def test_an_experiment_without_a_committed_configuration_is_marked(
    stored: tuple[Path, Path],
):
    store, repo = stored
    beta = _row(catalog(store, repo), "beta")
    assert pd.isna(beta["config_file"])
    assert pd.isna(beta["config_matches"])


def test_older_code_is_reported(tmp_path: Path):
    store, repo = tmp_path / "store", tmp_path / "repo"
    repo.mkdir()
    run_experiment(_alpha(), store, fingerprint="old-code")
    alpha = _row(catalog(store, repo), "alpha")
    assert alpha["fingerprints"] == "old-code"
    assert not bool(alpha["current_code"])


def test_todays_code_and_the_run_times_are_reported(tmp_path: Path):
    store, repo = tmp_path / "store", tmp_path / "repo"
    repo.mkdir()
    run_experiment(_alpha(), store)
    alpha = _row(catalog(store, repo), "alpha")
    assert alpha["fingerprints"] == code_fingerprint()
    assert bool(alpha["current_code"])
    assert alpha["first_run"] <= alpha["last_run"]


def test_an_invalid_committed_configuration_is_an_error(stored: tuple[Path, Path]):
    store, repo = stored
    (repo / "configs" / "phase-x" / "broken.json").write_text("{}")
    with pytest.raises(StoreIndexError, match=r"broken\.json is not a valid"):
        catalog(store, repo)


def test_two_files_defining_one_experiment_are_an_error(stored: tuple[Path, Path]):
    store, repo = stored
    _commit_config(repo, _alpha())
    copy = repo / "configs" / "phase-y" / "alpha.json"
    copy.parent.mkdir(parents=True)
    copy.write_text(_alpha().model_dump_json())
    with pytest.raises(StoreIndexError, match="both define experiment 'alpha'"):
        catalog(store, repo)


def test_barnet_index_prints_the_catalog(
    stored: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
):
    store, repo = stored
    assert main(["index", "--store", str(store), "--repo", str(repo)]) == 0
    output = capsys.readouterr().out
    assert "| alpha |" in output
    assert "| beta |" in output


def test_barnet_index_refuses_a_missing_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["index", "--store", str(tmp_path / "nowhere"), "--repo", str(tmp_path)]) == 1
    assert "no store" in capsys.readouterr().err


def test_rows_from_a_clean_and_a_dirty_tree_are_told_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repository = make_repository(tmp_path / "git")
    record_git_state_of(repository, monkeypatch)
    store = tmp_path / "store"
    run_experiment(_alpha(), store)
    assert not bool(_row(catalog(store, tmp_path), "alpha")["dirty"])
    (repository / "file.txt").write_text("changed\n")
    run_experiment(_alpha(name="delta"), store)
    assert bool(_row(catalog(store, tmp_path), "delta")["dirty"])


def _files(store: Path) -> dict[str, bytes]:
    return {str(p.relative_to(store)): p.read_bytes() for p in store.rglob("*") if p.is_file()}


def test_runs_hold_every_population_row_of_every_experiment(stored: tuple[Path, Path]):
    store, repo = stored
    runs = query(store, repo, "select experiment, count(*) as n from runs group by 1 order by 1")
    # alpha: 2 depths x 2 replications; beta: 2 depths x 4 sample points x 3 replications.
    assert runs.to_dict("records") == [
        {"experiment": "alpha", "n": 4},
        {"experiment": "beta", "n": 24},
    ]


def test_columns_that_differ_between_experiments_union_by_name(stored: tuple[Path, Path]):
    store, repo = stored
    found = query(
        store,
        repo,
        'select experiment, count("price_mean") as prices, count("market.delta") as deltas '
        "from runs group by 1 order by 1",
    )
    # Only alpha has price moments; only beta samples delta.
    assert found.to_dict("records") == [
        {"experiment": "alpha", "prices": 4, "deltas": 0},
        {"experiment": "beta", "prices": 0, "deltas": 24},
    ]


def test_a_run_shared_by_two_experiments_counts_once(tmp_path: Path):
    store = tmp_path / "store"
    run_experiment(_alpha(), store)
    run_experiment(_alpha(name="alpha-copy"), store)
    total = query(store, tmp_path, "select count(*) as n from runs")["n"].iloc[0]
    unique = query(store, tmp_path, "select count(*) as n from unique_runs")["n"].iloc[0]
    assert (total, unique) == (8, 4)


def test_references_and_the_catalog_are_views_too(stored: tuple[Path, Path]):
    store, repo = stored
    references = query(store, repo, "select count(*) as n from reference_runs")["n"].iloc[0]
    assert references == 2 + 12  # alpha: one per seed; beta: one per point and seed
    names = query(store, repo, "select name from experiments order by name")
    assert names["name"].tolist() == ["alpha", "beta"]


def test_optional_tables_include_only_the_experiments_that_have_them(
    stored: tuple[Path, Path],
):
    store, repo = stored
    samples = query(store, repo, "select distinct experiment from samples")
    assert samples["experiment"].tolist() == ["beta"]
    intervals = query(store, repo, "select count(*) as n from intervals")
    assert intervals["n"].iloc[0] == 0


def test_a_bad_query_is_a_clear_error(stored: tuple[Path, Path]):
    store, repo = stored
    with pytest.raises(StoreIndexError, match="query failed"):
        query(store, repo, "select nothing from nowhere")


def test_a_statement_other_than_select_is_refused(stored: tuple[Path, Path]):
    store, repo = stored
    with pytest.raises(StoreIndexError, match="only SELECT"):
        query(store, repo, f"copy (select 1) to '{store / 'alpha' / 'results.parquet'}'")


def test_queries_leave_the_store_unchanged(stored: tuple[Path, Path]):
    store, repo = stored
    before = _files(store)
    query(store, repo, "select * from runs")
    assert _files(store) == before


def _query_arguments(stored: tuple[Path, Path], sql: str) -> list[str]:
    store, repo = stored
    return ["query", sql, "--store", str(store), "--repo", str(repo)]


NAMES = "select name from experiments order by name"


def test_barnet_query_prints_a_table(
    stored: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
):
    assert main(_query_arguments(stored, NAMES)) == 0
    assert "| alpha |" in capsys.readouterr().out


def test_barnet_query_writes_csv(stored: tuple[Path, Path]):
    csv = stored[0].parent / "out.csv"
    assert main([*_query_arguments(stored, NAMES), "--csv", str(csv)]) == 0
    assert pd.read_csv(csv)["name"].tolist() == ["alpha", "beta"]


def test_barnet_query_writes_parquet(stored: tuple[Path, Path]):
    parquet = stored[0].parent / "out.parquet"
    assert main([*_query_arguments(stored, NAMES), "--parquet", str(parquet)]) == 0
    assert pd.read_parquet(parquet)["name"].tolist() == ["alpha", "beta"]


def test_barnet_query_fails_on_a_bad_query(stored: tuple[Path, Path]):
    assert main(_query_arguments(stored, "select nothing")) == 1


def test_barnet_query_needs_its_sql(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as stopped:
        main(["query"])
    assert stopped.value.code == 2
    assert "sql" in capsys.readouterr().err


def _cache(store: Path, name: str) -> set[str]:
    return {p.name for p in (store / name / "runs").iterdir()}


@pytest.fixture
def rerun(tmp_path: Path) -> tuple[Path, Path]:
    """alpha run under two code fingerprints (the first run's records unreferenced), with
    a leftover partial write; beta stored without a committed configuration."""
    store, repo = tmp_path / "store", tmp_path / "repo"
    run_experiment(_alpha(), store, fingerprint="first")
    run_experiment(_alpha(), store, fingerprint="second", replace=True)
    (store / "alpha" / "runs" / "interrupted.partial").write_text("{")
    run_experiment(_beta(), store)
    _commit_config(repo, _alpha())
    return store, repo


def test_a_dry_run_reports_unreferenced_records_and_deletes_nothing(
    rerun: tuple[Path, Path],
):
    store, repo = rerun
    before = _cache(store, "alpha")
    report = prune(store, repo)
    alpha = next(e for e in report.entries if e.experiment == "alpha")
    # Each fingerprint gave 6 records (4 population runs, 2 references); 6 are stale.
    assert (alpha.unreferenced, alpha.partial) == (6, 1)
    assert alpha.unreferenced_bytes > 0
    assert not report.applied
    assert _cache(store, "alpha") == before


def test_applying_deletes_exactly_the_unreferenced_records(rerun: tuple[Path, Path]):
    store, repo = rerun
    referenced = set(load_results(store, "alpha").table["run_id"])
    prune(store, repo, apply=True)
    assert _cache(store, "alpha") == {f"{run_id}.json" for run_id in referenced}
    # The experiment still loads, and a rerun of the same code reuses every run.
    again = run_experiment(_alpha(), store, fingerprint="second")
    assert (again.computed, again.reused) == (0, 6)


def test_experiments_without_a_committed_configuration_are_reported_not_deleted(
    rerun: tuple[Path, Path],
):
    store, repo = rerun
    report = prune(store, repo, apply=True)
    beta = next(e for e in report.entries if e.experiment == "beta")
    assert not beta.committed
    assert (store / "beta" / "results.parquet").exists()
    assert "beta" in report.markdown()


def test_barnet_prune_is_a_dry_run_by_default(
    rerun: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
):
    store, repo = rerun
    assert main(["prune", "--store", str(store), "--repo", str(repo)]) == 0
    assert "dry run" in capsys.readouterr().out
    assert len(_cache(store, "alpha")) == 13


def test_barnet_prune_deletes_with_apply(
    rerun: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
):
    store, repo = rerun
    assert main(["prune", "--store", str(store), "--repo", str(repo), "--apply"]) == 0
    assert "deleted" in capsys.readouterr().out
    assert len(_cache(store, "alpha")) == 6


def test_a_symlinked_run_cache_is_not_followed(rerun: tuple[Path, Path]):
    store, repo = rerun
    elsewhere = store.parent / "elsewhere"
    (store / "alpha" / "runs").rename(elsewhere)
    (store / "alpha" / "runs").symlink_to(elsewhere)
    before = {p.name for p in elsewhere.iterdir()}
    entry = next(e for e in prune(store, repo, apply=True).entries if e.experiment == "alpha")
    assert entry.unreferenced == 0
    assert {p.name for p in elsewhere.iterdir()} == before
