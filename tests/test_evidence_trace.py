"""The evidence trace: evidence lines linked to stored experiments."""

from pathlib import Path
from typing import Any

import pytest

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from barnet.experiments.cli import main
from barnet.experiments.index import EvidenceReport, StoreIndexError, trace_evidence
from tests.experiment_support import make_repository, record_git_state_of

W_MARKET: dict[str, Any] = talamas_w(delta=0.95).model_dump(mode="json")
#: A research project's layout, given in its settings (``[tool.barnet]``).
SETTINGS = """[tool.barnet]
configs = "analytical/experiments"
evidence = ["analytical/conjectures.md", "analytical/sessions/*.md"]
"""


def _config(name: str, **fields: Any) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": name,
            "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, 2]}],
            "replications": 2,
            "seed": 4,
            "metrics": [{"kind": "rates"}],
            "study": "k_sweep",
        }
        | fields
    )


def _commit(repo: Path, config: ExperimentConfig) -> str:
    path = Path("analytical") / "experiments" / "x" / f"{config.name}.json"
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(config.model_dump_json(indent=2))
    return path.as_posix()


def _citation(
    config: str, commit: str, seed: int = 4, replications: int = 2, extra: str = ""
) -> str:
    return (
        f"(`barnet run {config}`, R = {replications}, seed {seed}, commit {commit}{extra}, "
        "Python 3.12.3, barnet 0.1.0)"
    )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, str]:
    """A clean git tree, a store and a repository of committed configurations.

    Stored: ``current`` (today's code, clean), ``old`` (older code), ``changed`` (its
    committed file differs), ``dirtied`` (rows from a dirty tree). ``absent`` is committed
    but not stored. Returns the store, the repository and the clean commit.
    """
    git = make_repository(tmp_path / "git")
    record_git_state_of(git, monkeypatch)
    store, repo = tmp_path / "store", tmp_path / "repo"
    run_experiment(_config("current"), store)
    run_experiment(_config("old"), store, fingerprint="older-code")
    run_experiment(_config("changed"), store)
    commit = str(load_results(store, "current").table["commit"].iloc[0])[:7]
    (git / "file.txt").write_text("uncommitted\n")
    run_experiment(_config("dirtied"), store)
    for name in ("current", "old", "dirtied", "absent"):
        _commit(repo, _config(name))
    (repo / "pyproject.toml").write_text(SETTINGS)
    _commit(repo, _config("changed", study="collapse"))
    return store, repo, commit


def _trace(world: tuple[Path, Path, str], lines: list[str]) -> EvidenceReport:
    store, repo, _ = world
    text = "# Conjectures\n\n### C0 — a conjecture\n\n" + "\n".join(lines) + "\n"
    (repo / "analytical" / "conjectures.md").write_text(text)
    return trace_evidence([repo / "analytical" / "conjectures.md"], store, repo)


def _line(name: str, commit: str, **citation: Any) -> str:
    config = f"analytical/experiments/x/{name}.json"
    return (
        f"- 2026-11-29 · `simulation` · C0 holds: 3 sweeps {_citation(config, commit, **citation)}"
    )


@pytest.mark.parametrize(
    ("name", "status"),
    [
        ("current", "current"),
        ("old", "code changed"),
        ("changed", "config changed"),
        ("dirtied", "dirty"),
        ("absent", "missing"),
    ],
)
def test_each_stored_state_gets_its_status(world: tuple[Path, Path, str], name: str, status: str):
    report = _trace(world, [_line(name, world[2])])
    (traced,) = report.lines
    assert traced.status == status


def test_a_line_whose_seed_differs_from_the_stored_experiment_is_a_mismatch(
    world: tuple[Path, Path, str],
):
    (traced,) = _trace(world, [_line("current", world[2], seed=9)]).lines
    assert traced.status == "mismatch"
    assert any("seed" in condition.detail for condition in traced.conditions)


def test_a_line_whose_commit_differs_from_the_stored_rows_is_a_mismatch(
    world: tuple[Path, Path, str],
):
    (traced,) = _trace(world, [_line("current", "abcdef0")]).lines
    assert traced.status == "mismatch"
    assert any("commit" in condition.detail for condition in traced.conditions)


def test_lines_citing_no_experiment_are_listed_apart(world: tuple[Path, Path, str]):
    report = _trace(
        world,
        [
            "- 2026-11-25 · `numerical` · 40 random markets checked by a throwaway script.",
            "- 2026-11-25 · `sketch` · a proof sketch.",
        ],
    )
    assert [t.status for t in report.lines] == [None, None]
    assert [t.evidence.kind for t in report.lines] == ["numerical", "sketch"]


def test_the_conjecture_comes_from_the_heading_or_the_description(
    world: tuple[Path, Path, str],
):
    store, repo, commit = world
    note = repo / "analytical" / "sessions" / "note.md"
    note.parent.mkdir(parents=True)
    config = "analytical/experiments/x/current.json"
    note.write_text(
        "# Handoff\n\n### 1. A finding\n\n"
        f"2026-11-29 · simulation · C99 recovery: 5 markets {_citation(config, commit)}\n"
        f"2026-11-29 · simulation · no conjecture named {_citation(config, commit)}\n"
        "```bash\nuv run barnet run analytical/experiments/x/current.json\n```\n"
    )
    report = trace_evidence([note], store, repo)
    assert [t.evidence.conjecture for t in report.lines] == ["C99", None]
    assert [t.evidence.line for t in report.lines] == [5, 6]


def test_a_repeated_citation_is_checked_once(world: tuple[Path, Path, str]):
    report = _trace(world, [_line("current", world[2])] * 3)
    assert len(report.lines) == 3
    assert report.checked == 1


def test_the_report_counts_statuses_and_explains_them(world: tuple[Path, Path, str]):
    report = _trace(world, [_line("current", world[2]), _line("old", world[2])])
    markdown = report.markdown()
    assert "| current | 1 |" in markdown
    assert "| code changed | 1 |" in markdown
    assert "valid as recorded" in markdown
    assert "## C0" in markdown


def test_barnet_evidence_writes_the_report(
    world: tuple[Path, Path, str], capsys: pytest.CaptureFixture[str]
):
    store, repo, commit = world
    (repo / "analytical" / "conjectures.md").write_text(
        "### C0\n\n" + _line("current", commit) + "\n"
    )
    out = repo / "checklist.md"
    arguments = ["evidence", "--store", str(store), "--repo", str(repo), "--write", str(out)]
    assert main(arguments) == 0
    assert "| current | 1 |" in out.read_text()
    assert "| current | 1 |" in capsys.readouterr().out


def test_a_citation_the_trace_cannot_read_is_unreadable(world: tuple[Path, Path, str]):
    config = "analytical/experiments/x/current.json"
    line = f"- 2026-11-29 · `simulation` · C0: (`barnet run {config}`, R=2)"
    (traced,) = _trace(world, [line]).lines
    assert traced.status == "unreadable"


def test_a_line_citing_no_commit_is_a_mismatch(world: tuple[Path, Path, str]):
    config = "analytical/experiments/x/current.json"
    line = f"- 2026-11-29 · `simulation` · C0: (`barnet run {config}`, R = 2, seed 4, Python 3)"
    (traced,) = _trace(world, [line]).lines
    assert traced.status == "mismatch"
    assert any(c.detail == "no commit cited" for c in traced.conditions)


def test_a_line_stating_a_dirty_tree_over_clean_rows_is_a_mismatch(
    world: tuple[Path, Path, str],
):
    (traced,) = _trace(world, [_line("current", world[2], extra=", dirty tree")]).lines
    assert traced.status == "mismatch"


def test_a_stated_fingerprint_count_is_compared(world: tuple[Path, Path, str]):
    (traced,) = _trace(world, [_line("current", world[2], extra=", 2 code fingerprints")]).lines
    assert traced.status == "mismatch"
    assert any("code fingerprints" in c.detail for c in traced.conditions)


def test_counts_are_also_given_per_conjecture(world: tuple[Path, Path, str]):
    markdown = _trace(world, [_line("current", world[2]), _line("old", world[2])]).markdown()
    assert "Lines: code changed 1, current 1." in markdown


def test_a_missing_store_is_an_error(tmp_path: Path):
    with pytest.raises(StoreIndexError, match="no store"):
        trace_evidence([], tmp_path / "nowhere", tmp_path)
