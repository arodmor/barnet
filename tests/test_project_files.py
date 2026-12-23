"""The README's quickstart runs, and the public API is importable and documented."""

import importlib
import inspect
import pkgutil
from pathlib import Path

import pytest

import barnet
from tests.script_support import load_script

ROOT = Path(__file__).resolve().parents[1]


def _quickstart() -> str:
    return str(load_script("dist_check").quickstart((ROOT / "README.md").read_text()))


def test_the_readme_quickstart_runs_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.chdir(tmp_path)
    exec(compile(_quickstart(), "README.md", "exec"), {})
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].split() == [
        "population.depth",
        "trade_rate",
        "price_variance",
        "dispersion_gap",
    ]
    assert len(printed) == 1 + 4
    assert (tmp_path / "experiments" / "quickstart" / "results.parquet").exists()


def _public_modules() -> list[str]:
    modules = pkgutil.walk_packages(barnet.__path__, prefix="barnet.")
    public = [m.name for m in modules if not any(p.startswith("_") for p in m.name.split("."))]
    return ["barnet", *public]


@pytest.mark.parametrize("name", _public_modules())
def test_every_public_name_imports_and_has_a_docstring(name: str):
    module = importlib.import_module(name)
    assert inspect.getdoc(module), f"{name} has no docstring"
    for public in getattr(module, "__all__", ()):
        assert hasattr(module, public), f"{name}.__all__ lists {public!r}, which is missing"
        value = getattr(module, public)
        if inspect.isclass(value) or inspect.isfunction(value):
            assert inspect.getdoc(value), f"{name}.{public} has no docstring"


def _makefile_recipe(target: str) -> str:
    lines = (ROOT / "Makefile").read_text().splitlines()
    start = lines.index(f"{target}:")
    return lines[start + 1].strip()


def _yaml_list_after(text: str, key: str) -> list[str]:
    """Return the ``- item`` lines that follow ``key:`` in a YAML file read as text."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"{key}:")
    items: list[str] = []
    for line in lines[start + 1 :]:
        if not line.strip().startswith("- "):
            break
        items.append(line.strip()[2:])
    return items


def _rtd() -> str:
    return (ROOT / ".readthedocs.yaml").read_text()


def _ci_docs() -> str:
    return (ROOT / ".github" / "workflows" / "docs.yml").read_text()


def test_read_the_docs_runs_the_make_docs_command():
    # The same sphinx-build call, writing where Read the Docs serves from.
    html = _makefile_recipe("docs").replace("docs/_build/html", "$READTHEDOCS_OUTPUT/html")
    assert _yaml_list_after(_rtd(), "html") == [html]


def test_read_the_docs_installs_the_locked_docs_group_as_ci_does():
    assert _yaml_list_after(_rtd(), "install") == ["uv sync --locked --group docs"]
    assert "- run: uv sync --locked --group docs" in _ci_docs()


def test_read_the_docs_uses_cis_uv_and_the_project_python():
    uv_version = _ci_docs().split('UV_VERSION: "')[1].split('"')[0]
    assert _yaml_list_after(_rtd(), "create_environment") == [f"pip install uv=={uv_version}"]
    python = (ROOT / ".python-version").read_text().strip()
    assert f'python: "{python}"' in _rtd()


def test_read_the_docs_installs_cis_latex_packages():
    latex = _ci_docs().split("--no-install-recommends")[1].split("\n      - run:")[0].split()
    apt = _rtd().split("apt_packages: [")[1].split("]")[0].replace(",", " ").split()
    assert apt == latex
