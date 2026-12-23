"""The distribution check's pure parts; `make dist-check` runs it all."""

from types import ModuleType

from tests.script_support import load_script


def _script() -> ModuleType:
    return load_script("dist_check")


def test_the_wheel_version_is_read_from_its_file_name():
    name = "barnet-0.1.dev191+g0146641f1-py3-none-any.whl"
    assert _script().wheel_version(name) == "0.1.dev191+g0146641f1"


def test_only_the_package_and_its_metadata_belong_in_the_wheel():
    files = [
        "barnet/__init__.py",
        "barnet/_build.py",
        "barnet-0.1.0.dist-info/METADATA",
        "barnet-0.1.0.dist-info/licenses/LICENSE",
        "tests/test_package.py",
        "notes/spec.md",
    ]
    assert _script().unexpected_files(files) == ["tests/test_package.py", "notes/spec.md"]


def test_the_quickstart_is_the_first_python_block_of_the_readme():
    readme = (
        "# x\n\n```bash\npip install x\n```\n\n```python\nprint(1)\n```\n\n```python\n2\n```\n"
    )
    assert _script().quickstart(readme) == "print(1)\n"
