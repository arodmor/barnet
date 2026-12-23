"""Check barnet's distribution as a user would install it (``make dist-check``).

1. Build the sdist and the wheel (the wheel from the sdist, as ``uv build`` does).
2. Check both with ``twine check``.
3. Install the wheel into a clean virtual environment.
4. There, run the README quickstart and ``barnet --help``.
5. Check that the installed version is the wheel's, and that the recorded commit and
   dirty flag are this checkout's.
6. Fail on any file in the wheel outside ``barnet/`` and its metadata.

With ``--out DIR`` the checked sdist and wheel are kept in ``DIR``, so a release
publishes exactly the files that were checked; otherwise everything is built in a
temporary directory.

Exit codes: 0 when every step passes, 1 when a step fails (the message says which).
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "barnet/"
#: The twine that checks the distribution, pinned so the check does not drift.
TWINE = "twine==7.0.0"


class DistCheckError(RuntimeError):
    """A step of the distribution check failed."""


def wheel_version(name: str) -> str:
    """Return the version in a wheel's file name (``barnet-<version>-<tags>.whl``)."""
    return name.split("-")[1]


def unexpected_files(names: list[str]) -> list[str]:
    """Return the files of a wheel outside ``barnet/`` and its ``.dist-info`` metadata."""
    return [
        n
        for n in names
        if not n.startswith(PACKAGE) and not n.split("/", 1)[0].endswith(".dist-info")
    ]


def quickstart(readme: str) -> str:
    """Return the README's quickstart: its first Python code block."""
    found = re.search(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    if found is None:
        raise DistCheckError("the README has no Python block")
    return found.group(1)


def _run(*args: str | Path, cwd: Path | None = None) -> str:
    result = subprocess.run(
        [str(a) for a in args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise DistCheckError(f"{' '.join(map(str, args))} failed:\n{result.stderr}{result.stdout}")
    return result.stdout


def check(out: Path, scratch: Path) -> str:
    """Run every step, building into ``out`` and installing under ``scratch``.

    Returns a summary of what was checked.
    """
    _run("uv", "build", "--out-dir", out, cwd=ROOT)
    wheels, sdists = sorted(out.glob("*.whl")), sorted(out.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise DistCheckError(f"expected one wheel and one sdist in {out}")
    wheel = wheels[0]
    _run("uvx", "--from", TWINE, "twine", "check", "--strict", wheel, sdists[0])
    with zipfile.ZipFile(wheel) as archive:
        extra = unexpected_files(archive.namelist())
    if extra:
        raise DistCheckError(f"files outside the package in the wheel: {extra}")
    env = scratch / "venv"
    _run("uv", "venv", "--quiet", env)
    python = env / "bin" / "python"
    _run("uv", "pip", "install", "--quiet", "--python", python, wheel)
    work = scratch / "work"
    work.mkdir()
    (work / "quickstart.py").write_text(quickstart((ROOT / "README.md").read_text()))
    _run(python, "quickstart.py", cwd=work)
    _run(env / "bin" / "barnet", "--help", cwd=work)
    probe = (
        "import json, barnet; from barnet.experiments.provenance import source_state; "
        "s = source_state(); print(json.dumps([barnet.__version__, s.commit, s.dirty]))"
    )
    version, commit, dirty = json.loads(_run(python, "-c", probe, cwd=work))
    head = _run("git", "rev-parse", "HEAD", cwd=ROOT).strip()
    changes = bool(_run("git", "status", "--porcelain", "--untracked-files=no", cwd=ROOT).strip())
    if version != wheel_version(wheel.name):
        raise DistCheckError(f"installed version {version} is not the wheel's {wheel.name}")
    if (commit, dirty) != (head, changes):
        raise DistCheckError(
            f"recorded commit {commit} (dirty {dirty}), but the checkout is {head} "
            f"(dirty {changes})"
        )
    return f"{wheel.name}: twine ok, quickstart ran, commit {commit[:9]} (dirty {dirty})"


def main(argv: list[str] | None = None) -> int:
    """Run the check (``--out DIR`` keeps the built files) and report."""
    parser = argparse.ArgumentParser(description="Check barnet's distribution.")
    parser.add_argument("--out", type=Path, help="keep the checked sdist and wheel here")
    arguments = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="barnet-dist-") as directory:
        scratch = Path(directory)
        out = arguments.out if arguments.out is not None else scratch / "dist"
        try:
            summary = check(out, scratch)
        except DistCheckError as error:
            print(f"dist-check: {error}", file=sys.stderr)  # noqa: T201  reason: script output
            return 1
    print(f"dist-check: clean. {summary}")  # noqa: T201  reason: script output
    return 0


if __name__ == "__main__":
    sys.exit(main())
