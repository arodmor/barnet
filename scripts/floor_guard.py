"""Diff-scoped guard for the CONSTRAINTS.md floor.

Flags the moves that lower the quality bar between a base ref and the working
tree: a silenced checker without a stated reason, unfinished work, a test made
easier (skip/xfail added, test file deleted, net loss of assertions), a weakened
or removed rule in CONSTRAINTS.md, and a new exception row.

Findings name the rule and the location, never the matched text.

Exit codes: 0 clean, 1 at least one violation, 2 the guard could not run.

Adapted from the floor-guard reference in addyosmani/agent-skills (MIT); see
``.claude/skills/THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

CONSTRAINTS_FILE = "CONSTRAINTS.md"
IGNORE_FILE = ".floorguardignore"

SUPPRESSION = re.compile(
    r"#\s*(noqa|type:\s*ignore|pyright:\s*ignore|pragma:\s*no\s*cover|ruff:\s*noqa)"
)
REASON = re.compile(r"reason:", re.IGNORECASE)
UNFINISHED = re.compile(
    r"raise\s+NotImplementedError|\b(TODO|FIXME|XXX)\b|except\b[^:]*:\s*pass\b|\bpass\s*#\s*stub"
)
#: An ``except`` clause ending its line, and a ``pass`` alone on the next one.
EXCEPT_CLAUSE = re.compile(r"^\s*except\b[^:]*:\s*(#.*)?$")
BARE_PASS = re.compile(r"^\s*pass\b")
TEST_EASIER = re.compile(r"pytest\.mark\.(skip|skipif|xfail)\b|pytest\.(skip|xfail)\(")
ASSERTION = re.compile(r"\bassert\b|pytest\.raises\(|pytest\.approx\(|pytest\.warns\(")
EXCEPTION_ROW = re.compile(r"^\|\s*[WE]\d+\s*\|")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
MIN_BEFORE = re.compile(r"(>=|>|≥|at least|minimum|\bmin\b|no less than|not fall|not drop)\s*$")
MAX_BEFORE = re.compile(
    r"(<=|<|≤|at most|maximum|\bmax\b|no more than|under|below|not grow|not exceed)\s*$"
)
MIN_AFTER = re.compile(r"^\s*\S*\s*(?:\|\s*)?(or more|or higher|must not fall|must not drop)")
MAX_AFTER = re.compile(r"^\s*\S*\s*(?:\|\s*)?(or less|or lower|must not grow|must not exceed)")
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)")


class GuardError(Exception):
    """The guard could not inspect the repository (exit code 2)."""


@dataclass(frozen=True)
class DiffLine:
    """One added or removed line of the diff, located in the new or base file."""

    path: str
    line: int
    text: str


@dataclass(frozen=True)
class Diff:
    """Parsed diff between the merge base and the working tree."""

    added: list[DiffLine]
    removed: list[DiffLine]
    deleted_files: list[str]


@dataclass(frozen=True)
class Finding:
    """A floor violation: the rule broken and where."""

    rule: str
    where: str


def _git(args: list[str], cwd: Path, *, diff_exit_ok: bool = False) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode == 0 or (diff_exit_ok and result.returncode == 1):
        return result.stdout
    raise GuardError(f"git {' '.join(args)} failed: {result.stderr.strip()}")


def collect_diff(repo: Path, base: str) -> Diff:
    """Diff the working tree, including untracked files, against the merge base with ``base``.

    Raises
    ------
    GuardError
        If ``repo`` is not a git work tree or has no merge base with ``base``.
    """
    top = Path(_git(["rev-parse", "--show-toplevel"], repo).strip())
    merge_base = _git(["merge-base", base, "HEAD"], top).strip()
    chunks = [_git(["diff", "--unified=0", merge_base, "--"], top)]
    untracked = _git(["ls-files", "--others", "--exclude-standard"], top).split()
    chunks += [
        _git(["diff", "--no-index", "--unified=0", "/dev/null", f], top, diff_exit_ok=True)
        for f in untracked
    ]
    return parse_diff("\n".join(chunks))


def _strip_prefix(path: str) -> str:
    return re.sub(r"^[ab]/", "", path.rstrip("\t"))


def parse_diff(text: str) -> Diff:
    """Parse unified diff text into added lines, removed lines and deleted files."""
    added: list[DiffLine] = []
    removed: list[DiffLine] = []
    deleted: list[str] = []
    old_path = new_path = ""
    in_header = False
    old_no = new_no = 0
    for raw in text.splitlines():
        if raw.startswith("diff "):
            in_header = True
        elif raw.startswith("@@"):
            in_header = False
            if match := HUNK.match(raw):
                old_no, new_no = int(match[1]), int(match[2])
        elif in_header:
            if raw.startswith("--- "):
                old_path = _strip_prefix(raw[4:])
            elif raw.startswith("+++ "):
                target = _strip_prefix(raw[4:])
                new_path = old_path if target == "/dev/null" else target
                if target == "/dev/null":
                    deleted.append(old_path)
        elif raw.startswith("+"):
            added.append(DiffLine(new_path, new_no, raw[1:]))
            new_no += 1
        elif raw.startswith("-"):
            removed.append(DiffLine(old_path, old_no, raw[1:]))
            old_no += 1
    return Diff(added, removed, deleted)


def _is_test_file(path: str) -> bool:
    return fnmatch.fnmatch(Path(path).name, "test_*.py")


def _code_findings(diff: Diff, ignored: list[str]) -> list[Finding]:
    def considered(path: str) -> bool:
        return path.endswith(".py") and not any(fnmatch.fnmatch(path, g) for g in ignored)

    findings: list[Finding] = []
    previous: DiffLine | None = None
    for line in diff.added:
        after, previous = previous, line
        if not considered(line.path):
            continue
        where = f"{line.path}:{line.line}"
        follows_except = (
            after is not None
            and (after.path, after.line + 1) == (line.path, line.line)
            and EXCEPT_CLAUSE.match(after.text) is not None
        )
        if follows_except and BARE_PASS.match(line.text):
            findings.append(Finding("unfinished-work", where))
        if SUPPRESSION.search(line.text) and not REASON.search(line.text):
            findings.append(Finding("silenced-checker-without-reason", where))
        if UNFINISHED.search(line.text):
            findings.append(Finding("unfinished-work", where))
        if TEST_EASIER.search(line.text):
            findings.append(Finding("test-made-easier", where))
    findings += [
        Finding("test-deleted", f"{path} (deleted)")
        for path in diff.deleted_files
        if _is_test_file(path) and considered(path)
    ]
    net: Counter[str] = Counter()
    for line in diff.removed:
        if _is_test_file(line.path) and line.path not in diff.deleted_files:
            net[line.path] -= len(ASSERTION.findall(line.text))
    for line in diff.added:
        if _is_test_file(line.path):
            net[line.path] += len(ASSERTION.findall(line.text))
    findings += [
        Finding("assertions-removed", f"{path} (net {count})")
        for path, count in sorted(net.items())
        if count < 0 and considered(path)
    ]
    return findings


def _rule_key(text: str) -> str | None:
    stripped = text.strip()
    if stripped.startswith("|"):
        cells = [c.strip() for c in stripped.split("|") if c.strip()]
        if not cells or set(cells[0]) <= {"-", ":"}:
            return None
        return cells[0]
    if stripped.startswith(("- ", "* ")):
        return stripped[2:].split(":")[0].strip()
    return None


def _thresholds(text: str) -> list[tuple[float, str | None]]:
    found: list[tuple[float, str | None]] = []
    for match in NUMBER.finditer(text):
        before = text[max(0, match.start() - 24) : match.start()].lower()
        after = text[match.end() : match.end() + 40].lower()
        direction: str | None = None
        if MIN_BEFORE.search(before) or MIN_AFTER.search(after):
            direction = "min"
        elif MAX_BEFORE.search(before) or MAX_AFTER.search(after):
            direction = "max"
        found.append((float(match[0]), direction))
    return found


def _loosening(old: str, new: str) -> str | None:
    before, after = _thresholds(old), _thresholds(new)
    for direction in ("min", "max", None):
        was = [n for n, d in before if d == direction]
        now = [n for n, d in after if d == direction]
        for i, old_value in enumerate(was):
            if i >= len(now):
                return "threshold-removed"
            new_value = now[i]
            if new_value == old_value:
                continue
            if direction is None:
                return "threshold-changed"
            if (direction == "min" and new_value < old_value) or (
                direction == "max" and new_value > old_value
            ):
                return "threshold-loosened"
    return None


def _constraints_findings(diff: Diff) -> list[Finding]:
    def in_constraints(line: DiffLine) -> bool:
        return line.path == CONSTRAINTS_FILE

    findings = [
        Finding("new-exception", f"{line.path}:{line.line}")
        for line in diff.added
        if in_constraints(line) and EXCEPTION_ROW.match(line.text.strip())
    ]
    added_rules = {
        key: line
        for line in diff.added
        if in_constraints(line) and (key := _rule_key(line.text)) is not None
    }
    for old in diff.removed:
        key = _rule_key(old.text) if in_constraints(old) else None
        if key is None:
            continue
        where = f"{old.path}:{old.line} (removed)"
        new = added_rules.get(key)
        if new is None:
            if not EXCEPTION_ROW.match(old.text.strip()):
                findings.append(Finding("rule-removed", where))
            continue
        if verdict := _loosening(old.text, new.text):
            findings.append(Finding(verdict, f"{where} -> {new.path}:{new.line}"))
    return findings


def check(diff: Diff, ignored: list[str]) -> list[Finding]:
    """Return every floor violation in ``diff``, skipping code paths matching ``ignored`` globs."""
    return _code_findings(diff, ignored) + _constraints_findings(diff)


def _read_ignore(repo: Path) -> list[str]:
    path = repo / IGNORE_FILE
    if not path.exists():
        return []
    lines = (ln.strip() for ln in path.read_text().splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def main(argv: list[str] | None = None) -> int:
    """Run the guard on the current repository and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--base", default="origin/main", help="ref to diff against")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="path inside the repo")
    args = parser.parse_args(argv)
    try:
        top = Path(_git(["rev-parse", "--show-toplevel"], args.repo).strip())
        findings = check(collect_diff(top, args.base), _read_ignore(top))
    except GuardError as err:
        sys.stderr.write(f"floor-guard: cannot run: {err}\n")
        return 2
    if not findings:
        sys.stdout.write("floor-guard: clean\n")
        return 0
    sys.stderr.write(f"floor-guard: {len(findings)} floor violation(s):\n")
    for finding in findings:
        sys.stderr.write(f"  [{finding.rule}] {finding.where}\n")
    sys.stderr.write(
        "Each lowers the bar. Fix the code, add 'reason: ...' to a justified suppression, "
        "or record a tracked exception in CONSTRAINTS.md.\n"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
