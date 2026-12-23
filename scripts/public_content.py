"""Export the public tree, and check that a tree is fit to publish.

``export REPO OUT [--commit REV]`` writes the files of a commit of REPO into the empty
directory OUT, leaving out exactly the paths in ``PRIVATE_PATHS`` and nothing else. It
copies bytes and file modes, never edits a file, and refuses a working tree with
uncommitted or untracked changes.

``check [ROOT]`` fails on what must not be published:

- ``private-path``: a file under one of ``PRIVATE_PATHS``;
- ``private-reference``: a reference to private material (``PRIVATE_REFERENCES``);
- ``conjecture-id``: a research conjecture ID (``C``, one or two digits and an optional
  lowercase letter) that the allowlist file does not allow for that path;
- ``allowlist-entry``: an allowlist entry that is not an ID, a path glob and a reason;
- ``pdf``: a PDF, by name or by content;
- ``size``: a file over ``MAX_BYTES``.

In a git repository it checks the tracked files; elsewhere, every file under ROOT.
Findings name the rule and the location, never the matched text.

Exit codes: 0 clean, 1 at least one finding, 2 the command could not run.
"""

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

#: Paths that stay in the private archive: a trailing slash means a directory.
PRIVATE_PATHS = (
    ".scratch/",
    "SESSION_START.md",
    "PLAN.md",
    "TODO.md",
    "docs/history/",
    ".claude/CLAUDE.md",
    # Exports this repository; it has nothing to do in the public one.
    ".github/workflows/export.yml",
)
#: References to material that stays private.
PRIVATE_REFERENCES = re.compile(
    r"barnet-research|\.scratch\b|SESSION_START|\bPLAN\.md\b|\bTODO\.md\b|docs/history\b"
)
CONJECTURE_ID = re.compile(r"\bC\d{1,2}[a-z]?\b")
ALLOWLIST = ".public-content-allow"
#: These name the private paths and references to find them, so they are exempt from
#: the text rules (the file rules still apply).
SELF_EXEMPT = frozenset(
    {"scripts/public_content.py", "tests/scripts/test_public_content.py", ALLOWLIST}
)
MAX_BYTES = 1024 * 1024
#: An allowlist entry: an ID and a path glob, before its ``# reason``.
ENTRY_FIELDS = 2


Rule = Literal[
    "private-path", "private-reference", "conjecture-id", "allowlist-entry", "pdf", "size"
]


class PublicContentError(RuntimeError):
    """The export or the check could not run (exit code 2)."""


@dataclass(frozen=True)
class Finding:
    """One reason a tree is not fit to publish, located without the matched text."""

    rule: Rule
    path: str
    line: int | None = None

    def __str__(self) -> str:
        """Return ``[rule] path`` or ``[rule] path:line``."""
        where = self.path if self.line is None else f"{self.path}:{self.line}"
        return f"[{self.rule}] {where}"


@dataclass(frozen=True)
class Allowed:
    """An allowlist entry: a conjecture ID allowed in the paths matching a glob."""

    conjecture: str
    glob: str

    def allows(self, conjecture: str, path: str) -> bool:
        """Return whether this entry allows ``conjecture`` in ``path``."""
        return conjecture == self.conjecture and fnmatch.fnmatch(path, self.glob)


@dataclass(frozen=True)
class _Blob:
    mode: str
    sha: str
    path: str


def is_private(path: str) -> bool:
    """Return whether a repository-relative POSIX path is under ``PRIVATE_PATHS``."""
    return any(path.startswith(p) if p.endswith("/") else path == p for p in PRIVATE_PATHS)


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], input=stdin, capture_output=True, check=False
    )
    if result.returncode != 0:
        raise PublicContentError(f"git {args[0]} failed: {result.stderr.decode().strip()}")
    return result.stdout


def export(repo: Path, commit: str, out: Path) -> list[str]:
    """Write the files of ``commit`` in ``repo`` to ``out``, without the private paths.

    Parameters
    ----------
    repo
        A git repository with a clean working tree.
    commit
        The revision to export.
    out
        An empty or missing directory.

    Returns
    -------
    list[str]
        The exported paths, relative to ``out``.

    Raises
    ------
    PublicContentError
        If the working tree has uncommitted or untracked changes, ``out`` is not empty,
        or the commit holds a submodule.
    """
    if _git(repo, "status", "--porcelain").strip():
        raise PublicContentError("the working tree has uncommitted or untracked changes")
    if out.exists() and any(out.iterdir()):
        raise PublicContentError(f"{out} is not empty")
    listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit)
    blobs: list[_Blob] = []
    for record in listing.split(b"\0"):
        if not record:
            continue
        meta, path = record.decode().split("\t", 1)
        mode, kind, sha = meta.split()
        if kind != "blob":
            raise PublicContentError(f"{path} is a {kind}; the export copies only files")
        if not is_private(path):
            blobs.append(_Blob(mode, sha, path))
    batch = _git(repo, "cat-file", "--batch", stdin=b"".join(f"{b.sha}\n".encode() for b in blobs))
    out.mkdir(parents=True, exist_ok=True)
    offset = 0
    for blob in blobs:
        header_end = batch.index(b"\n", offset)
        size = int(batch[offset:header_end].split()[2])
        content = batch[header_end + 1 : header_end + 1 + size]
        offset = header_end + 1 + size + 1
        target = out / blob.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if blob.mode == "120000":
            target.symlink_to(content.decode())
            continue
        target.write_bytes(content)
        target.chmod(0o755 if blob.mode == "100755" else 0o644)
    return [blob.path for blob in blobs]


def _files(root: Path) -> list[str]:
    if (root / ".git").exists():
        listed = _git(root, "ls-files", "-z").decode().split("\0")
        return sorted(p for p in listed if p and (root / p).is_file())
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(root).parts
    )


def _allowlist(root: Path) -> tuple[list[Allowed], list[Finding]]:
    path = root / ALLOWLIST
    if not path.exists():
        return [], []
    allowed: list[Allowed] = []
    findings: list[Finding] = []
    for number, raw in enumerate(path.read_text().splitlines(), start=1):
        entry, _, reason = raw.partition("#")
        if not entry.strip():
            continue
        if not reason.strip() or len(entry.split()) != ENTRY_FIELDS:
            findings.append(Finding("allowlist-entry", ALLOWLIST, number))
            continue
        conjecture, glob = entry.split()
        allowed.append(Allowed(conjecture, glob))
    return allowed, findings


def _text_findings(path: str, text: str, allowed: list[Allowed]) -> list[Finding]:
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if PRIVATE_REFERENCES.search(line):
            findings.append(Finding("private-reference", path, number))
        for match in CONJECTURE_ID.finditer(line):
            if not any(a.allows(match.group(), path) for a in allowed):
                findings.append(Finding("conjecture-id", path, number))
                break
    return findings


def check(root: Path) -> list[Finding]:
    """Return every finding in the tree at ``root``; empty when it is fit to publish."""
    allowed, findings = _allowlist(root)
    for path in _files(root):
        if is_private(path):
            findings.append(Finding("private-path", path))
            continue
        data = (root / path).read_bytes()
        if path.lower().endswith(".pdf") or data.startswith(b"%PDF-"):
            findings.append(Finding("pdf", path))
        if len(data) > MAX_BYTES:
            findings.append(Finding("size", path))
        if path in SELF_EXEMPT:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(_text_findings(path, text, allowed))
    return findings


def main(argv: list[str] | None = None) -> int:
    """Run ``export`` or ``check`` from the command line and return the exit code."""
    parser = argparse.ArgumentParser(description="Export the public tree; check a tree.")
    commands = parser.add_subparsers(dest="command", required=True)
    exporting = commands.add_parser("export", help="write the public tree of a commit")
    exporting.add_argument("repo", type=Path)
    exporting.add_argument("out", type=Path)
    exporting.add_argument("--commit", default="HEAD")
    checking = commands.add_parser("check", help="check a tree is fit to publish")
    checking.add_argument("root", type=Path, nargs="?", default=Path())
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            paths = export(args.repo, args.commit, args.out)
            sys.stdout.write(f"export: {len(paths)} files written to {args.out}\n")
            return 0
        findings = check(args.root)
    except PublicContentError as error:
        sys.stderr.write(f"public-content: {error}\n")
        return 2
    if not findings:
        sys.stdout.write("public-content: clean\n")
        return 0
    sys.stdout.write(f"public-content: {len(findings)} finding(s):\n")
    for finding in findings:
        sys.stdout.write(f"  {finding}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
