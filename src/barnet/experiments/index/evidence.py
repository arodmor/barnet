"""The evidence trace: evidence lines linked to the stored experiments they cite.

The files read are the project's ``evidence`` patterns (its ``[tool.barnet]``
settings). An evidence line is a line starting ``- YYYY-MM-DD · `kind` ·``, or any line
citing an experiment's
configuration file as ``(`barnet run <config>.json`, R = <n>, seed <s>, commit <c>, ...)``.
The citation may also say ``dirty tree`` and ``<n> code fingerprints``, as evidence lines
do (``TableProvenance.describe``). A line's conjecture is the nearest preceding heading
naming ``C<n>``, else a ``C<n>`` leading its description (session-note headings are
numbered findings).

A cited experiment gets one status, the first of :data:`STATUSES` whose condition holds;
every condition found is listed. Lines citing no experiment (numerical checks, sketches,
notes) have no status and are listed apart.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from barnet.experiments.index.catalog import StoreIndexError, read_config
from barnet.experiments.project import project_settings
from barnet.experiments.provenance import any_dirty, code_fingerprint, distinct
from barnet.experiments.store import RESULTS, load_results

type Status = Literal[
    "unreadable", "missing", "mismatch", "config changed", "dirty", "code changed", "current"
]

#: Statuses from the most serious down; a line takes the first whose condition holds.
STATUSES: tuple[Status, ...] = (
    "unreadable",
    "missing",
    "mismatch",
    "config changed",
    "dirty",
    "code changed",
    "current",
)
#: What each status means, for the report's legend.
MEANINGS: Mapping[Status, str] = {
    "current": "matches the committed configuration, the cited commit, a clean tree and "
    "today's code",
    "code changed": "computed by other code than today's: valid as recorded, but a rerun "
    "recomputes every run",
    "dirty": "some rows come from an uncommitted tree",
    "config changed": "the committed configuration file no longer equals what ran",
    "mismatch": "the stored commits, seed, replications, tree or code fingerprints differ "
    "from what the line states",
    "missing": "the configuration file or the stored experiment does not exist",
    "unreadable": "the line cites an experiment in a form the trace cannot read",
}
#: Characters of a commit shown in reports (a short hash).
SHORT_COMMIT = 7
#: Characters of an uncited evidence line shown in the report.
SHOWN = 100
#: The label of lines without a status in the counts.
NO_EXPERIMENT = "no experiment"

_EVIDENCE = re.compile(r"^- (?P<date>\d{4}-\d{2}-\d{2}) · `(?P<kind>[a-z]+)` ·")
_CITES = re.compile(r"\(`barnet run [^`]*\.json`")
_CITATION = re.compile(
    r"\(`barnet run (?P<config>[^`]+\.json)`, R = (?P<replications>\d+), seed (?P<seed>\d+), "
    r"(?P<provenance>[^)]*)\)"
)
_COMMITS = re.compile(r"commits? (?P<commits>[0-9a-f]{7,40}(?:, [0-9a-f]{7,40})*)")
_FINGERPRINTS = re.compile(r"(?P<count>\d+) code fingerprints")
_CONJECTURE = re.compile(r"\bC\d+\b")
_DATE = re.compile(r"^(?:- )?(?P<date>\d{4}-\d{2}-\d{2})")


@dataclass(frozen=True)
class Citation:
    """An experiment cited by an evidence line, as the line states it.

    Parameters
    ----------
    config
        The cited configuration's path.
    replications
        The replications it states.
    seed
        The seed it states.
    commits
        The commits it states.
    dirty
        Whether it states a dirty tree.
    fingerprints
        The number of code fingerprints it states.
    """

    config: str
    replications: int
    seed: int
    commits: tuple[str, ...]
    dirty: bool
    fingerprints: int


@dataclass(frozen=True)
class EvidenceLine:
    """An evidence line: where it is, its conjecture, kind and date, and its citation.

    Parameters
    ----------
    file
        The file it is in, relative to the project.
    line
        Its line number.
    conjecture
        The conjecture it backs, if it names one.
    kind
        Its kind of evidence (``simulation`` and so on), if given.
    date
        Its date, if given.
    text
        The line itself.
    cites
        Whether it cites an experiment at all.
    citation
        The citation, or ``None`` for a line that cites one in a form the trace cannot
        read.
    """

    file: str
    line: int
    conjecture: str | None
    kind: str | None
    date: str | None
    text: str
    cites: bool
    citation: Citation | None


@dataclass(frozen=True)
class Condition:
    """One condition found for a citation: the status it implies, and the detail.

    Parameters
    ----------
    status
        The status it implies.
    detail
        What was found.
    """

    status: Status
    detail: str


@dataclass(frozen=True)
class TracedLine:
    """An evidence line with its status (``None`` if it cites no experiment).

    Parameters
    ----------
    evidence
        The evidence line.
    status
        Its status, or ``None`` if it cites no experiment.
    conditions
        The conditions found for its citation.
    """

    evidence: EvidenceLine
    status: Status | None
    conditions: tuple[Condition, ...]


def _description(text: str) -> str:
    """Return an evidence line's description: the text after its date and kind."""
    return text.split("·", 2)[-1].strip() if "·" in text else text.strip("- ").strip()


def _citation(text: str) -> Citation | None:
    found = _CITATION.search(text)
    if found is None:
        return None
    provenance = found["provenance"]
    commits = _COMMITS.search(provenance)
    fingerprints = _FINGERPRINTS.search(provenance)
    return Citation(
        config=found["config"],
        replications=int(found["replications"]),
        seed=int(found["seed"]),
        commits=() if commits is None else tuple(commits["commits"].split(", ")),
        dirty="dirty tree" in provenance,
        fingerprints=1 if fingerprints is None else int(fingerprints["count"]),
    )


def parse_evidence(path: Path, repo: Path) -> list[EvidenceLine]:
    """Return the evidence lines of ``path`` (module docstring), in order.

    Parameters
    ----------
    path
        The file to read.
    repo
        The project directory.

    Returns
    -------
    list of EvidenceLine
        Its evidence lines.
    """
    name = path.relative_to(repo).as_posix() if path.is_relative_to(repo) else str(path)
    found: list[EvidenceLine] = []
    heading: str | None = None
    for number, text in enumerate(path.read_text().splitlines(), start=1):
        if text.startswith("#"):
            conjecture = _CONJECTURE.search(text)
            heading = None if conjecture is None else conjecture.group()
            continue
        evidence = _EVIDENCE.match(text)
        cites = _CITES.search(text) is not None
        if evidence is None and not cites:
            continue
        leading = _CONJECTURE.match(_description(text))
        date = _DATE.match(text)
        found.append(
            EvidenceLine(
                file=name,
                line=number,
                conjecture=heading or (None if leading is None else leading.group()),
                kind=None if evidence is None else evidence["kind"],
                date=None if date is None else date["date"],
                text=text,
                cites=cites,
                citation=_citation(text) if cites else None,
            )
        )
    return found


def _commit_conditions(cited: tuple[str, ...], stored: set[str]) -> list[Condition]:
    if not cited:
        return [Condition("mismatch", "no commit cited")]
    same = all(any(s.startswith(c) for s in stored) for c in cited) and all(
        any(s.startswith(c) for c in cited) for s in stored
    )
    if same:
        return []
    shown = ", ".join(sorted(s[:SHORT_COMMIT] for s in stored))
    return [Condition("mismatch", f"commit {', '.join(cited)} cited, stored {shown}")]


def _conditions(citation: Citation, store: Path, repo: Path, today: str) -> list[Condition]:
    """Every condition of ``citation`` against the store and repository."""
    path = repo / citation.config
    if not path.exists():
        return [Condition("missing", f"no configuration file {citation.config}")]
    try:
        committed = read_config(path)
    except StoreIndexError as error:
        return [Condition("missing", str(error))]
    if not (store / committed.name / RESULTS).exists():
        return [Condition("missing", f"experiment {committed.name!r} is not in the store")]
    stored = load_results(store, committed.name)
    table, config = stored.table, stored.config
    found = _commit_conditions(citation.commits, set(distinct(table["commit"])))
    if citation.seed != config.seed:
        found.append(Condition("mismatch", f"seed {citation.seed} cited, stored {config.seed}"))
    if citation.replications != config.replications:
        found.append(
            Condition(
                "mismatch", f"R = {citation.replications} cited, stored {config.replications}"
            )
        )
    dirty = any_dirty(table)
    if citation.dirty and not dirty:
        found.append(Condition("mismatch", "the line states a dirty tree; stored rows are clean"))
    fingerprints = distinct(table["code_fingerprint"])
    if citation.fingerprints != len(fingerprints):
        found.append(
            Condition(
                "mismatch",
                f"{citation.fingerprints} code fingerprints stated, {len(fingerprints)} stored",
            )
        )
    if committed != config:
        found.append(
            Condition("config changed", "the committed file differs from the stored configuration")
        )
    if dirty:
        found.append(Condition("dirty", "rows from an uncommitted tree"))
    if fingerprints != (today,):
        found.append(Condition("code changed", "computed by other code than today's"))
    return found


def _status(conditions: Sequence[Condition]) -> Status:
    statuses = {c.status for c in conditions}
    return next(s for s in STATUSES if s in statuses or s == "current")


@dataclass(frozen=True)
class EvidenceReport:
    """Traced evidence lines, and how many distinct citations were checked.

    Parameters
    ----------
    lines
        The traced lines, in order.
    checked
        The number of distinct citations checked.
    """

    lines: tuple[TracedLine, ...]
    checked: int

    def counts(self, lines: Sequence[TracedLine] | None = None) -> dict[str, int]:
        """Return the number of ``lines`` (default: all) per status and without one.

        Parameters
        ----------
        lines
            The lines to count; by default all.

        Returns
        -------
        dict of str to int
            The number of lines per status, and without one.
        """
        counts: dict[str, int] = dict.fromkeys((*STATUSES, NO_EXPERIMENT), 0)
        for traced in self.lines if lines is None else lines:
            counts[traced.status or NO_EXPERIMENT] += 1
        return counts

    def markdown(self) -> str:
        """Return the report as markdown: counts, legend, lines by conjecture.

        Returns
        -------
        str
            The report in Markdown.
        """
        lines = [
            "# Evidence trace",
            "",
            f"{len(self.lines)} evidence lines, {self.checked} distinct experiment citations "
            "checked.",
            "",
            "| status | lines |",
            "|---|---|",
            *(f"| {status} | {n} |" for status, n in self.counts().items()),
            "",
            "Statuses:",
            "",
            *(f"- **{status}**: {MEANINGS[status]}." for status in reversed(STATUSES)),
            "",
        ]
        groups: dict[str, list[TracedLine]] = {}
        for traced in self.lines:
            groups.setdefault(traced.evidence.conjecture or "no conjecture", []).append(traced)
        for conjecture in sorted(groups, key=_conjecture_order):
            group = groups[conjecture]
            counted = ", ".join(f"{s} {n}" for s, n in self.counts(group).items() if n)
            lines += [f"## {conjecture}", "", f"Lines: {counted}.", ""]
            cited = [t for t in group if t.status is not None]
            apart = [t for t in group if t.status is None]
            if cited:
                lines += [
                    "| where | date | status | experiment | conditions |",
                    "|---|---|---|---|---|",
                    *(_cited_row(t) for t in cited),
                    "",
                ]
            if apart:
                lines += ["Citing no experiment:", ""]
                lines += [
                    f"- {t.evidence.file}:{t.evidence.line} ({t.evidence.kind or 'note'}): "
                    f"{_shorten(t.evidence.text)}"
                    for t in apart
                ]
                lines.append("")
        return "\n".join(lines)


def _cited_row(traced: TracedLine) -> str:
    evidence = traced.evidence
    config = evidence.citation.config if evidence.citation else "?"
    conditions = "; ".join(c.detail for c in traced.conditions) or "—"
    return (
        f"| {evidence.file}:{evidence.line} | {evidence.date or '—'} | {traced.status} | "
        f"`{config}` | {conditions} |"
    )


def _conjecture_order(name: str) -> tuple[int, int]:
    number = re.match(r"C(\d+)$", name)
    return (0, int(number.group(1))) if number else (1, 0)


def _shorten(text: str) -> str:
    body = _description(text)
    return body if len(body) <= SHOWN else body[: SHOWN - 1] + "…"


def evidence_files(repo: Path) -> list[Path]:
    """Return the files whose evidence lines are traced, from the project's settings.

    Each ``evidence`` pattern is a glob relative to ``repo``; its matches are taken in
    sorted order, patterns in their own order, each file once.

    Parameters
    ----------
    repo
        The project directory.

    Returns
    -------
    list of Path
        The files, each once.

    Raises
    ------
    ProjectError
        If the project's settings are invalid.
    """
    files: list[Path] = []
    for pattern in project_settings(repo).evidence:
        files += [f for f in sorted(repo.glob(pattern)) if f.is_file() and f not in files]
    return files


def trace_evidence(files: Sequence[Path], store: Path, repo: Path) -> EvidenceReport:
    """Trace the evidence lines of ``files`` to ``store`` (module docstring).

    Each distinct citation is checked once.

    Parameters
    ----------
    files
        The files whose lines are traced.
    store
        The store directory.
    repo
        The project directory.

    Returns
    -------
    EvidenceReport
        Every traced line, with its status and conditions.

    Raises
    ------
    StoreIndexError
        If ``store`` is not a directory.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from barnet import talamas_w
    >>> tmp = tempfile.TemporaryDirectory()
    >>> store = Path(tmp.name) / "experiments"
    >>> from datetime import date
    >>> from barnet.analysis import Study, SummarySpec, analyze, register_study
    >>> from barnet.experiments import ExperimentConfig, load_results, run_experiment
    >>> from barnet.experiments.index import trace_evidence
    >>> study = register_study(Study(
    ...     "w-depth-trace-example",
    ...     "Market W by depth",
    ...     summaries=(SummarySpec("Trade rate by depth", "trade_rate", baseline=None),),
    ... ))
    >>> config = ExperimentConfig.model_validate({
    ...     "name": "w-depth",
    ...     "base": {
    ...         "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...         "population": {"kind": "local_talamas", "depth": 1},
    ...     },
    ...     "axes": [{"path": "population.depth", "values": [1, 2, None]}],
    ...     "replications": 2,
    ...     "seed": 1,
    ...     "metrics": [{"kind": "rates"}],
    ...     "study": "w-depth-trace-example",
    ... })
    >>> results = run_experiment(config, store)
    >>> project = Path(tmp.name)
    >>> (project / "configs").mkdir()
    >>> _ = (project / "configs" / "w-depth.json").write_text(config.model_dump_json())
    >>> report = analyze(
    ...     load_results(store, "w-depth"),
    ...     day=date(2026, 12, 2),
    ...     config_path="configs/w-depth.json",
    ...     allow_mixed=True,  # this example may run from an uncommitted checkout
    ... )
    >>> _ = (project / "notes.md").write_text(report.evidence[0])
    >>> trace = trace_evidence([project / "notes.md"], store, project)
    >>> len(trace.lines), trace.checked
    (1, 1)
    >>> trace.lines[0].evidence.conjecture is None  # this line names no conjecture
    True
    >>> tmp.cleanup()
    """
    if not store.is_dir():
        raise StoreIndexError(f"no store at {store}")
    today = code_fingerprint()
    checked: dict[Citation, tuple[Condition, ...]] = {}
    traced: list[TracedLine] = []
    for path in files:
        for evidence in parse_evidence(path, repo):
            citation = evidence.citation
            if not evidence.cites:
                traced.append(TracedLine(evidence, None, ()))
                continue
            if citation is None:
                unreadable = Condition(
                    "unreadable", "the citation does not read as (`barnet run ...`, R, seed, ...)"
                )
                traced.append(TracedLine(evidence, "unreadable", (unreadable,)))
                continue
            if citation not in checked:
                checked[citation] = tuple(_conditions(citation, store, repo, today))
            conditions = checked[citation]
            traced.append(TracedLine(evidence, _status(conditions), conditions))
    return EvidenceReport(tuple(traced), len(checked))
