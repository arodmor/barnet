"""Conjecture checks: claims tested over seeded samples, with evidence for the register.

A check runs a **claim** on each case of a reproducible **sample** (a function of a seed)
and reports every counterexample with the seed that rebuilds it. A claim may measure a
quantity (for example an error's ratio to a conjectured bound), whose worst value the
report keeps, and count the comparisons it made. :meth:`Report.evidence_line` formats
the result as ``numerical`` evidence for a project's conjecture register. The date and the
provenance (commit, versions) are inputs, supplied by whoever runs the check. A check is
evidence, never a proof: a failure is a research finding to report, not a test to loosen
(``scientific-code``).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date

__all__ = [
    "Counterexample",
    "Report",
    "Verdict",
    "check",
]


@dataclass(frozen=True)
class Verdict:
    """Whether a claim holds on one case.

    Parameters
    ----------
    holds
        Whether the claim holds on the case.
    measure
        The quantity the claim measured, if any.
    comparisons
        How many comparisons it made.
    detail
        Where its worst case lies, for counterexample reports.
    """

    holds: bool
    measure: float | None = None
    comparisons: int = 0
    detail: str = ""


@dataclass(frozen=True)
class Counterexample[C]:
    """A case on which a claim failed, with the seed that rebuilds it.

    Parameters
    ----------
    seed
        The seed that rebuilds the case.
    case
        The case itself.
    verdict
        The claim's verdict on it.
    """

    seed: int
    case: C
    verdict: Verdict


@dataclass(frozen=True)
class Report[C]:
    """The outcome of a check: counts, counterexamples and the worst measure.

    Parameters
    ----------
    conjecture
        The conjecture's ID in the register.
    description
        What the check tests.
    seeds
        The seeds checked.
    counterexamples
        The cases on which the claim failed.
    worst
        The worst measure over all cases, or ``None`` if no case measured one.
    comparisons
        The total number of comparisons made.
    day
        The date of the check.
    provenance
        What produced the check (commit, package versions).
    """

    conjecture: str
    description: str
    seeds: tuple[int, ...]
    counterexamples: tuple[Counterexample[C], ...]
    worst: float | None
    comparisons: int
    day: date
    provenance: str

    @property
    def cases(self) -> int:
        """The number of cases tried."""
        return len(self.seeds)

    def evidence_line(self) -> str:
        """Return the check as an evidence line for a conjecture register.

        Returns
        -------
        str
            A dated line for ``conjectures.md``.
        """
        failures = len(self.counterexamples)
        failed = ", ".join(str(c.seed) for c in self.counterexamples)
        parts = [f"{self.cases} cases (seeds {_span(self.seeds)})"]
        if self.comparisons:
            parts.append(f"{self.comparisons} comparisons")
        parts.append(
            f"{failures} counterexample{'' if failures == 1 else 's'}"
            + (f" (seed{'' if failures == 1 else 's'} {failed})" if failures else "")
        )
        if self.worst is not None:
            parts.append(f"worst measure {self.worst:.3g}")
        return (
            f"{self.day.isoformat()} · numerical · {self.description}: "
            f"{', '.join(parts)} (`make conjectures`, {self.provenance})"
        )


def _span(seeds: tuple[int, ...]) -> str:
    """Return the seeds as a range ("0-9") when consecutive, else listed."""
    if not seeds:
        return "none"
    if seeds == tuple(range(seeds[0], seeds[0] + len(seeds))):
        return f"{seeds[0]}-{seeds[-1]}"
    return ", ".join(map(str, seeds))


def check[C](
    conjecture: str,
    description: str,
    *,
    sample: Callable[[int], C],
    claim: Callable[[C], Verdict],
    seeds: Iterable[int],
    today: date,
    provenance: str,
) -> Report[C]:
    """Run ``claim`` on ``sample(seed)`` for every seed and report the outcome.

    ``conjecture`` is the register's ID (e.g. ``"C0"``); ``today`` dates the evidence and
    ``provenance`` (commit, package versions) says what produced it.

    Parameters
    ----------
    conjecture
        The conjecture's ID in the register.
    description
        What the check tests.
    sample
        Builds the case for a seed.
    claim
        Decides whether the claim holds on a case.
    seeds
        The seeds to check.
    today
        The date of the evidence.
    provenance
        What produced the check (commit, package versions).

    Returns
    -------
    Report
        The counts, counterexamples and worst measure.
    """
    tried = tuple(seeds)
    failures: list[Counterexample[C]] = []
    measures: list[float] = []
    comparisons = 0
    for seed in tried:
        case = sample(seed)
        verdict = claim(case)
        comparisons += verdict.comparisons
        if verdict.measure is not None:
            measures.append(verdict.measure)
        if not verdict.holds:
            failures.append(Counterexample(seed, case, verdict))
    return Report(
        conjecture=conjecture,
        description=description,
        seeds=tried,
        counterexamples=tuple(failures),
        worst=max(measures) if measures else None,
        comparisons=comparisons,
        day=today,
        provenance=provenance,
    )
