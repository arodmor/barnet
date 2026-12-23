"""The conjecture-check utility: claims over seeded samples, counterexamples, evidence lines."""

from datetime import date

from barnet.conjectures import Verdict, check

TODAY = date(2026, 11, 26)
PROVENANCE = "commit abc1234"


def _square(seed: int) -> int:
    return seed * seed


def test_a_claim_that_always_holds_has_no_counterexamples():
    # A square is never negative; the measure is the square itself, so the worst is 9**2.
    report = check(
        "C0",
        "squares are non-negative",
        sample=_square,
        claim=lambda x: Verdict(holds=x >= 0, measure=float(x), comparisons=1),
        seeds=range(10),
        today=TODAY,
        provenance=PROVENANCE,
    )
    assert (report.cases, report.comparisons) == (10, 10)
    assert report.counterexamples == ()
    assert report.worst == 81.0


def test_a_planted_counterexample_is_reported_with_its_seed_and_case():
    # The claim fails only for the square of 7.
    report = check(
        "C0",
        "squares differ from 49",
        sample=_square,
        claim=lambda x: Verdict(holds=x != 49, detail=f"square {x}"),
        seeds=range(10),
        today=TODAY,
        provenance=PROVENANCE,
    )
    assert [(c.seed, c.case, c.verdict.detail) for c in report.counterexamples] == [
        (7, 49, "square 49")
    ]
    assert report.worst is None


def test_the_evidence_line_has_the_registers_format():
    report = check(
        "C0",
        "squares differ from 49",
        sample=_square,
        claim=lambda x: Verdict(holds=x != 49, measure=float(x), comparisons=2),
        seeds=range(10),
        today=TODAY,
        provenance=PROVENANCE,
    )
    assert report.evidence_line() == (
        "2026-11-26 · numerical · squares differ from 49: 10 cases (seeds 0-9), "
        "20 comparisons, 1 counterexample (seed 7), worst measure 81 "
        "(`make conjectures`, commit abc1234)"
    )


def test_seeds_that_are_not_consecutive_are_listed():
    report = check(
        "C0",
        "squares are non-negative",
        sample=_square,
        claim=lambda x: Verdict(holds=x >= 0),
        seeds=(1, 3),
        today=TODAY,
        provenance=PROVENANCE,
    )
    assert "2 cases (seeds 1, 3), 0 counterexamples (`make" in report.evidence_line()
    empty = check(
        "C0",
        "nothing",
        sample=_square,
        claim=lambda _: Verdict(True),
        seeds=(),
        today=TODAY,
        provenance=PROVENANCE,
    )
    assert "0 cases (seeds none)" in empty.evidence_line()
