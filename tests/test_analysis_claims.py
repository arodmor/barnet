"""Analysis: per-market claims on results tables."""

import itertools
import math
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from barnet.analysis import (
    AnalysisError,
    MarketSweep,
    Undefined,
    check_sweeps,
    order_key,
    sweeps,
    table_provenance,
)
from barnet.conjectures import Verdict
from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, StoredExperiment, load_results, run_experiment
from tests.approx import assert_close

DAY = date(2026, 11, 28)
VERSIONS = {
    "python": "3.12.3",
    "version.barnet": "0.1.0",
    "version.numpy": "2.5.5",
    "version.networkx": "3.7",
    "version.pydantic": "2.14.4",
    "version.sympy": "1.14.0",
    "version.pandas": "3.1.1",
    "version.pyarrow": "26.0.1",
}


def _config(axes: list[dict[str, Any]], replications: int = 2) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "hand",
            "base": {
                "market": talamas_w(delta=0.98).model_dump(mode="json"),
                "population": {"kind": "local_talamas", "depth": 1},
            },
            "axes": axes,
            "replications": replications,
            "seed": 4,
        }
    )


DEPTHS = {"path": "population.depth", "values": [1, 2, 3, None]}


def _row(
    replication: int, depth: int | None, variance: float | None, **extra: Any
) -> dict[str, Any]:
    return {
        "grid_point": None,
        "replication": replication,
        "run_seed": 100 + replication,
        "reference": False,
        "mode": "exact",
        "population.depth": depth,
        "price_variance": variance,
        "commit": "a" * 40,
        "dirty": False,
        "code_fingerprint": "f" * 64,
        **VERSIONS,
        **extra,
    }


def _experiment(
    rows: list[dict[str, Any]], config: ExperimentConfig | None = None
) -> StoredExperiment:
    table = pd.DataFrame(rows)
    table["population.depth"] = table["population.depth"].astype("Int64")
    return StoredExperiment(config or _config([DEPTHS]), table, pd.DataFrame())


def _decreasing(sweep: MarketSweep) -> Verdict | Undefined:
    """Var(P) weakly decreasing along the sweep; measure = the largest increase."""
    variances: list[float] = sweep.rows["price_variance"].tolist()
    if any(math.isnan(v) for v in variances):
        return Undefined("no trades at some depth")
    rises = [b - a for a, b in itertools.pairwise(variances)]
    worst = max(rises)
    return Verdict(holds=worst <= 0, measure=worst, comparisons=len(rises))


def test_a_monotone_sweep_holds_and_an_increase_is_a_counterexample():
    rows = [
        # Replication 0: rows deliberately out of order; infinity (None) must sort last.
        _row(0, None, 0.1),
        _row(0, 2, 0.3),
        _row(0, 1, 0.5),
        _row(0, 3, 0.2),
        # Replication 1: Var rises from k = 2 to k = 3 by 0.25.
        _row(1, 1, 0.5),
        _row(1, 2, 0.25),
        _row(1, 3, 0.5),
        _row(1, None, 0.1),
    ]
    report = check_sweeps(
        _experiment(rows), _decreasing, conjecture="C0", description="Var(P) decreasing in k"
    )
    assert report.checked == 2
    assert report.comparisons == 6
    assert [c.run_seed for c in report.counterexamples] == [101]
    assert report.counterexamples[0].verdict.measure == 0.25
    assert report.worst == 0.25


def test_the_sweep_is_ordered_with_infinity_last():
    rows = [_row(0, None, 0.1), _row(0, 3, 0.2), _row(0, 1, 0.5), _row(0, 2, 0.3)]
    seen: list[list[Any]] = []

    def record(sweep: MarketSweep) -> Verdict:
        seen.append(list(sweep.rows["population.depth"]))
        return Verdict(holds=True)

    check_sweeps(_experiment(rows), record, conjecture="C0", description="order")
    assert seen[0][:3] == [1, 2, 3]
    assert pd.isna(seen[0][3])


def test_an_undefined_market_is_excluded_with_its_reason():
    rows = [_row(0, 1, 0.5), _row(0, 2, None), _row(1, 1, 0.5), _row(1, 2, 0.4)]
    report = check_sweeps(
        _experiment(rows, _config([{"path": "population.depth", "values": [1, 2]}])),
        _decreasing,
        conjecture="C0",
        description="Var(P) decreasing in k",
    )
    assert report.checked == 1
    assert report.excluded == {"no trades at some depth": 1}


def test_sweeps_split_by_every_axis_but_the_swept_one():
    config = _config([DEPTHS, {"path": "market.delta", "values": [0.9, 0.98]}], replications=1)
    rows = [
        _row(0, depth, 0.5, **{"market.delta": delta})
        for delta in (0.9, 0.98)
        for depth in (1, 2, 3, None)
    ]
    sizes: list[tuple[float, int]] = []

    def record(sweep: MarketSweep) -> Verdict:
        sizes.append((sweep.fixed["market.delta"], len(sweep.rows)))
        return Verdict(holds=True)

    report = check_sweeps(_experiment(rows, config), record, conjecture="C0", description="split")
    assert sorted(sizes) == [(0.9, 4), (0.98, 4)]
    assert report.checked == 2


def test_reference_rows_are_not_part_of_a_sweep():
    rows = [_row(0, 1, 0.5), _row(0, 2, 0.4), _row(0, None, 0.1, reference=True)]
    lengths: list[int] = []

    def record(sweep: MarketSweep) -> Verdict:
        lengths.append(len(sweep.rows))
        return Verdict(holds=True)

    config = _config([{"path": "population.depth", "values": [1, 2]}], replications=1)
    check_sweeps(_experiment(rows, config), record, conjecture="C0", description="refs")
    assert lengths == [2]


def test_the_evidence_line_names_the_experiment_and_its_provenance():
    rows = [_row(0, 1, 0.5), _row(0, 2, 0.6), _row(1, 1, 0.5), _row(1, 2, 0.4)]
    config = _config([{"path": "population.depth", "values": [1, 2]}])
    report = check_sweeps(
        _experiment(rows, config),
        _decreasing,
        conjecture="C0",
        description="Var(P) decreasing in k",
    )
    line = report.evidence_line(DAY, "analytical/experiments/hand.json")
    assert line == (
        "2026-11-28 · simulation · Var(P) decreasing in k: 2 market sweeps, 2 comparisons, "
        "1 counterexample (run seed 100), worst measure 0.1 (`barnet run "
        "analytical/experiments/hand.json`, R = 2, seed 4, commit aaaaaaa, Python 3.12.3, "
        "barnet 0.1.0, numpy 2.5.5, networkx 3.7, pydantic 2.14.4, sympy 1.14.0, "
        "pandas 3.1.1, pyarrow 26.0.1)"
    )


def test_mixed_code_and_dirty_trees_are_refused_unless_allowed():
    rows = [_row(0, 1, 0.5), _row(1, 1, 0.5, code_fingerprint="e" * 64, dirty=True)]
    with pytest.raises(AnalysisError, match="2 code fingerprints"):
        table_provenance(_experiment(rows).table)
    allowed = table_provenance(_experiment(rows).table, allow_mixed=True)
    assert "2 code fingerprints" in allowed.describe()
    assert "dirty tree" in allowed.describe()


def test_a_dirty_tree_alone_is_refused():
    rows = [_row(0, 1, 0.5, dirty=True)]
    with pytest.raises(AnalysisError, match="dirty"):
        table_provenance(_experiment(rows).table)


def test_market_w_has_a_negative_gap_at_depth_1(tmp_path: Path):
    # Hand value (tests/test_metrics.py): Delta(1) = -221/10609 on Market W (delta = 0.98).
    config = _config([{"path": "population.depth", "values": [1, 2, None]}], replications=1)
    run_experiment(config, tmp_path)

    def nonnegative_gap(sweep: MarketSweep) -> Verdict:
        gaps = list(sweep.rows["dispersion_gap"])
        return Verdict(holds=min(gaps) >= 0, measure=-min(gaps), comparisons=len(gaps))

    report = check_sweeps(
        load_results(tmp_path, "hand"),
        nonnegative_gap,
        conjecture="C0",
        description="Delta(k) >= 0",
        allow_mixed=True,
    )
    assert len(report.counterexamples) == 1
    assert_close(report.worst or 0.0, float(Fraction(221, 10609)), 1e-12)


def test_sweeps_need_a_known_axis_and_common_pairing():
    rows = [_row(0, 1, 0.5)]
    with pytest.raises(AnalysisError, match="not an axis"):
        check_sweeps(
            _experiment(rows), _decreasing, conjecture="C0", description="x", swept="market.delta"
        )
    independent = _config([DEPTHS]).model_copy(update={"pairing": "independent"})
    with pytest.raises(AnalysisError, match="common pairing"):
        check_sweeps(_experiment(rows, independent), _decreasing, conjecture="C0", description="x")


def test_only_numbers_and_missing_values_are_ordered():
    assert order_key(None) > order_key(6) > order_key(1)
    with pytest.raises(AnalysisError, match="cannot order"):
        order_key("tree")


def test_an_evidence_line_lists_at_most_five_seeds():
    rows = [r for rep in range(7) for r in (_row(rep, 1, 0.5), _row(rep, 2, 0.6))]
    config = _config([{"path": "population.depth", "values": [1, 2]}], replications=7)
    report = check_sweeps(_experiment(rows, config), _decreasing, conjecture="C0", description="d")
    line = report.evidence_line(DAY, "e.json")
    assert (
        "7 counterexamples (run seeds 100, 101, 102, 103, 104, and 2 more "
        "(`barnet analyze --all-counterexamples`))"
    ) in line


def test_a_fixed_infinite_depth_is_none_in_a_sweep():
    # Depth held fixed, delta swept: the sweep at depth infinity carries None, the
    # configured value, not the table's missing value (archive issue #12).
    config = _config(
        [
            {"path": "population.depth", "values": [1, None]},
            {"path": "market.delta", "values": [0.9, 0.98]},
        ],
        replications=1,
    )
    rows = [
        _row(0, depth, 0.1, **{"market.delta": delta})
        for depth in (1, None)
        for delta in (0.9, 0.98)
    ]
    found = sweeps(_experiment(rows, config), "market.delta")
    assert [s.fixed["population.depth"] for s in found] == [1, None]
    assert type(found[0].fixed["population.depth"]) is int
