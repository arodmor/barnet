"""Experiments: simulated runs in chains to a precision target."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, load_results, run_experiment

W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")


def _config(target: dict[str, Any], **simulation: Any) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "simulated",
            "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, 2]}],
            "replications": 2,
            "seed": 1,
            "metrics": [
                {"kind": "rates"},
                {"kind": "price_moments"},
                {"kind": "dispersion_gap"},
                {"kind": "distance"},
            ],
            "simulation": {
                "chains": 2,
                "initial_periods": 400,
                "max_periods": 1_600,
                "batches": 10,
                "target": target,
                "path_metrics": ["trade_rate"],
            }
            | simulation,
        }
    )


EASY = {"metric": "rejection_rate", "half_width": 0.5}
# The mean price varies at both depths (prices near 40 and 50); a half-width of 1e-6 on
# it needs about 1e14 periods, far beyond the 1,600 allowed. (The rejection rate would
# not do: at depth 2 nothing is rejected, so its half-width is 0 at once.)
IMPOSSIBLE = {"metric": "price_mean", "half_width": 1e-6}


def _arms(table: pd.DataFrame) -> pd.DataFrame:
    return table[~table["reference"]]


def test_an_easy_target_is_met_at_the_first_stage(tmp_path: Path):
    table = run_experiment(_config(EASY), tmp_path).table
    arms = _arms(table)
    assert set(arms["mode"]) == {"simulate"}
    assert set(arms["sim.periods"]) == {400}
    assert arms["sim.target_met"].all()
    # Reference runs stay exact and carry no simulation diagnostics.
    references = table[table["reference"]]
    assert set(references["mode"]) == {"exact"}
    assert references["sim.periods"].isna().all()


def test_an_impossible_target_doubles_to_the_maximum_and_is_flagged(tmp_path: Path):
    arms = _arms(run_experiment(_config(IMPOSSIBLE), tmp_path).table)
    assert set(arms["sim.periods"]) == {1_600}
    assert not arms["sim.target_met"].any()


def test_simulated_estimates_are_close_to_the_exact_masses(tmp_path: Path):
    # Market W, depth 1: rejection mass exactly 1/5. With 2 chains x 1,600 periods the
    # estimate's standard error is sqrt(0.2 x 0.8 / 3,200) = 0.007 (i.i.d. periods), so
    # 0.1 is 14 standard errors: a false failure has probability far below 1e-9.
    arms = _arms(run_experiment(_config(IMPOSSIBLE), tmp_path).table)
    at_1 = arms[arms["population.depth"] == 1]
    assert (abs(at_1["rejection_rate"] - 0.2) < 0.1).all()


def test_intervals_and_time_paths_are_stored(tmp_path: Path):
    results = run_experiment(_config(EASY), tmp_path)
    stored = load_results(tmp_path, "simulated")
    pd.testing.assert_frame_equal(stored.intervals, results.intervals)
    pd.testing.assert_frame_equal(stored.paths, results.paths)
    arm_ids = set(_arms(results.table)["run_id"])
    assert set(results.intervals["run_id"]) == arm_ids
    assert {"metric", "estimate", "low", "high", "half_width", "rhat"} <= set(results.intervals)
    # 4 arm runs x 2 chains x 10 batches, with the tracked metrics.
    assert len(results.paths) == 4 * 2 * 10
    assert {
        "chain",
        "batch",
        "first_period",
        "last_period",
        "rejection_rate",
        "trade_rate",
    } <= set(results.paths)


def test_simulation_settings_are_keyed_and_cached(tmp_path: Path):
    first = run_experiment(_config(EASY), tmp_path)
    again = run_experiment(_config(EASY), tmp_path)
    assert (again.computed, again.reused) == (0, first.computed)
    changed = run_experiment(
        _config({"metric": "rejection_rate", "half_width": 0.4}), tmp_path, replace=True
    )
    # Only the simulated runs change id; the exact reference runs are reused.
    assert changed.computed == 4
    assert changed.reused == 2


def test_a_fixed_warm_up_discards_its_periods(tmp_path: Path):
    arms = _arms(
        run_experiment(_config(EASY, warmup={"rule": "fixed", "periods": 100}), tmp_path).table
    )
    assert set(arms["sim.warmup"]) == {100}


def test_invalid_simulation_settings_are_refused():
    with pytest.raises(ValidationError, match="at most half the initial periods"):
        _config(EASY, warmup={"rule": "fixed", "periods": 201})
    with pytest.raises(ValidationError, match="not metric columns"):
        _config({"metric": "welfare", "half_width": 0.1})
    with pytest.raises(ValidationError, match="not smooth"):
        _config({"metric": "w1_to_reference", "half_width": 0.1})
    with pytest.raises(ValidationError, match="max_periods"):
        _config(EASY, max_periods=100)


def test_columns_that_are_not_smooth_get_an_estimate_but_no_interval(tmp_path: Path):
    # Batch-means intervals are invalid for distances and absolute values (the first
    # validation: W1 covered about 0.63 where the truth is 0): their estimate and R-hat
    # are recorded, their interval is not.
    intervals = run_experiment(_config(EASY), tmp_path).intervals
    rows = intervals.set_index(["run_id", "metric"])
    smooth = rows.xs("price_mean", level="metric")
    assert smooth[["low", "high", "half_width"]].notna().all().all()
    for column in ("w1_to_reference", "abs_dispersion_gap"):
        rough = rows.xs(column, level="metric")
        assert rough["estimate"].notna().all()
        assert rough[["low", "high", "half_width"]].isna().all().all()


def test_time_paths_default_to_the_target_and_the_rates(tmp_path: Path):
    config = _config({"metric": "price_mean", "half_width": 100.0}, path_metrics=None)
    paths = run_experiment(config, tmp_path).paths
    assert {"price_mean", "trade_rate", "rejection_rate", "idle_rate"} <= set(paths)
    assert "price_variance" not in paths


def test_a_relative_target_scales_with_the_estimate(tmp_path: Path):
    # The mean price is about 40-50 with a half-width near 1 at 400 periods: 10% of the
    # estimate (about 4-5) is met at once, 0.01% (about 0.005) never within 1,600.
    loose = {"metric": "price_mean", "half_width": 0.1, "relative": True}
    tight = {"metric": "price_mean", "half_width": 1e-4, "relative": True}
    assert _arms(run_experiment(_config(loose), tmp_path / "a").table)["sim.target_met"].all()
    assert not _arms(run_experiment(_config(tight), tmp_path / "b").table)["sim.target_met"].any()
