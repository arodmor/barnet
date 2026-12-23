"""Experiments: sampled cross-checks of the evaluator by simulation.

A cross-check compares a simulated run's trade, rejection and idle frequencies and mean
price with the evaluated values, each within a Bernstein bound with false-failure
probability at most 1e-6. These tests show that the checks pass on correct runs and fail
on a wrong law, using the mismatches on Market W
(tests/test_simulator_equivalence.py).
"""

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, ExperimentResults, load_results, run_experiment
from barnet.experiments.cli import report
from barnet.experiments.cross_checks import bernstein_bound, compare
from barnet.metrics import Outcome
from barnet.run_config import RunConfig
from barnet.simulator import simulate
from tests.experiment_support import RANDOM_3X3
from tests.stats import Z_FALSE_FAILURE_1E6 as Z

W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")
RANDOM_MARKET = RANDOM_3X3


def _config(**fields: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "checked",
        "base": {"market": RANDOM_MARKET, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2, None]}],
        "replications": 4,
        "seed": 9,
        "cross_check": {"fraction": 1.0, "periods": 2000},
    }
    return ExperimentConfig.model_validate(data | fields)


def test_checks_pass_on_correct_runs(tmp_path: Path):
    results = run_experiment(_config(), tmp_path)
    checks = results.cross_checks
    # 3 grid points x 4 replications, plus 4 reference runs: every run is checked.
    assert checks["run_id"].nunique() == 16
    assert set(checks["run_id"]) == set(results.table["run_id"])
    assert checks["agrees"].all()
    assert results.failed_checks == ()
    pd.testing.assert_frame_equal(load_results(tmp_path, "checked").cross_checks, checks)


def test_the_selection_is_reproducible_and_follows_the_fraction(tmp_path: Path):
    none = run_experiment(_config(cross_check={"fraction": 0.0, "periods": 100}), tmp_path / "a")
    assert none.cross_checks.empty
    half = _config(replications=20, cross_check={"fraction": 0.5, "periods": 100})
    first = run_experiment(half, tmp_path / "b").cross_checks
    again = run_experiment(half, tmp_path / "c").cross_checks
    assert set(first["run_id"]) == set(again["run_id"])
    # 3 x 20 arms plus 20 reference runs, each selected with probability 1/2: the count
    # is Binomial(80, 1/2), within z sqrt(80 / 4) of 40 except with probability 1e-6.
    selected = first["run_id"].nunique()
    assert abs(selected - 40) <= Z * math.sqrt(80 / 4)


def test_the_stated_false_failure_probability_counts_the_comparisons(tmp_path: Path):
    # Market W, fully rational, is its own reference: one run, checked. Every period is
    # a trade (rates 1, 0, 0: no sampling variation, so they cannot fail by chance) at
    # one of five prices, whose mean can: one comparison, at most 1e-6.
    config = _config(
        base={"market": W_MARKET, "population": {"kind": "fully_rational"}},
        axes=[],
        replications=1,
    )
    results = run_experiment(config, tmp_path)
    assert list(results.cross_checks["statistic"]) == [
        "trade_rate",
        "rejection_rate",
        "idle_rate",
        "price_mean",
    ]
    assert list(results.cross_checks["threshold"] > 0) == [False, False, False, True]
    assert results.false_failure_probability == 1e-6


def test_the_bernstein_bound_solves_bernsteins_inequality():
    # Without variance every draw is the expectation: nothing can deviate.
    assert bernstein_bound(1, 0.0, 1.0) == 0.0
    # In general t is where Bernstein's tail bound 2 exp(-n t^2 / (2 s2 + 2 m t / 3))
    # equals 1e-6 (a few roundings of numbers near 14.5 in the exponent: 1e-12 relative).
    for n, variance, spread in ((10, 0.1, 0.9), (2000, 0.25, 0.5), (10**8, 0.01, 30.0)):
        t = bernstein_bound(n, variance, spread)
        tail = 2 * math.exp(-n * t**2 / (2 * variance + 2 * spread * t / 3))
        assert math.isclose(tail, 1e-6, rel_tol=1e-12)


def test_cross_checked_runs_are_cached_with_their_settings(tmp_path: Path):
    first = run_experiment(_config(), tmp_path)
    again = run_experiment(_config(), tmp_path)
    assert (again.computed, again.reused) == (0, 16)
    pd.testing.assert_frame_equal(first.cross_checks, again.cross_checks)
    longer = run_experiment(
        _config(cross_check={"fraction": 1.0, "periods": 3000}), tmp_path, replace=True
    )
    assert longer.computed == 16
    assert set(longer.cross_checks["periods"]) == {3000}


MISMATCHES = [
    # Fully rational agents never have an offer rejected; at depth 1, b3's is (mass 1/5).
    ({"kind": "fully_rational"}, {"kind": "local_talamas", "depth": 1}),
    # Under the pessimistic rule at depth 1 every offer is rejected.
    (
        {"kind": "local_talamas", "depth": 1, "boundary": {"kind": "pessimistic"}},
        {"kind": "local_talamas", "depth": 1},
    ),
    # At depth 2 b3 trades at s2's cutoff instead of being rejected.
    ({"kind": "local_talamas", "depth": 2}, {"kind": "local_talamas", "depth": 1}),
]


def _log_outcome(population: dict[str, Any], seed: int, periods: int) -> Outcome:
    run = RunConfig.model_validate({"market": W_MARKET, "population": population})
    return Outcome.of_log(run.market.build(seed), simulate(run, seed, periods))


def _exact(population: dict[str, Any], seed: int) -> Outcome:
    run = RunConfig.model_validate({"market": W_MARKET, "population": population})
    return Outcome.of_run(run, seed)


@pytest.mark.parametrize(("simulated", "exact"), MISMATCHES)
def test_the_comparison_fails_on_a_wrong_law(simulated: dict[str, Any], exact: dict[str, Any]):
    log = _log_outcome(simulated, 11, 10_000)
    assert not compare(_exact(exact, 11), log, 10_000).passed
    assert compare(_exact(simulated, 11), log, 10_000).passed


def test_a_failed_check_is_reported_and_the_command_exits_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # The results of an experiment whose one check failed (as a bug would make it).
    config = _config(axes=[], replications=1)
    checks = pd.DataFrame(
        [
            {
                "run_id": "abc",
                "periods": 10,
                "statistic": "trade_rate",
                "exact": 1.0,
                "simulated": 0.5,
                "threshold": 0.0,
                "agrees": False,
            }
        ]
    )
    results = ExperimentResults(pd.DataFrame(), tmp_path, 1, 0, checks, ("abc",), 0.0)
    assert report(config, results) == 3
    captured = capsys.readouterr()
    assert "cross-check failed for run abc" in captured.err
    assert "0 passed, 1 failed" in captured.out
