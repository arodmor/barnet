"""Sampled experiments: continuous parameters drawn by SALib."""

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.stats import chi2

from barnet.analysis import AnalysisError, sign_counts, summarize, sweeps
from barnet.experiments import ExperimentConfig, load_results, run_experiment
from barnet.experiments.cli import main
from barnet.experiments.runner import experiment_size, run_seed
from barnet.experiments.sampling import SampleSettings
from tests.experiment_support import RANDOM_3X3

SAMPLE: dict[str, Any] = {
    "method": "saltelli",
    "size": 2,
    "parameters": [
        {"path": "market.topology.link_probability", "low": 0.3, "high": 0.9},
        {"path": "market.delta", "low": 0.9, "high": 0.99},
    ],
}


def _config(sample: dict[str, Any] | None = None, **fields: Any) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "sampled",
            "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, None]}],
            "replications": 2,
            "seed": 21,
            "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
            "sample": SAMPLE if sample is None else sample,
        }
        | fields
    )


def _arms(table: pd.DataFrame) -> pd.DataFrame:
    return table[~table["reference"]]


def test_a_sampled_experiment_runs_every_arm_at_every_sample_point(tmp_path: Path):
    # Saltelli without second-order terms: N (D + 2) = 2 x 4 = 8 points; 2 arms x 8
    # points x 2 replications = 32 population runs. Both parameters are market fields, so
    # each point and replication has its own reference run: 16.
    table = run_experiment(_config(), tmp_path).table
    arms = _arms(table)
    assert len(arms) == 32
    assert len(table) - len(arms) == 16
    assert set(arms["sample_point"]) == set(range(8))
    assert arms.groupby(["grid_point", "sample_point", "replication"]).size().eq(1).all()
    links = arms["market.topology.link_probability"]
    assert links.between(0.3, 0.9).all()
    assert arms["market.delta"].between(0.9, 0.99).all()
    # The arms see the same sample points.
    first, second = (sorted(rows["market.delta"]) for _, rows in arms.groupby("grid_point"))
    assert first == second


def test_seeds_are_common_across_sample_points_and_arms(tmp_path: Path):
    arms = _arms(run_experiment(_config(), tmp_path).table)
    for replication, rows in arms.groupby("replication"):
        assert set(rows["run_seed"]) == {run_seed(21, int(replication))}  # pyright: ignore[reportArgumentType]  reason: replications are ints


def test_sample_points_are_reproducible_and_follow_the_seed():
    first = _config().sample_points()
    assert first == _config().sample_points()
    assert first != _config(seed=22).sample_points()


def test_a_rerun_reuses_every_run_and_the_sample_is_stored(tmp_path: Path):
    first = run_experiment(_config(), tmp_path)
    again = run_experiment(_config(), tmp_path)
    assert (again.computed, again.reused) == (0, first.computed)
    stored = load_results(tmp_path, "sampled").sample
    assert list(stored["sample_point"]) == list(range(8))
    # Unit-cube coordinates and the values they map to.
    unit = stored["u.market.delta"]
    assert unit.between(0, 1).all()
    pd.testing.assert_series_equal(
        stored["market.delta"], 0.9 + unit * 0.09, check_names=False, atol=1e-12, rtol=0
    )


def test_integer_parameters_take_every_value_equally_often():
    settings = SampleSettings.model_validate(
        {
            "method": "random",
            "size": 5_000,
            "parameters": [{"path": "market.topology.n_b", "low": 4, "high": 8, "integer": True}],
        }
    )
    values = [p["market.topology.n_b"] for p in settings.draw(seed=5).values]
    counts = Counter(values)
    assert set(counts) == {4, 5, 6, 7, 8}
    expected = 5_000 / 5
    statistic = sum((c - expected) ** 2 / expected for c in counts.values())
    # A false failure has probability 1e-6 (chi-square, 4 degrees of freedom).
    assert statistic < chi2.ppf(1 - 1e-6, 4)


def test_log_parameters_are_uniform_in_the_logarithm():
    settings = SampleSettings.model_validate(
        {
            "method": "random",
            "size": 4_000,
            "parameters": [{"path": "market.delta", "low": 0.001, "high": 0.1, "log": True}],
        }
    )
    values = [p["market.delta"] for p in settings.draw(seed=6).values]
    below = sum(v < 0.01 for v in values)
    # Half the mass lies below the geometric midpoint 0.01; the binomial standard
    # deviation is sqrt(4,000 / 4) = 31.6, and 5 of them bound a false failure by 6e-7.
    assert abs(below - 2_000) < 5 * 31.6


def test_morris_samples_trajectories_on_a_grid_of_levels():
    settings = SampleSettings.model_validate(SAMPLE | {"method": "morris", "size": 3})
    sample = settings.draw(seed=1)
    # r (D + 1) = 3 x 3 points, every unit coordinate on the levels {0, 1/3, 2/3, 1}.
    assert sample.unit.shape == (9, 2)
    levels = {round(float(u) * 3, 9) for u in sample.unit.ravel()}
    assert levels <= {0.0, 1.0, 2.0, 3.0}


def test_invalid_sample_blocks_are_refused():
    with pytest.raises(ValidationError, match="power of 2"):
        _config(SAMPLE | {"size": 3})
    with pytest.raises(ValidationError, match="low < high"):
        _config(SAMPLE | {"parameters": [{"path": "market.delta", "low": 0.9, "high": 0.9}]})
    with pytest.raises(ValidationError, match="log parameter needs low > 0"):
        _config(
            SAMPLE
            | {"parameters": [{"path": "market.delta", "low": 0.0, "high": 0.5, "log": True}]}
        )
    with pytest.raises(ValidationError, match="integer bounds"):
        _config(
            SAMPLE
            | {
                "parameters": [
                    {"path": "market.topology.n_b", "low": 2.5, "high": 4, "integer": True}
                ]
            }
        )
    twice = [{"path": "market.delta", "low": 0.5, "high": 0.9}] * 2
    with pytest.raises(ValidationError, match="overlap"):
        _config(SAMPLE | {"parameters": twice})


def test_a_sample_must_not_overlap_the_axes():
    on_axis = {"path": "population.depth", "low": 1, "high": 3, "integer": True}
    with pytest.raises(ValidationError, match="overlap"):
        _config(SAMPLE | {"parameters": [on_axis]})


def test_a_sample_needs_common_pairing():
    with pytest.raises(ValidationError, match="common pairing"):
        _config(pairing="independent")


def test_market_sweeps_and_sign_counts_refuse_a_sampled_experiment(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    stored = load_results(tmp_path, "sampled")
    with pytest.raises(AnalysisError, match="sampled experiment"):
        sweeps(stored, "population.depth")
    with pytest.raises(AnalysisError, match="sampled experiment"):
        sign_counts(stored, "trade_rate")


def test_an_invalid_sample_point_is_named_before_anything_runs():
    beyond = {"path": "market.topology.link_probability", "low": 0.5, "high": 1.5}
    with pytest.raises(
        ValidationError, match=r"grid point 0 \(population.depth=1\), sample point \d+"
    ):
        _config(SAMPLE | {"parameters": [beyond]})
    with pytest.raises(ValidationError, match="unknown path"):
        _config(SAMPLE | {"parameters": [{"path": "market.nothing", "low": 0, "high": 1}]})


def test_the_size_is_stated_before_running(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert experiment_size(_config()) == (32, 16)
    path = tmp_path / "sampled.json"
    path.write_text(_config().model_dump_json())
    assert main(["run", str(path), "--store", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert output.startswith("sampled: 48 runs (32 population, 16 reference)")


def test_analyses_of_arms_over_replications_refuse_a_sampled_experiment(tmp_path: Path):
    run_experiment(_config(), tmp_path)
    with pytest.raises(AnalysisError, match="sampled experiment"):
        summarize(load_results(tmp_path, "sampled"), "trade_rate", swept="population.depth")


@pytest.mark.parametrize(
    ("method", "size", "points"), [("morris", 3, 12), ("saltelli", 4, 20), ("random", 7, 7)]
)
def test_the_number_of_points_matches_the_draw(method: str, size: int, points: int):
    # D = 3: Morris r (D + 1), Saltelli N (D + 2), random N.
    parameters = [
        {"path": "market.delta", "low": 0.5, "high": 0.9},
        {"path": "market.topology.link_probability", "low": 0.2, "high": 0.8},
        {"path": "market.topology.n_b", "low": 2, "high": 5, "integer": True},
    ]
    settings = SampleSettings.model_validate(
        {"method": method, "size": size, "parameters": parameters}
    )
    assert settings.points() == points == len(settings.draw(seed=3).values)


def test_a_parameter_cannot_be_both_integer_and_log():
    with pytest.raises(ValidationError, match="both integer and log"):
        SampleSettings.model_validate(
            {
                "method": "random",
                "size": 2,
                "parameters": [{"path": "a", "low": 1, "high": 4, "integer": True, "log": True}],
            }
        )


def test_morris_integer_levels_spread_over_the_range():
    # On Morris's grid of 4 levels (u = 0, 1/3, 2/3, 1) an integer parameter on 3..8
    # takes the nearest integers to 3, 4.67, 6.33 and 8: both ends and evenly spaced
    # levels between (flooring would give 3, 5, 7, 8).
    settings = SampleSettings.model_validate(
        {
            "method": "morris",
            "size": 10,
            "parameters": [
                {"path": "market.topology.n_b", "low": 3, "high": 8, "integer": True},
                {"path": "market.delta", "low": 0.5, "high": 0.9},
            ],
        }
    )
    values = {p["market.topology.n_b"] for p in settings.draw(seed=2).values}
    assert values == {3, 5, 6, 8}
