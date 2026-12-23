"""Experiments: configurations, grids, seeds, reference runs and the results table.

Expected metric values are the hand values of Market W
(tests/test_metrics.py); expected grids are written out by hand.
"""

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.market_config import MarketConfig
from tests.approx import assert_close
from tests.experiment_support import RANDOM_3X3

F = Fraction
TOL = 1e-12  # as in tests/test_metrics.py
W_MARKET: dict[str, Any] = talamas_w(delta=0.98).model_dump(mode="json")
RANDOM_MARKET = RANDOM_3X3
DEPTH_1: dict[str, Any] = {"kind": "local_talamas", "depth": 1}


def _config(**fields: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "test",
        "base": {"market": W_MARKET, "population": DEPTH_1},
        "seed": 7,
    }
    return ExperimentConfig.model_validate(data | fields)


def _arms(table: pd.DataFrame) -> pd.DataFrame:
    return table[~table["reference"]].reset_index(drop=True)


def _references(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["reference"]].reset_index(drop=True)


def test_a_grid_of_two_axes_expands_in_order(tmp_path: Path):
    config = _config(
        axes=[
            {"path": "population.depth", "values": [1, 2]},
            {"path": "market.delta", "values": [0.9, 0.95, 0.98]},
        ]
    )
    arms = _arms(run_experiment(config, tmp_path).table)
    # The last axis varies fastest.
    assert list(zip(arms["population.depth"], arms["market.delta"], strict=True)) == [
        (1, 0.9),
        (1, 0.95),
        (1, 0.98),
        (2, 0.9),
        (2, 0.95),
        (2, 0.98),
    ]
    assert list(arms["grid_point"]) == [0, 1, 2, 3, 4, 5]


def test_replications_multiply_the_runs_and_add_reference_runs(tmp_path: Path):
    config = _config(
        axes=[
            {"path": "population.depth", "values": [1, 2]},
            {"path": "market.delta", "values": [0.9, 0.95, 0.98]},
        ],
        replications=4,
    )
    table = run_experiment(config, tmp_path).table
    arms, references = _arms(table), _references(table)
    assert len(arms) == 24
    # Rows are ordered by grid point, then replication.
    assert list(arms["replication"][:5]) == [0, 1, 2, 3, 0]
    # One reference run per market configuration (3 deltas) and run seed (4).
    assert len(references) == 12
    assert set(references["population.depth"].isna()) == {True}
    # Integer axes stay integers although reference rows leave them missing.
    assert str(table["population.depth"].dtype) == "Int64"
    assert set(references["market.delta"]) == {0.9, 0.95, 0.98}


def test_a_zip_group_pairs_its_values_and_labels_appear(tmp_path: Path):
    config = _config(
        axes=[
            {
                "zip": [
                    {"path": "market.delta", "values": [0.9, 0.98]},
                    {
                        "path": "population.boundary",
                        "values": [{"kind": "truncation"}, {"kind": "pessimistic"}],
                        "labels": ["trunc", "pess"],
                    },
                ]
            }
        ]
    )
    arms = _arms(run_experiment(config, tmp_path).table)
    assert list(zip(arms["market.delta"], arms["population.boundary"], strict=True)) == [
        (0.9, "trunc"),
        (0.98, "pess"),
    ]


def test_component_values_without_labels_appear_as_json(tmp_path: Path):
    config = _config(axes=[{"path": "population.boundary", "values": [{"kind": "truncation"}]}])
    arms = _arms(run_experiment(config, tmp_path).table)
    assert json.loads(arms["population.boundary"][0]) == {"kind": "truncation"}


@pytest.mark.parametrize(
    ("axes", "message"),
    [
        (
            [
                {
                    "zip": [
                        {"path": "market.delta", "values": [0.9, 0.98]},
                        {"path": "population.depth", "values": [1]},
                    ]
                }
            ],
            "equal lengths",
        ),
        (
            [{"path": "population.dpth", "values": [1]}],
            r"grid point 0 \(population.dpth=1\): unknown path 'population.dpth'",
        ),
        (
            [{"path": "population.depth", "values": [1, 0]}],
            r"grid point 1 \(population.depth=0\)",
        ),
        (
            [
                {"path": "population", "values": [{"kind": "fully_rational"}]},
                {"path": "population.depth", "values": [1]},
            ],
            "overlap",
        ),
        ([{"path": "market.delta", "values": [0.9], "labels": ["a", "b"]}], "one label per"),
    ],
)
def test_invalid_experiments_are_rejected_before_running(axes: list[Any], message: str):
    with pytest.raises(ValidationError, match=message):
        _config(axes=axes)


def test_metrics_with_the_same_columns_are_rejected():
    with pytest.raises(ValidationError, match="welfare"):
        _config(metrics=[{"kind": "welfare"}, {"kind": "welfare"}])


def _random_experiment(**fields: Any) -> ExperimentConfig:
    base = {"market": RANDOM_MARKET, "population": DEPTH_1}
    return _config(base=base, **fields)


def _seeds(table: pd.DataFrame) -> dict[tuple[int, int], int]:
    arms = _arms(table)
    return {
        (int(g), int(r)): int(s)
        for g, r, s in zip(arms["grid_point"], arms["replication"], arms["run_seed"], strict=True)
    }


def test_common_pairing_shares_the_seed_and_the_market_across_grid_points(tmp_path: Path):
    config = _random_experiment(
        axes=[{"path": "population.depth", "values": [1, 2, None]}], replications=3
    )
    seeds = _seeds(run_experiment(config, tmp_path).table)
    for r in range(3):
        assert seeds[0, r] == seeds[1, r] == seeds[2, r]
    assert len({seeds[0, r] for r in range(3)}) == 3
    # The same market configuration and seed build the same market, whatever the
    # population.
    market = MarketConfig.model_validate(RANDOM_MARKET)
    assert market.build(seeds[0, 0]).links == market.build(seeds[2, 0]).links


def test_grid_points_that_vary_delta_share_the_network_and_types(tmp_path: Path):
    config = _random_experiment(axes=[{"path": "market.delta", "values": [0.9, 0.99]}])
    seeds = _seeds(run_experiment(config, tmp_path).table)
    assert seeds[0, 0] == seeds[1, 0]
    a = MarketConfig.model_validate(RANDOM_MARKET).build(seeds[0, 0])
    b = MarketConfig.model_validate(RANDOM_MARKET | {"delta": 0.99}).build(seeds[1, 0])
    assert (a.links, a.v, a.c) == (b.links, b.v, b.c)


def test_more_replications_keep_the_earlier_seeds_and_another_seed_changes_them(
    tmp_path: Path,
):
    few = _seeds(run_experiment(_random_experiment(replications=2), tmp_path / "a").table)
    more = _seeds(run_experiment(_random_experiment(replications=5), tmp_path / "b").table)
    other = _seeds(
        run_experiment(_random_experiment(replications=2, seed=8), tmp_path / "c").table
    )
    assert all(more[key] == seed for key, seed in few.items())
    assert set(other.values()).isdisjoint(few.values())


def test_independent_pairing_gives_each_grid_point_its_own_seeds(tmp_path: Path):
    axis = {"path": "population.depth", "values": [1, 2]}
    config = _random_experiment(axes=[axis], replications=2, pairing="independent")
    table = run_experiment(config, tmp_path / "a").table
    seeds = _seeds(table)
    assert seeds[0, 0] != seeds[1, 0]
    assert len(_references(table)) == 4
    # Adding a value keeps the other grid points' seeds: they depend on the grid point's
    # run configuration, not on its position.
    wider = _random_experiment(
        axes=[{"path": "population.depth", "values": [3, 1, 2]}],
        replications=2,
        pairing="independent",
    )
    wider_seeds = _seeds(run_experiment(wider, tmp_path / "b").table)
    assert (wider_seeds[1, 0], wider_seeds[2, 1]) == (seeds[0, 0], seeds[1, 1])

    # The arithmetic is not part of the seed: an exact twin of a float experiment plays
    # the same markets and draws under independent pairing too.
    exact = config.model_copy(
        update={"base": config.base.model_copy(update={"arithmetic": "exact"})}
    )
    exact_seeds = _seeds(run_experiment(exact, tmp_path / "c").table)
    assert exact_seeds == seeds


def test_market_w_metrics_in_the_table(tmp_path: Path):
    # Hand values (tests/test_metrics.py): depth 1 against full rationality.
    config = _config(axes=[{"path": "population.depth", "values": [1, None]}])
    table = run_experiment(config, tmp_path).table
    arms, references = _arms(table), _references(table)
    depth_1 = arms[arms["population.depth"] == 1].iloc[0]
    assert_close(depth_1["dispersion_gap"], float(F(-221, 10609)), TOL)
    assert_close(depth_1["decomposition.trade_network.gap_within"], float(F(17750, 31827)), TOL)
    assert_close(depth_1["welfare"], 56.0, TOL)
    assert_close(depth_1["rejection_rate"], 1 / 5, 1e-15)
    infinite = arms[arms["population.depth"].isna()].iloc[0]
    assert infinite["dispersion_gap"] == 0.0
    assert len(references) == 1
    assert references["dispersion_gap"][0] == 0.0
    assert_close(references["welfare"][0], 62.0, TOL)
    assert set(table["mode"]) == {"exact"}


def test_exact_runs_are_evaluated_exactly_and_stored_as_floats(tmp_path: Path):
    base = {"market": W_MARKET, "population": DEPTH_1, "arithmetic": "exact"}
    table = run_experiment(_config(base=base), tmp_path).table
    depth_1 = _arms(table).iloc[0]
    assert isinstance(depth_1["dispersion_gap"], float)
    assert_close(depth_1["dispersion_gap"], float(F(-221, 10609)), TOL)


def test_a_market_without_trades_gives_missing_values(tmp_path: Path):
    market = {
        "topology": {
            "kind": "explicit",
            "buyers": ["b0"],
            "sellers": ["s0"],
            "links": [["b0", "s0"]],
        },
        "types": {"kind": "explicit", "v": {"b0": 0.25}, "c": {"s0": 0.5}},
        "delta": 0.9,
    }
    table = run_experiment(_config(base={"market": market, "population": DEPTH_1}), tmp_path).table
    assert math.isnan(table["price_variance"][0])
    assert table["idle_rate"][0] == 1.0


def test_the_table_and_the_configuration_are_written_to_the_store(tmp_path: Path):
    config = _config(axes=[{"path": "population.depth", "values": [1, 2]}])
    results = run_experiment(config, tmp_path)
    directory = tmp_path / "test"
    stored = pd.read_parquet(directory / "results.parquet")
    pd.testing.assert_frame_equal(stored, results.table)
    assert ExperimentConfig.model_validate_json((directory / "config.json").read_text()) == config


def test_the_configuration_round_trips_and_exports_a_json_schema():
    config = _config(
        axes=[{"path": "population.depth", "values": [1, None], "labels": ["k1", "inf"]}],
        pairing="independent",
        reference={"kind": "local_talamas", "depth": 3},
    )
    assert ExperimentConfig.model_validate_json(config.model_dump_json()) == config
    schema = ExperimentConfig.model_json_schema()
    assert {"base", "axes", "replications", "seed", "pairing", "reference", "metrics"} <= set(
        schema["properties"]
    )
