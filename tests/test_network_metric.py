"""The ``network`` metric: network measures as results-table columns (network lens, 02)."""

import itertools
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, override

import numpy as np
import pytest
from pydantic import ValidationError

from barnet import Network, NetworkMeasure, RunConfig, Topology
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.metrics import Outcome
from barnet.network_measures import MeasureValue
from barnet.registries import metrics, network_measures, topologies
from tests.experiment_support import RANDOM_3X3

_CALLS = itertools.count()


@network_measures.register
class _CountingMeasure(NetworkMeasure):
    """Counts how often it measures: the metric must measure each market once."""

    kind: Literal["test_counting"] = "test_counting"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("calls",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return {"calls": next(_CALLS)}


@topologies.register
class _NoLinks(Topology):
    """A buyer and a seller who cannot trade: a network with no links."""

    kind: Literal["test_no_links"] = "test_no_links"

    @override
    def build(self, rng: np.random.Generator) -> Network:
        return Network(("b", "s"), (), {"buyer": ("b",), "seller": ("s",)})


def test_columns_are_prefixed_with_network():
    metric = metrics.validate({"kind": "network", "measures": [{"kind": "spectral_radius"}]})
    assert metric.columns() == (
        "network.spectral_radius",
        "network.dropped_link_share",
        "network.erased_link_share",
    )
    assert metric.smooth_columns() == metric.columns()


def test_the_default_measures():
    metric = metrics.validate({"kind": "network"})
    assert "network.diameter" in metric.columns()
    assert "network.spectral_radius" in metric.columns()
    assert "network.square_clustering" in metric.columns()


def test_repeated_columns_are_refused_at_validation():
    with pytest.raises(ValidationError, match="appears twice"):
        metrics.validate({"kind": "network", "measures": [{"kind": "size"}, {"kind": "size"}]})


def test_values_measure_the_outcomes_market():
    run = RunConfig.model_validate(
        {
            "market": {
                "topology": {"kind": "cycle", "m": 4},
                "types": {"kind": "uniform"},
                "delta": 0.9,
            },
            "population": {"kind": "fully_rational"},
        }
    )
    outcome = Outcome.of_run(run, run_seed=1)
    metric = metrics.validate({"kind": "network", "measures": [{"kind": "distances"}]})
    values = metric.values(outcome, outcome)
    assert (values["network.diameter"], values["network.radius"]) == (4, 4)
    mean = values["network.mean_distance"]
    assert isinstance(mean, float)
    assert math.isclose(mean, 16 / 7)


def _outcome(sides: dict[str, Any], topology: dict[str, Any]) -> Outcome:
    run = RunConfig.model_validate(
        {
            "market": {
                "topology": topology,
                "sides": sides,
                "types": {"kind": "uniform"},
                "delta": 0.9,
            },
            "population": {"kind": "local_talamas", "depth": 1},
        }
    )
    return Outcome.of_run(run, run_seed=2)


def test_the_dropped_link_share_is_the_share_the_sides_rule_dropped():
    metric = metrics.validate({"kind": "network", "measures": []})
    # A periodic 3 x 3 lattice (a torus) has 18 links and odd cycles.
    torus = {"kind": "lattice", "dimensions": [3, 3], "periodic": True}
    outcome = _outcome({"kind": "max_cut"}, torus)
    share = metric.values(outcome, outcome)["network.dropped_link_share"]
    assert share == outcome.market.dropped_links / 18
    assert outcome.market.dropped_links > 0
    assert len(outcome.market.links) + outcome.market.dropped_links == 18


def test_the_dropped_link_share_is_zero_as_built_and_missing_without_links():
    metric = metrics.validate({"kind": "network", "measures": []})
    built = _outcome({"kind": "as_built"}, {"kind": "cycle", "m": 3})
    assert metric.values(built, built)["network.dropped_link_share"] == 0
    empty = _outcome({"kind": "as_built"}, {"kind": "test_no_links"})
    assert metric.values(empty, empty)["network.dropped_link_share"] is None
    # A project's topology that implements only `build` erases nothing; with nothing
    # drawn, the erased share is missing too.
    assert empty.market.erased_links == 0
    assert metric.values(empty, empty)["network.erased_link_share"] is None


def test_an_experiment_records_network_measures_once_per_market(tmp_path: Path):
    data: dict[str, Any] = {
        "name": "shape",
        "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
        "axes": [{"path": "population.depth", "values": [1, 2, None]}],
        "replications": 3,
        "seed": 5,
        "metrics": [
            {"kind": "rates"},
            {"kind": "network", "measures": [{"kind": "size"}, {"kind": "test_counting"}]},
        ],
    }
    table = run_experiment(ExperimentConfig.model_validate(data), tmp_path).table
    assert {"network.n", "network.links", "network.calls"} <= set(table.columns)
    assert set(table["network.n"]) == {6}
    # Three markets (one per replication), shared by three arms and the reference runs.
    calls = table.groupby("replication")["network.calls"].nunique()
    assert list(calls) == [1, 1, 1]
    assert table["network.calls"].nunique() == 3
