"""The ``networkx`` and ``file`` topologies."""

import shutil
from pathlib import Path
from typing import Any

import networkx
import numpy as np
import pytest
from pydantic import ValidationError

from barnet import MarketConfig, NetworkxTopology, RunConfig
from barnet.experiments import ExperimentConfig, run_id
from barnet.network_sources import SEED_BOUND, network_from_graph, project_root
from barnet.registries import topologies
from barnet.testing import check_topology

nx: Any = networkx

RING = {
    "kind": "file",
    "path": "tests/data/ring6.edgelist",
    "format": "edgelist",
    "sha256": "bb62291bd4cef391c9dfe85a917a450e5b33530626c1d809f5efbb84bce1fa8a",
}
PATH = {
    "kind": "file",
    "path": "tests/data/path5.graphml",
    "format": "graphml",
    "sha256": "29fe0492f066ef79cea9a2bad940563fcc4bc2ee482d63bc27a0a88bf3e5d436",
    "groups": "side",
}


# --- networkx ------------------------------------------------------------------------


def test_a_generator_gives_networkx_output_with_the_drawn_seed():
    topology = NetworkxTopology(
        generator="watts_strogatz_graph", parameters={"n": 20, "k": 4, "p": 0.3}
    )
    network = topology.build(np.random.default_rng(5))
    seed = int(np.random.default_rng(5).integers(SEED_BOUND))
    expected = nx.watts_strogatz_graph(20, 4, 0.3, seed=seed)
    assert network.agents == tuple(f"i{k}" for k in range(20))
    assert {frozenset(link) for link in network.links} == {
        frozenset((f"i{u}", f"i{v}")) for u, v in expected.edges()
    }


def test_the_same_run_seed_gives_the_same_network():
    config = MarketConfig.model_validate(
        {
            "topology": {
                "kind": "networkx",
                "generator": "gnp_random_graph",
                "parameters": {"n": 15, "p": 0.3},
            },
            "sides": {"kind": "max_cut"},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    assert config.build(run_seed=3) == config.build(run_seed=3)
    assert config.build(run_seed=3).links != config.build(run_seed=4).links


def test_tuple_nodes_become_their_string_form():
    network = NetworkxTopology(generator="grid_2d_graph", parameters={"m": 2, "n": 3}).build(
        np.random.default_rng(0)
    )
    assert "(0, 0)" in network.agents
    assert ("(0, 0)", "(0, 1)") in network.links
    assert len(network.links) == 7


def test_a_bipartite_generator_gives_a_market_as_built():
    config = MarketConfig.model_validate(
        {
            "topology": {
                "kind": "networkx",
                "generator": "bipartite.random_graph",
                "parameters": {"n": 4, "m": 5, "p": 0.6},
            },
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    market = config.build(run_seed=1)
    assert market.buyers == ("i0", "i1", "i2", "i3")
    assert market.sellers == ("i4", "i5", "i6", "i7", "i8")
    assert market.dropped_links == 0


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"generator": "no_such_graph"}, "not a public networkx generator"),
        ({"generator": "nx"}, "not a public networkx generator"),
        ({"generator": "_random_subset"}, "not a public networkx generator"),
        ({"generator": "bipartite.math"}, "not a public networkx generator"),
        ({"generator": "cycle_graph", "parameters": {"m": 4}}, "do not fit"),
        ({"generator": "cycle_graph", "parameters": {}}, "do not fit"),
        ({"generator": "gnp_random_graph", "parameters": {"n": 4, "p": 0.5, "seed": 1}}, "seed"),
        (
            {"generator": "gnp_random_graph", "parameters": {"n": 4, "p": 0.5, "directed": True}},
            "directed",
        ),
        (
            {"generator": "configuration_model", "parameters": {"deg_sequence": [1, 1]}},
            "multigraph",
        ),
        (
            {"generator": "random_k_out_graph", "parameters": {"n": 5, "k": 2, "alpha": 1}},
            "directed",
        ),
        (
            {"generator": "watts_strogatz_graph", "parameters": {"n": 4, "k": 6, "p": 0.1}},
            "refused",
        ),
    ],
)
def test_bad_generators_fail_at_validation(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        topologies.validate({"kind": "networkx", **data})


def test_parameters_are_frozen_and_round_trip():
    topology = NetworkxTopology(
        generator="stochastic_block_model",
        parameters={"sizes": [3, 3], "p": [[0.9, 0.1], [0.1, 0.9]]},
    )
    with pytest.raises(TypeError):
        topology.parameters["sizes"] = [1]  # type: ignore[index]  reason: asserting immutability
    dumped = topology.model_dump(mode="json")
    assert dumped["parameters"] == {"sizes": [3, 3], "p": [[0.9, 0.1], [0.1, 0.9]]}
    assert NetworkxTopology.model_validate(dumped) == topology
    check_topology(topology)


def test_a_self_loop_from_a_draw_is_refused():
    graph = nx.Graph([(0, 0), (0, 1)])
    with pytest.raises(ValueError, match="self-loop"):
        network_from_graph(graph)


def test_nodes_whose_names_collide_are_refused():
    graph = nx.Graph([(1, "i1")])
    with pytest.raises(ValueError, match="same name"):
        network_from_graph(graph)


# --- file ----------------------------------------------------------------------------


def test_the_project_root_holds_the_pyproject():
    assert (project_root() / "pyproject.toml").is_file()


def test_an_edge_list_file_is_read():
    network = topologies.validate(RING).build(np.random.default_rng(0))
    assert network.agents == ("x0", "x1", "x2", "x3", "x4", "x5")
    assert len(network.links) == 6
    check_topology(topologies.validate(RING))


def test_a_graphml_file_with_sides_becomes_a_market_as_built():
    config = MarketConfig.model_validate(
        {"topology": PATH, "types": {"kind": "uniform"}, "delta": 0.9}
    )
    market = config.build(run_seed=0)
    assert market.buyers == ("b0", "b1", "b2")
    assert market.sellers == ("s0", "s1")


def test_a_changed_file_fails_at_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (tmp_path / "data").mkdir()
    shutil.copy(project_root() / RING["path"], tmp_path / "data" / "ring.edgelist")
    monkeypatch.chdir(tmp_path)
    topology = topologies.validate(RING | {"path": "data/ring.edgelist"})
    assert len(topology.build(np.random.default_rng(0)).links) == 6
    with (tmp_path / "data" / "ring.edgelist").open("a") as file:
        file.write("x0 x3\n")
    with pytest.raises(ValueError, match="changed since the configuration was written"):
        topology.build(np.random.default_rng(0))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"path": "tests/data/missing.edgelist"}, "no file"),
        ({"path": "/etc/hosts"}, "relative to the project root"),
        ({"sha256": "abc"}, "should match pattern"),
        ({"groups": "side"}, "groups needs GraphML"),
    ],
)
def test_bad_files_fail_at_validation(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        topologies.validate(RING | change)


def test_the_path_and_digest_are_in_the_run_id():
    def market(topology: dict[str, Any]) -> dict[str, Any]:
        return {
            "topology": topology,
            "sides": {"kind": "double_cover"},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }

    base = {"market": market(RING), "population": {"kind": "fully_rational"}}
    config = ExperimentConfig.model_validate(
        {"name": "files", "seed": 1, "base": base, "replications": 1}
    )
    other_digest = RunConfig.model_validate(base | {"market": market(RING | {"sha256": "0" * 64})})
    other_path = RunConfig.model_validate(base | {"market": market(PATH)})
    ids = {
        run_id(config, RunConfig.model_validate(base), 1, "code"),
        run_id(config, other_digest, 1, "code"),
        run_id(config, other_path, 1, "code"),
    }
    assert len(ids) == 3
