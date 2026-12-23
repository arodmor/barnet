"""Network transforms: connected, rewired, targeted."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from barnet import BipartiteNetwork, Network
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.networks import spectral_radius
from barnet.registries import topologies
from barnet.testing import check_topology
from barnet.transforms import components


def _build(data: dict[str, Any], seed: int = 0) -> Network:
    return topologies.validate(data).build(np.random.default_rng(seed))


def _degrees(network: Network) -> Counter[str]:
    return Counter({a: len(network.neighbors(a)) for a in network.agents})


SPARSE = {"kind": "erdos_renyi", "n": 30, "link_probability": 0.06}
SMALL_WORLD = {"kind": "watts_strogatz", "n": 20, "d": 4, "rewiring_probability": 0.1}
TWO_SIDED = {
    "kind": "bipartite_configuration",
    "buyer_degrees": {"law": "sequence", "values": [4, 3, 3, 2, 2, 2, 2, 2]},
    "seller_degrees": {"law": "sequence", "values": [4, 3, 3, 2, 2, 2, 2, 2]},
}

TRANSFORMS: dict[str, dict[str, Any]] = {
    "connected_redraw": {
        "kind": "connected",
        "base": {"kind": "erdos_renyi", "n": 8, "link_probability": 0.5},
    },
    "connected_largest": {"kind": "connected", "base": SPARSE, "mode": "largest_component"},
    "rewired": {"kind": "rewired", "base": SMALL_WORLD, "swaps": 30},
    "rewired_per_link": {"kind": "rewired", "base": TWO_SIDED, "swaps_per_link": 2.0},
    "targeted": {
        "kind": "targeted",
        "base": SMALL_WORLD,
        "measure": {"kind": "clustering"},
        "column": "triangle_clustering",
        "target": 0.3,
        "tolerance": 0.05,
    },
}


@pytest.mark.parametrize("data", TRANSFORMS.values(), ids=TRANSFORMS.keys())
def test_every_transform_meets_the_topology_contract(data: dict[str, Any]) -> None:
    check_topology(topologies.validate(data))


# --- connected -----------------------------------------------------------------------


def test_redraw_returns_a_connected_draw():
    for seed in range(10):
        network = _build(
            {
                "kind": "connected",
                "base": {"kind": "erdos_renyi", "n": 10, "link_probability": 0.3},
            },
            seed,
        )
        assert len(components(network)) == 1


def test_redraw_fails_clearly_when_no_draw_is_connected():
    data = {
        "kind": "connected",
        "base": {"kind": "erdos_renyi", "n": 10, "link_probability": 0.0},
        "attempts": 3,
    }
    with pytest.raises(ValueError, match="disconnected in all 3 draws"):
        _build(data)


#: 4 buyers and 4 sellers on one 8-cycle: every agent has degree 2, so a degree-preserving
#: rewiring is either one 8-cycle or two 4-cycles (disconnected).
CYCLE = {
    "kind": "explicit",
    "buyers": ["b0", "b1", "b2", "b3"],
    "sellers": ["s0", "s1", "s2", "s3"],
    "links": [
        ["b0", "s0"],
        ["b1", "s0"],
        ["b1", "s1"],
        ["b2", "s1"],
        ["b2", "s2"],
        ["b3", "s2"],
        ["b3", "s3"],
        ["b0", "s3"],
    ],
}
REWIRED_CYCLE = {"kind": "rewired", "base": CYCLE, "swaps_per_link": 5}


def test_redraw_draws_a_new_rewiring_of_a_deterministic_base():
    # The rewiring's swaps come from a child stream that depends only on how the topology
    # stream was seeded, so drawing the base again from that stream repeats it.
    disconnected = [s for s in range(20) if len(components(_build(REWIRED_CYCLE, s))) > 1]
    assert disconnected  # seeds 7, 11, 12 and 15 at the time of writing
    for seed in disconnected:
        network = _build({"kind": "connected", "base": REWIRED_CYCLE}, seed)
        assert len(components(network)) == 1, seed
        assert network.agents == _build(CYCLE).agents
        assert set(_degrees(network).values()) == {2}


def test_redraw_keeps_a_connected_first_draw():
    for seed in range(20):
        first = _build(REWIRED_CYCLE, seed)
        if len(components(first)) == 1:
            redrawn = _build({"kind": "connected", "base": REWIRED_CYCLE}, seed)
            assert set(redrawn.links) == set(first.links), seed


def test_redraw_of_a_base_that_draws_from_the_stream_draws_it_again_from_the_stream():
    # Unchanged by the fix for deterministic bases: a stochastic base is drawn again from
    # the same, advanced, stream, so every stored network keeps its value.
    base = {"kind": "erdos_renyi", "n": 10, "link_probability": 0.15}
    built = topologies.validate(base)
    redrawn = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        draws = 1
        expected = built.build(rng)
        while len(components(expected)) > 1:
            expected = built.build(rng)
            draws += 1
        redrawn += draws > 1
        network = _build({"kind": "connected", "base": base}, seed)
        assert set(network.links) == set(expected.links), seed
    assert redrawn  # some seed needed a redraw


def test_largest_component_keeps_the_largest_component():
    base = _build(SPARSE, 2)
    largest = max(components(base), key=len)
    network = _build({"kind": "connected", "base": SPARSE, "mode": "largest_component"}, 2)
    assert network.agents == largest
    assert len(components(network)) == 1
    assert set(network.links) == {(i, j) for i, j in base.links if i in largest}


def test_largest_component_keeps_a_two_sided_network_two_sided():
    data = {
        "kind": "connected",
        "mode": "largest_component",
        "base": {"kind": "random_bipartite", "n_b": 10, "n_s": 10, "link_probability": 0.12},
    }
    network = _build(data, 1)
    assert isinstance(network, BipartiteNetwork)
    assert len(components(network)) == 1


# --- rewired -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_rewiring_keeps_degrees_and_makes_no_self_links_or_repeats(seed: int) -> None:
    base = _build(SMALL_WORLD, seed)
    network = _build({"kind": "rewired", "base": SMALL_WORLD, "swaps_per_link": 5}, seed)
    assert _degrees(network) == _degrees(base)
    assert len(set(network.links)) == len(network.links) == len(base.links)
    assert all(i != j for i, j in network.links)
    assert set(network.links) != set(base.links)


@pytest.mark.parametrize("seed", range(10))
def test_rewiring_a_two_sided_network_keeps_sides(seed: int) -> None:
    base = _build(TWO_SIDED, seed)
    network = _build({"kind": "rewired", "base": TWO_SIDED, "swaps": 200}, seed)
    assert isinstance(network, BipartiteNetwork)
    assert isinstance(base, BipartiteNetwork)
    assert (network.buyers, network.sellers) == (base.buyers, base.sellers)
    assert _degrees(network) == _degrees(base)
    buyers = set(network.buyers)
    assert all(b in buyers and s not in buyers for b, s in network.links)


def test_rewiring_keeps_sides_given_as_groups():
    base = {
        "kind": "networkx",
        "generator": "bipartite.random_graph",
        "parameters": {"n": 6, "m": 6, "p": 0.5},
    }
    built = _build(base, 3)
    network = _build({"kind": "rewired", "base": base, "swaps": 100}, 3)
    buyers = set(built.groups["buyer"])
    assert network.groups == built.groups
    assert all((i in buyers) != (j in buyers) for i, j in network.links)


def test_zero_swaps_return_the_base_network():
    assert _build({"kind": "rewired", "base": SMALL_WORLD, "swaps": 0}, 4) == _build(
        SMALL_WORLD, 4
    )


@pytest.mark.parametrize("swaps", [0, 5, 50])
def test_every_value_of_swaps_starts_from_the_same_base(swaps: int) -> None:
    # The base draws from the stream first; the swaps come from a spawned child, so a
    # transformed network's degrees are always those of the same base draw.
    base = _build({"kind": "erdos_renyi", "n": 25, "link_probability": 0.2}, 9)
    network = _build(
        {
            "kind": "rewired",
            "base": {"kind": "erdos_renyi", "n": 25, "link_probability": 0.2},
            "swaps": swaps,
        },
        9,
    )
    assert _degrees(network) == _degrees(base)


def test_swaps_and_swaps_per_link_are_exclusive():
    with pytest.raises(ValidationError, match="exactly one of swaps and swaps_per_link"):
        topologies.validate({"kind": "rewired", "base": SMALL_WORLD})
    with pytest.raises(ValidationError, match="exactly one of swaps and swaps_per_link"):
        topologies.validate(
            {"kind": "rewired", "base": SMALL_WORLD, "swaps": 1, "swaps_per_link": 1}
        )


# --- targeted ------------------------------------------------------------------------


def _targeted(target: float, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "targeted",
        "base": TWO_SIDED,
        "measure": {"kind": "spectral_radius"},
        "target": target,
        "tolerance": 0.02,
        "max_swaps": 3000,
    } | extra


def test_targeted_reaches_a_reachable_spectral_radius():
    # For these degrees lambda_1 ranges over about [2.6, 3.1] (probed by search).
    base_radius = spectral_radius(_build(TWO_SIDED, 1))
    for target in (base_radius + 0.15, base_radius - 0.1):
        network = _build(_targeted(target), 1)
        assert abs(spectral_radius(network) - target) <= 0.02
        assert _degrees(network) == _degrees(_build(TWO_SIDED, 1))


def test_targeted_fails_clearly_on_an_unreachable_target():
    # lambda_1 of a bipartite network is at most sqrt(max buyer degree * max seller degree) = 4.
    with pytest.raises(
        ValueError, match=r"spectral_radius reached .*not within 0.02 of the target 10"
    ):
        _build(_targeted(10.0, max_swaps=200), 1)


def test_targeted_keeps_the_network_connected_on_request():
    data = {
        "kind": "targeted",
        "base": {"kind": "connected", "base": SMALL_WORLD},
        "measure": {"kind": "distances"},
        "column": "diameter",
        "target": 4,
        "tolerance": 0.5,
        "max_swaps": 2000,
        "keep_connected": True,
    }
    network = _build(data, 2)
    assert len(components(network)) == 1


def test_transforms_nest():
    data = {
        "kind": "targeted",
        "base": {
            "kind": "connected",
            "base": {"kind": "rewired", "base": SMALL_WORLD, "swaps": 20},
        },
        # A near-regular small world's assortativity barely moves; its clustering does.
        "measure": {"kind": "clustering"},
        "column": "triangle_clustering",
        "target": 0.25,
        "tolerance": 0.05,
        "max_swaps": 2000,
    }
    check_topology(topologies.validate(data))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"measure": {"kind": "distances"}}, "name the column to target"),
        ({"column": "diameter"}, "not a column of the measure"),
        ({"tolerance": 0}, "greater than 0"),
    ],
)
def test_targeted_validation(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        topologies.validate(_targeted(2.0) | change)


def test_an_experiment_sweeping_the_target_records_the_targeted_measure(tmp_path: Path):
    config = ExperimentConfig.model_validate(
        {
            "name": "targets",
            "seed": 3,
            "base": {
                "market": {
                    # Every buyer has degree 3, so lambda_1 >= 3 and moving it up is easier
                    # than down. Even so the greedy search stalls short of a target for
                    # about 1 draw in 10 (these seeds are fixed, so the test is not flaky).
                    "topology": _targeted(
                        3.4,
                        tolerance=0.03,
                        base={
                            "kind": "bipartite_small_world",
                            "m": 20,
                            "d": 3,
                            "rewiring_probability": 0.3,
                        },
                    ),
                    "types": {"kind": "uniform"},
                    "delta": 0.9,
                },
                "population": {"kind": "local_talamas", "depth": 1},
            },
            "axes": [{"path": "market.topology.target", "values": [3.4, 3.5]}],
            "replications": 2,
            "metrics": [{"kind": "network", "measures": [{"kind": "spectral_radius"}]}],
        }
    )
    table = run_experiment(config, tmp_path).table
    arms = table.dropna(subset=["grid_point"])
    for _, row in arms.iterrows():
        target = 3.4 if row["grid_point"] == 0 else 3.5
        assert abs(row["network.spectral_radius"] - target) <= 0.03
