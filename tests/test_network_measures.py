"""Network measures against closed forms and networkx."""

import itertools
import math
from typing import Any

import networkx
import numpy as np
import pytest

from barnet import (
    CompleteBipartiteTopology,
    CycleTopology,
    HypercubeTopology,
    MarketConfig,
    Network,
    PathTopology,
    RandomBipartiteTopology,
    StarTopology,
)
from barnet.networks import (
    DENSE_LIMIT,
    AgentCoverage,
    AgentDegree,
    AlgebraicConnectivity,
    Assortativity,
    Betweenness,
    Closeness,
    Clustering,
    Components,
    CoreNumber,
    Coverage,
    Degeneracy,
    Degrees,
    Distances,
    Eccentricity,
    Eigenvector,
    Girth,
    Harmonic,
    Katz,
    Matching,
    PageRank,
    Size,
    SpectralGap,
    SpectralRadius,
    SquareClustering,
    measure_agents,
    measure_network,
)

RNG = np.random.default_rng(0)
# networkx's own functions are the reference here; its stubs leave many untyped.
nx: Any = networkx


# Rounding allowed between a measure and its exact value or reference, relative and
# absolute. These networks have at most 80 agents and largest degree about 10, so
# ‖A‖₂ = λ₁ ≤ 10; a backward-stable symmetric eigensolver (LAPACK, or ARPACK at its
# default tol = 0) errs in each eigenvalue by about n ε ‖A‖₂ ≤ 80 * 2.2e-16 * 10 ≈ 2e-13
# (Weyl), so 1e-12 leaves a margin of 5. The networkx references run the same
# algorithms in another summation order, which changes values by a few ε.
ROUNDING = 1e-12


def close(value: object, expected: float) -> bool:
    """Whether a measured value is a number within ``ROUNDING`` of ``expected``."""
    assert isinstance(value, int | float), f"{value!r} is not a number"
    return math.isclose(value, expected, rel_tol=ROUNDING, abs_tol=ROUNDING)


def _complete(n: int) -> Network:
    agents = tuple(f"a{k}" for k in range(n))
    return Network(agents, itertools.combinations(agents, 2))


def _graph(network: Network) -> Any:
    graph = nx.Graph()
    graph.add_nodes_from(network.agents)
    graph.add_edges_from(network.links)
    return graph


def _random_networks() -> list[Network]:
    """Random bipartite networks of several densities, and a random general network."""
    found: list[Network] = [
        RandomBipartiteTopology(n_b=12, n_s=10, link_probability=p).build(
            np.random.default_rng(seed)
        )
        for seed, p in enumerate((0.15, 0.3, 0.6))
    ]
    rng = np.random.default_rng(9)
    agents = tuple(f"a{k}" for k in range(20))
    pairs = [pair for pair in itertools.combinations(agents, 2) if rng.random() < 0.2]
    return [*found, Network(agents, pairs)]


# --- closed forms ------------------------------------------------------------------------


@pytest.mark.parametrize("m", [2, 3, 5, 8])
def test_a_cycle_of_length_2m_has_diameter_m(m: int):
    cycle = CycleTopology(m=m).build(RNG)
    values = measure_network(cycle, [Distances(), SpectralRadius(), Girth()])
    assert values["diameter"] == m
    assert values["radius"] == m
    assert close(values["spectral_radius"], 2.0)
    assert values["girth"] == 2 * m


@pytest.mark.parametrize("n", [2, 3, 6])
def test_a_path_has_diameter_n_minus_1_and_no_girth(n: int):
    path = PathTopology(n=n).build(RNG)
    values = measure_network(path, [Distances(), Girth()])
    assert values["diameter"] == n - 1
    assert values["radius"] == (n - 1 + 1) // 2
    assert values["girth"] is None


@pytest.mark.parametrize(("a", "b"), [(1, 1), (2, 3), (4, 4), (3, 7)])
def test_the_complete_bipartite_network_has_spectral_radius_sqrt_ab(a: int, b: int):
    network = CompleteBipartiteTopology(n_b=a, n_s=b).build(RNG)
    values = measure_network(network, [SpectralRadius(), SpectralGap(), Size()])
    assert close(values["spectral_radius"], math.sqrt(a * b))
    # The spectrum is √(ab), 0 (n - 2 times) and -√(ab); K_{1,1} has no zero eigenvalue.
    second = 0.0 if a + b > 2 else -1.0
    assert close(values["spectral_gap"], math.sqrt(a * b) - second)
    assert values["links"] == a * b


@pytest.mark.parametrize("d", [1, 2, 3, 4, 6])
def test_the_hypercube_has_spectral_radius_and_diameter_d(d: int):
    cube = HypercubeTopology(d=d).build(RNG)
    values = measure_network(cube, [SpectralRadius(), Distances(), AlgebraicConnectivity()])
    assert close(values["spectral_radius"], d)
    assert values["diameter"] == d
    assert close(values["algebraic_connectivity"], 2.0)


@pytest.mark.parametrize("n", [2, 3, 5, 9])
def test_the_complete_network_has_algebraic_connectivity_n(n: int):
    values = measure_network(_complete(n), [AlgebraicConnectivity(), Size(), Clustering()])
    assert close(values["algebraic_connectivity"], n)
    assert values["density"] == 1.0
    if n >= 3:
        assert values["triangle_clustering"] == 1.0
        assert values["bipartite_clustering"] is None  # not bipartite


def test_the_center_of_a_star_lies_on_every_shortest_path():
    star = StarTopology(center="seller", leaves=4).build(RNG)
    values = measure_agents(star, [Betweenness(), AgentDegree(), Eccentricity()])
    assert values["betweenness"]["s0"] == 1.0
    assert all(values["betweenness"][b] == 0.0 for b in star.buyers)
    assert values["degree"]["s0"] == 4
    assert values["eccentricity"]["s0"] == 1
    assert values["eccentricity"]["b0"] == 2


def test_a_bipartite_network_has_no_triangles_but_squares():
    values = measure_network(CompleteBipartiteTopology(n_b=3, n_s=3).build(RNG), [Clustering()])
    assert values["triangle_clustering"] == 0.0
    assert close(values["square_clustering"], 1.0)
    assert close(values["bipartite_clustering"], 1.0)


def test_coverage_counts_the_agent_and_everyone_within_k_links():
    path = PathTopology(n=5).build(RNG)  # b0 s0 b1 s1 b2
    covered = measure_agents(path, [AgentCoverage(depth=1), AgentCoverage(depth=4)])
    assert close(covered["coverage_k1"]["b0"], 2 / 5)
    assert close(covered["coverage_k1"]["b1"], 3 / 5)
    assert all(v == 1.0 for v in covered["coverage_k4"].values())
    mean = measure_network(path, [Coverage(depth=1)])["coverage_k1"]
    assert close(mean, (2 + 3 + 3 + 3 + 2) / 25)


def test_katz_centrality_solves_the_walk_series_and_is_undefined_past_one_over_lambda():
    cube = HypercubeTopology(d=3).build(RNG)  # 3-regular: (I - aA)^-1 1 = 1 / (1 - 3a)
    values = measure_agents(cube, [Katz(alpha=0.1), Katz(alpha=0.4)])
    assert all(close(v, 1 / (1 - 0.3)) for v in values["katz_a0.1"].values())
    assert all(v is None for v in values["katz_a0.4"].values())


def test_parameterized_measures_name_their_parameter():
    assert Katz(alpha=0.05).column() == "katz_a0.05"
    assert PageRank().column() == "pagerank"
    assert PageRank(damping=0.9).column() == "pagerank_d0.9"
    assert Coverage(depth=3).columns() == ("coverage_k3",)


# --- undefined values --------------------------------------------------------------------


def test_distances_are_missing_on_a_disconnected_network():
    network = Network(("a", "b", "c", "d"), (("a", "b"), ("c", "d")))
    values = measure_network(network, [Distances(), Components(), AlgebraicConnectivity()])
    assert values["diameter"] is None
    assert values["mean_distance"] is None
    assert values["components"] == 2
    assert values["largest_component_share"] == 0.5
    assert close(values["algebraic_connectivity"], 0.0)
    agents = measure_agents(network, [Eccentricity(), Eigenvector()])
    assert set(agents["eccentricity"].values()) == {None}
    assert set(agents["eigenvector"].values()) == {None}  # two equal leading eigenvalues


def test_a_regular_network_has_no_assortativity():
    values = measure_network(CycleTopology(m=4).build(RNG), [Assortativity(), Degrees()])
    assert values["degree_assortativity"] is None
    assert values["degree_heterogeneity"] == 0.0


def test_a_network_without_links():
    network = Network(("a", "b"), ())
    values = measure_network(network, [Size(), SpectralRadius(), Assortativity(), Degrees()])
    assert values == {
        "n": 2,
        "links": 0,
        "density": 0.0,
        "spectral_radius": 0.0,
        "degree_assortativity": None,
        "degree_mean": 0.0,
        "degree_variance": 0.0,
        "degree_min": 0,
        "degree_max": 0,
        "degree_heterogeneity": None,
    }


def test_repeated_columns_are_refused():
    with pytest.raises(ValueError, match="'diameter' appears twice"):
        measure_network(CycleTopology(m=3).build(RNG), [Distances(), Distances()])
    with pytest.raises(ValueError, match="'degree' appears twice"):
        measure_agents(CycleTopology(m=3).build(RNG), [AgentDegree(), AgentDegree()])


# --- agreement with networkx -------------------------------------------------------------


@pytest.mark.parametrize("network", _random_networks())
def test_network_measures_agree_with_networkx(network: Network):
    graph = _graph(network)
    values = measure_network(
        network,
        [Size(), Components(), Degrees(), Assortativity(), Clustering(), Degeneracy(), Matching()],
    )
    assert close(values["density"], nx.density(graph))
    assert values["components"] == nx.number_connected_components(graph)
    assert close(values["triangle_clustering"], nx.average_clustering(graph))
    assert close(values["degree_assortativity"], nx.degree_assortativity_coefficient(graph))
    assert values["degeneracy"] == max(nx.core_number(graph).values())
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    assert close(values["matching_share"], 2 * len(matching) / network.n)
    largest = graph.subgraph(max(nx.connected_components(graph), key=len))
    big = measure_network(Network(tuple(largest.nodes), tuple(largest.edges)), [Distances()])
    assert big["diameter"] == nx.diameter(largest)
    assert close(big["mean_distance"], nx.average_shortest_path_length(largest))


@pytest.mark.parametrize("network", _random_networks())
def test_agent_measures_agree_with_networkx(network: Network):
    graph = _graph(network)
    values = measure_agents(
        network,
        [Closeness(), Harmonic(), Betweenness(), PageRank(), CoreNumber(), SquareClustering()],
    )
    expected = {
        "closeness": nx.closeness_centrality(graph),
        "harmonic": nx.harmonic_centrality(graph),
        "betweenness": nx.betweenness_centrality(graph),
        "pagerank": nx.pagerank(graph, tol=1e-12, max_iter=10_000),
        "core_number": nx.core_number(graph),
        "square_clustering": nx.square_clustering(graph),
    }
    for column, reference in expected.items():
        for agent in network.agents:
            assert close(values[column][agent], reference[agent]), column


def test_eigenvector_centrality_agrees_with_networkx_on_a_connected_network():
    network = HypercubeTopology(d=2).build(RNG)
    agents = tuple(f"a{k}" for k in range(7))
    network = Network(agents, [*itertools.pairwise(agents), ("a0", "a3"), ("a2", "a6")])
    reference = nx.eigenvector_centrality_numpy(_graph(network))
    values = measure_agents(network, [Eigenvector()])["eigenvector"]
    for agent in agents:
        assert close(values[agent], reference[agent])


def test_measures_are_identical_on_repeated_calls_and_from_a_market():
    config = MarketConfig.model_validate(
        {
            "topology": {"kind": "random_regular", "m": 30, "d": 3},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    market = config.build(run_seed=2)
    measures = [SpectralRadius(), SpectralGap(), Distances(), Clustering()]
    first = measure_network(market, measures)
    assert first == measure_network(market.network, measures)
    assert first == measure_network(config.build(run_seed=2), measures)


def test_spectral_measures_above_the_dense_limit_match_the_hypercube_spectrum():
    # Q_11 has 2,048 agents (above DENSE_LIMIT, so the sparse eigensolver runs). Its
    # adjacency spectrum is d - 2j and its Laplacian spectrum 2j (j = 0..d): exact values.
    d = 11
    cube = HypercubeTopology(d=d).build(RNG)
    assert cube.n > DENSE_LIMIT
    values = measure_network(cube, [SpectralRadius(), SpectralGap(), AlgebraicConnectivity()])
    assert close(values["spectral_radius"], d)
    assert close(values["spectral_gap"], 2.0)
    assert close(values["algebraic_connectivity"], 2.0)


def test_algebraic_connectivity_above_the_dense_limit_is_zero_when_disconnected():
    cube = HypercubeTopology(d=10).build(RNG)
    twice = Network(
        tuple(f"{copy}{agent}" for copy in "xy" for agent in cube.agents),
        tuple((f"{copy}{a}", f"{copy}{b}") for copy in "xy" for a, b in cube.links),
    )
    assert twice.n > DENSE_LIMIT
    values = measure_network(twice, [AlgebraicConnectivity(), SpectralRadius()])
    assert close(values["algebraic_connectivity"], 0.0)
    assert close(values["spectral_radius"], 10.0)


def test_equal_components_above_the_dense_limit_tie_their_leading_eigenvalue():
    # One start vector sees one direction per eigenspace; the two copies' λ₁ = 10 must
    # still count twice: a gap of 0, and no eigenvector centrality.
    cube = HypercubeTopology(d=10).build(RNG)
    twice = Network(
        tuple(f"{copy}{agent}" for copy in "xy" for agent in cube.agents),
        tuple((f"{copy}{a}", f"{copy}{b}") for copy in "xy" for a, b in cube.links),
    )
    assert close(measure_network(twice, [SpectralGap()])["spectral_gap"], 0.0)
    centrality = measure_agents(twice, [Eigenvector()])["eigenvector"]
    assert set(centrality.values()) == {None}
