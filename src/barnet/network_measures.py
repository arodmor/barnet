"""Network measures: what a network looks like, as numbers.

Two extension points (``design/05 §3.1``), each a component registry:

- a **network-level measure** (:class:`NetworkMeasure`, registry
  :data:`network_measures`) gives named scalar values of a whole network: its diameter,
  its spectral radius, its clustering, ...;
- an **agent-level measure** (:class:`AgentMeasure`, registry :data:`agent_measures`)
  gives one value per agent: her degree, her betweenness, her Katz-Bonacich
  centrality, ...

Both see only the role-free :class:`~barnet.Network`, so they serve any market kind. A
value that is undefined for a network (the diameter of a disconnected network) is
``None``, stored as missing; nothing silently restricts a measure to the largest
component. A parameterized measure puts its parameter in its column name
(``coverage_k2``, ``katz_a0.1``).

Numerics. Distances are breadth-first (exact). Spectral measures use a dense symmetric
eigensolver up to :data:`DENSE_LIMIT` agents and a sparse one (ARPACK, with a fixed start
vector) above it; both are deterministic on a machine, and agree across machines to
floating-point rounding (about 1e-12 relative). Betweenness, PageRank, core numbers,
clustering, girth and matchings come from networkx.

Cost. At 1,000 agents (a random regular or a two-sided small-world market, d = 4), each
measure takes at most about 0.15 s from a cold start, except betweenness, about 1.5 s
(Brandes's exact algorithm, time n m). Measures that share distances or a spectrum
compute them once per network (2026-12-03, ``make bench`` machine).
"""

import functools
import math
from abc import abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, override

import numpy as np
import numpy.typing as npt
from networkx.algorithms.bipartite import hopcroft_karp_matching, robins_alexander_clustering
from networkx.algorithms.centrality import betweenness_centrality
from networkx.algorithms.cluster import average_clustering, square_clustering
from networkx.algorithms.core import core_number
from networkx.algorithms.cycles import girth
from networkx.algorithms.link_analysis.pagerank_alg import pagerank
from networkx.algorithms.matching import max_weight_matching
from networkx.classes.graph import Graph
from pydantic import Field
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as sparse_linalg

from barnet.bipartite import NotBipartiteError, two_coloring
from barnet.components import Component, Registry
from barnet.market import BuyerSellerMarket, Network

type MeasureValue = float | int | None
type Floats = npt.NDArray[np.float64]

#: Largest network whose spectra are computed with the dense eigensolver.
DENSE_LIMIT = 1500
#: Relative tolerance under which two leading eigenvalues count as equal. A computed
#: eigenvalue errs by about n ε λ₁ (Weyl), at most 1500 * 2.2e-16 ≈ 3e-13 relative on the
#: dense path, so a true tie always falls within 1e-9 (a margin of 3,000). A true gap
#: below 1e-9 λ₁ is reported as a tie: the leading eigenvector's error grows like
#: ε λ₁ / gap, about 1e-7 there, so such a centrality would not be reliable anyway.
EIGEN_TIE = 1e-9
#: PageRank's stopping tolerance (networkx's ``tol``: the L1 change per iteration over n
#: agents); far below the differences a study can resolve, and it converges in at most
#: about log(1e-12) / log(damping) ≈ 170 iterations at the default damping.
PAGERANK_TOLERANCE = 1e-12
#: PageRank's default damping, the probability of following a link.
PAGERANK_DAMPING = 0.85


# --- the network's matrices, computed once per network --------------------------------


@functools.lru_cache(maxsize=16)
def _adjacency(network: Network) -> sparse.csr_array:
    index = {agent: k for k, agent in enumerate(network.agents)}
    rows = [index[i] for i, _ in network.links] + [index[j] for _, j in network.links]
    cols = [index[j] for _, j in network.links] + [index[i] for i, _ in network.links]
    data = np.ones(len(rows))
    return sparse.csr_array((data, (rows, cols)), shape=(network.n, network.n))


@functools.lru_cache(maxsize=16)
def _distances(network: Network) -> Floats:
    """All-pairs hop distances; ``inf`` between agents in different components."""
    return csgraph.shortest_path(_adjacency(network), method="D", unweighted=True)


@functools.lru_cache(maxsize=16)
def _degrees(network: Network) -> Floats:
    return np.asarray(_adjacency(network).sum(axis=1), dtype=float).ravel()


@functools.lru_cache(maxsize=16)
def _graph(network: Network) -> "Graph[str]":
    graph: Graph[str] = Graph()
    graph.add_nodes_from(network.agents)
    graph.add_edges_from(network.links)
    return graph


def _top_eigen(matrix: sparse.csr_array, count: int) -> tuple[Floats, Floats]:
    """Return the ``count`` largest eigenvalues (descending) and their eigenvectors.

    ``matrix`` is an adjacency matrix or a (negated) Laplacian: symmetric, with the
    network's links as its off-diagonal pattern. Up to :data:`DENSE_LIMIT` agents it is
    solved whole; above, each connected component is solved alone (dense when small
    enough) and the eigenvalues merged. Lanczos from one start vector sees one direction
    per eigenspace, so solving the whole matrix would miss an eigenvalue that two
    components share (a disconnected network's zero Laplacian eigenvalue, or two
    components with the same λ₁).
    """
    n = matrix.shape[0]
    if n <= DENSE_LIMIT:
        return _dense_top(matrix, count)
    _, labels = csgraph.connected_components(matrix, directed=False)
    values: list[float] = []
    vectors: list[Floats] = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        block = sparse.csr_array(matrix[members][:, members])
        found, directions = (
            _dense_top(block, count) if len(members) <= DENSE_LIMIT else _sparse_top(block, count)
        )
        for k, value in enumerate(found):
            vector = np.zeros(n)
            vector[members] = directions[:, k]
            values.append(float(value))
            vectors.append(vector)
    order = np.argsort(values, kind="stable")[::-1][:count]
    return np.asarray(values, dtype=float)[order], np.stack(vectors, axis=1)[:, order]


def _dense_top(matrix: sparse.csr_array, count: int) -> tuple[Floats, Floats]:
    values, vectors = np.linalg.eigh(matrix.toarray())
    order = np.argsort(values)[::-1][:count]
    return values[order], vectors[:, order]


def _sparse_top(matrix: sparse.csr_array, count: int) -> tuple[Floats, Floats]:
    """ARPACK on a connected component of more than :data:`DENSE_LIMIT` agents."""
    n = matrix.shape[0]
    # A fixed start vector, for determinism. It must not be constant: a constant vector
    # lies in a Laplacian's null space, where ARPACK cannot start. This one is positive,
    # so it also overlaps an adjacency matrix's Perron vector.
    start = 1.0 + np.arange(n, dtype=float) / n
    values, vectors = sparse_linalg.eigsh(matrix, k=count, which="LA", v0=start)
    order = np.argsort(values)[::-1]
    return np.asarray(values[order], dtype=float), np.asarray(vectors[:, order], dtype=float)


@functools.lru_cache(maxsize=16)
def _adjacency_spectrum(network: Network) -> tuple[Floats, Floats]:
    return _top_eigen(_adjacency(network), min(2, network.n))


@functools.lru_cache(maxsize=16)
def _is_bipartite(network: Network) -> bool:
    try:
        two_coloring(network)
    except NotBipartiteError:
        return False
    return True


def _connected(network: Network) -> bool:
    return network.n > 0 and bool(np.isfinite(_distances(network)).all())


def spectral_radius(network: Network) -> float:
    """Return the spectral radius λ₁ of the network's adjacency matrix.

    Parameters
    ----------
    network
        The network.

    Returns
    -------
    float
        The largest eigenvalue of the adjacency matrix (0 without links).
    """
    if not network.links:
        return 0.0
    return float(_adjacency_spectrum(network)[0][0])


# --- network-level measures -------------------------------------------------------------


class NetworkMeasure(Component):
    """Base of every network-level measure: named scalar values of a network."""

    @abstractmethod
    def columns(self) -> tuple[str, ...]:
        """Return the names of the values this measure gives, in order."""

    @abstractmethod
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        """Return the value of every column, in :meth:`columns` order.

        Parameters
        ----------
        network
            The network to measure.

        Returns
        -------
        Mapping of str to float, int or None
            Each column's value; ``None`` where undefined for this network.
        """


network_measures: Registry[NetworkMeasure] = Registry(NetworkMeasure)


@network_measures.register
class Size(NetworkMeasure):
    """The number of agents and links, and the density (links over possible links).

    Parameters
    ----------
    kind
        The component's registered name, ``"size"``.
    """

    kind: Literal["size"] = "size"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("n", "links", "density")

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        n, links = network.n, len(network.links)
        density = 2 * links / (n * (n - 1)) if n > 1 else None
        return {"n": n, "links": links, "density": density}


@network_measures.register
class Components(NetworkMeasure):
    """The number of components and the share of agents in the largest one.

    Parameters
    ----------
    kind
        The component's registered name, ``"components"``.
    """

    kind: Literal["components"] = "components"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("components", "largest_component_share")

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n == 0:
            return {"components": 0, "largest_component_share": None}
        count, labels = csgraph.connected_components(_adjacency(network), directed=False)
        largest = int(np.bincount(labels).max())
        return {"components": int(count), "largest_component_share": largest / network.n}


@network_measures.register
class Distances(NetworkMeasure):
    """The diameter, the radius and the mean distance between pairs of agents.

    Distances count links. All three are missing on a disconnected network (and the
    mean distance with fewer than two agents).

    Parameters
    ----------
    kind
        The component's registered name, ``"distances"``.
    """

    kind: Literal["distances"] = "distances"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("diameter", "radius", "mean_distance")

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if not _connected(network):
            return dict.fromkeys(self.columns())
        distances = _distances(network)
        eccentricity = distances.max(axis=1)
        n = network.n
        mean = float(distances.sum()) / (n * (n - 1)) if n > 1 else None
        return {
            "diameter": int(eccentricity.max()),
            "radius": int(eccentricity.min()),
            "mean_distance": mean,
        }


@network_measures.register
class SpectralRadius(NetworkMeasure):
    """The spectral radius λ₁(A): the largest eigenvalue of the adjacency matrix.

    It is at least the mean degree and at most the maximum degree; on a d-regular network
    it is d, on the complete bipartite network K_{a,b} it is √(ab).

    Parameters
    ----------
    kind
        The component's registered name, ``"spectral_radius"``.
    """

    kind: Literal["spectral_radius"] = "spectral_radius"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("spectral_radius",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return {"spectral_radius": spectral_radius(network) if network.n else None}


@network_measures.register
class SpectralGap(NetworkMeasure):
    """The gap λ₁ - λ₂ between the two largest eigenvalues of the adjacency matrix.

    Missing with fewer than two agents.

    Parameters
    ----------
    kind
        The component's registered name, ``"spectral_gap"``.
    """

    kind: Literal["spectral_gap"] = "spectral_gap"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("spectral_gap",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n < 2:  # noqa: PLR2004  reason: two eigenvalues
            return {"spectral_gap": None}
        top = _adjacency_spectrum(network)[0]
        return {"spectral_gap": float(top[0] - top[1])}


@network_measures.register
class AlgebraicConnectivity(NetworkMeasure):
    """The algebraic connectivity: the second-smallest eigenvalue of the Laplacian.

    It is positive exactly when the network is connected (0 otherwise); on the complete
    network of n agents it is n. Missing with fewer than two agents.

    Parameters
    ----------
    kind
        The component's registered name, ``"algebraic_connectivity"``.
    """

    kind: Literal["algebraic_connectivity"] = "algebraic_connectivity"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("algebraic_connectivity",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n < 2:  # noqa: PLR2004  reason: the second eigenvalue
            return {"algebraic_connectivity": None}
        laplacian = sparse.csr_array(csgraph.laplacian(_adjacency(network)))
        # The second-smallest eigenvalue of L is minus the second-largest of -L.
        top = _top_eigen(-laplacian, 2)[0]
        return {"algebraic_connectivity": max(0.0, float(-top[1]))}


@network_measures.register
class Degrees(NetworkMeasure):
    """Degree statistics over all agents: mean, variance, min, max and heterogeneity.

    The variance is the population variance; the heterogeneity is variance / mean²
    (missing when the mean is 0).

    Parameters
    ----------
    kind
        The component's registered name, ``"degrees"``.
    """

    kind: Literal["degrees"] = "degrees"

    @override
    def columns(self) -> tuple[str, ...]:
        return (
            "degree_mean",
            "degree_variance",
            "degree_min",
            "degree_max",
            "degree_heterogeneity",
        )

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n == 0:
            return dict.fromkeys(self.columns())
        degrees = _degrees(network)
        mean = math.fsum(degrees) / network.n
        variance = math.fsum((d - mean) ** 2 for d in degrees) / network.n
        return {
            "degree_mean": mean,
            "degree_variance": variance,
            "degree_min": int(degrees.min()),
            "degree_max": int(degrees.max()),
            "degree_heterogeneity": variance / mean**2 if mean > 0 else None,
        }


@network_measures.register
class Assortativity(NetworkMeasure):
    """Degree assortativity: the correlation of the degrees at the two ends of a link.

    Newman's coefficient, over both orientations of every link. Missing without links
    or when every link joins agents of equal degree variance 0 (a regular network).

    Parameters
    ----------
    kind
        The component's registered name, ``"assortativity"``.
    """

    kind: Literal["assortativity"] = "assortativity"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("degree_assortativity",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if not network.links:
            return {"degree_assortativity": None}
        degree = dict(zip(network.agents, _degrees(network), strict=True))
        ends = np.array(
            [(degree[i], degree[j]) for i, j in network.links]
            + [(degree[j], degree[i]) for i, j in network.links]
        )
        if np.ptp(ends[:, 0]) == 0:
            return {"degree_assortativity": None}
        return {"degree_assortativity": float(np.corrcoef(ends[:, 0], ends[:, 1])[0, 1])}


@network_measures.register
class Clustering(NetworkMeasure):
    """Clustering: triangle, square and bipartite (Robins-Alexander).

    - ``triangle_clustering``: the mean local clustering coefficient (agents of degree
      below 2 count 0). It is always 0 on a bipartite network, which has no triangles:
      use the other two there.
    - ``square_clustering``: the mean of Lind et al.'s square clustering coefficient.
    - ``bipartite_clustering``: Robins and Alexander's coefficient, 4 x the number of
      4-cycles over the number of paths of three links; missing on a network that is not
      bipartite or has no such paths.

    Parameters
    ----------
    kind
        The component's registered name, ``"clustering"``.
    """

    kind: Literal["clustering"] = "clustering"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("triangle_clustering", "square_clustering", "bipartite_clustering")

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n == 0:
            return dict.fromkeys(self.columns())
        graph = _graph(network)
        squares = _squares(network)
        bipartite = None
        if _is_bipartite(network) and _paths_of_three(network) > 0:
            bipartite = float(robins_alexander_clustering(graph))
        return {
            "triangle_clustering": float(average_clustering(graph)),
            "square_clustering": math.fsum(squares.values()) / network.n,
            "bipartite_clustering": bipartite,
        }


def _squares(network: Network) -> dict[str, float]:
    found = square_clustering(_graph(network))
    assert isinstance(found, dict)  # every agent's, since no nodes were named
    return {str(a): float(v) for a, v in found.items()}


def _paths_of_three(network: Network) -> int:
    degrees = dict(zip(network.agents, _degrees(network), strict=True))
    return int(sum((degrees[i] - 1) * (degrees[j] - 1) for i, j in network.links))


@network_measures.register
class Girth(NetworkMeasure):
    """The girth: the length of the shortest cycle; missing on a forest.

    Parameters
    ----------
    kind
        The component's registered name, ``"girth"``.
    """

    kind: Literal["girth"] = "girth"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("girth",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        shortest = girth(_graph(network))
        return {"girth": None if math.isinf(shortest) else int(shortest)}


@network_measures.register
class Degeneracy(NetworkMeasure):
    """The degeneracy: the largest k with a non-empty k-core.

    Parameters
    ----------
    kind
        The component's registered name, ``"degeneracy"``.
    """

    kind: Literal["degeneracy"] = "degeneracy"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("degeneracy",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        cores = _core_numbers(network)
        return {"degeneracy": max(cores.values(), default=0)}


def _core_numbers(network: Network) -> dict[str, int]:
    return {str(a): int(k) for a, k in core_number(_graph(network)).items()}


@network_measures.register
class Matching(NetworkMeasure):
    """The share of agents a maximum matching pairs: 2 x its size over n.

    On a bipartite network the matching is Hopcroft-Karp's; otherwise it is the maximum
    cardinality matching of Edmonds's algorithm, much slower on large networks.

    Parameters
    ----------
    kind
        The component's registered name, ``"matching"``.
    """

    kind: Literal["matching"] = "matching"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("matching_share",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n == 0:
            return {"matching_share": None}
        graph = _graph(network)
        if _is_bipartite(network):
            color = two_coloring(network)
            top = [a for a in network.agents if color[a] == 0]
            matched = len(hopcroft_karp_matching(graph, top_nodes=top))
        else:
            matched = 2 * len(max_weight_matching(graph, maxcardinality=True))
        return {"matching_share": matched / network.n}


def _ball_shares(network: Network, depth: int) -> Floats:
    """Each agent's share of the network within ``depth`` links (herself included)."""
    return (_distances(network) <= depth).sum(axis=1) / network.n


@network_measures.register
class Coverage(NetworkMeasure):
    """The coverage at depth k: the mean share of the network within k links of an agent.

    N_k(i), the agents within k links of i (i included), is what a depth-k agent sees;
    coverage 1 means every agent sees the whole network.

    Parameters
    ----------
    kind
        The component's registered name, ``"coverage"``.
    depth
        The depth k, at least 1.
    """

    kind: Literal["coverage"] = "coverage"
    depth: int = Field(ge=1)

    @override
    def columns(self) -> tuple[str, ...]:
        return (f"coverage_k{self.depth}",)

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if network.n == 0:
            return {self.columns()[0]: None}
        return {self.columns()[0]: float(_ball_shares(network, self.depth).mean())}


# --- agent-level measures ---------------------------------------------------------------


class AgentMeasure(Component):
    """Base of every agent-level measure: one value per agent of a network."""

    @abstractmethod
    def column(self) -> str:
        """Return the name of the measure's column."""

    @abstractmethod
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        """Return every agent's value.

        Parameters
        ----------
        network
            The network to measure.

        Returns
        -------
        Mapping of str to float, int or None
            Each agent's value, by id; ``None`` where undefined.
        """


agent_measures: Registry[AgentMeasure] = Registry(AgentMeasure)


def _by_agent(network: Network, values: Iterable[MeasureValue]) -> dict[str, MeasureValue]:
    return dict(zip(network.agents, values, strict=True))


@agent_measures.register
class AgentDegree(AgentMeasure):
    """An agent's degree: her number of links.

    Parameters
    ----------
    kind
        The component's registered name, ``"degree"``.
    """

    kind: Literal["degree"] = "degree"

    @override
    def column(self) -> str:
        return "degree"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return _by_agent(network, (int(d) for d in _degrees(network)))


@agent_measures.register
class Eccentricity(AgentMeasure):
    """An agent's eccentricity: her largest distance to another agent.

    Missing for everyone on a disconnected network.

    Parameters
    ----------
    kind
        The component's registered name, ``"eccentricity"``.
    """

    kind: Literal["eccentricity"] = "eccentricity"

    @override
    def column(self) -> str:
        return "eccentricity"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if not _connected(network):
            return dict.fromkeys(network.agents)
        return _by_agent(network, (int(e) for e in _distances(network).max(axis=1)))


@agent_measures.register
class Closeness(AgentMeasure):
    """An agent's closeness centrality, Wasserman and Faust's form for any network.

    With r agents reachable from her (herself included), closeness is
    (r - 1)/(n - 1) x (r - 1)/(sum of her distances to them); 0 for an isolated agent. On
    a connected network it is (n - 1)/(sum of distances), as in networkx.

    Parameters
    ----------
    kind
        The component's registered name, ``"closeness"``.
    """

    kind: Literal["closeness"] = "closeness"

    @override
    def column(self) -> str:
        return "closeness"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        n = network.n
        result: list[MeasureValue] = []
        for row in _distances(network):
            reached = row[np.isfinite(row)]
            r, total = len(reached), float(reached.sum())
            result.append((r - 1) / (n - 1) * (r - 1) / total if total > 0 else 0.0)
        return _by_agent(network, result)


@agent_measures.register
class Harmonic(AgentMeasure):
    """An agent's harmonic centrality: the sum of 1/distance to every other agent.

    Agents she cannot reach add 0.

    Parameters
    ----------
    kind
        The component's registered name, ``"harmonic"``.
    """

    kind: Literal["harmonic"] = "harmonic"

    @override
    def column(self) -> str:
        return "harmonic"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        distances = _distances(network)
        with np.errstate(divide="ignore"):
            inverse = np.where(distances > 0, 1.0 / distances, 0.0)
        return _by_agent(network, (float(v) for v in inverse.sum(axis=1)))


@agent_measures.register
class Betweenness(AgentMeasure):
    """An agent's betweenness centrality, normalized to [0, 1] (Brandes's algorithm).

    The share of shortest paths between other agents that pass through her, divided by
    the number of such pairs, (n - 1)(n - 2)/2.

    Parameters
    ----------
    kind
        The component's registered name, ``"betweenness"``.
    """

    kind: Literal["betweenness"] = "betweenness"

    @override
    def column(self) -> str:
        return "betweenness"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        scores = betweenness_centrality(_graph(network), normalized=True)
        return _by_agent(network, (float(scores[a]) for a in network.agents))


@agent_measures.register
class Eigenvector(AgentMeasure):
    """An agent's eigenvector centrality: her entry in the adjacency matrix's leading eigenvector.

    The eigenvector of λ₁ with unit Euclidean norm and nonnegative entries. Missing for
    everyone when λ₁ is not a simple eigenvalue (two components with the same λ₁, or no
    links), since the eigenvector is then not unique.

    Parameters
    ----------
    kind
        The component's registered name, ``"eigenvector"``.
    """

    kind: Literal["eigenvector"] = "eigenvector"

    @override
    def column(self) -> str:
        return "eigenvector"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if not network.links:
            return dict.fromkeys(network.agents)
        top, vectors = _adjacency_spectrum(network)
        if len(top) > 1 and top[0] - top[1] <= EIGEN_TIE * top[0]:
            return dict.fromkeys(network.agents)
        vector = vectors[:, 0]
        vector = np.abs(vector) / np.linalg.norm(vector)
        return _by_agent(network, (float(v) for v in vector))


def _label(value: float) -> str:
    return f"{value:g}"


@agent_measures.register
class Katz(AgentMeasure):
    """An agent's Katz-Bonacich centrality: her entry of (I - alpha A)⁻¹ 1.

    The number of walks that start at her, each walk of length l weighted by alpha**l
    (Ballester, Calvó-Armengol and Zenou 2006). The series converges only for
    alpha < 1/λ₁(A); for larger alpha every value is missing.

    Parameters
    ----------
    kind
        The component's registered name, ``"katz"``.
    alpha
        The decay alpha, positive.
    """

    kind: Literal["katz"] = "katz"
    alpha: float = Field(gt=0)

    @override
    def column(self) -> str:
        return f"katz_a{_label(self.alpha)}"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        if self.alpha * spectral_radius(network) >= 1:
            return dict.fromkeys(network.agents)
        system = sparse.identity(network.n, format="csc") - self.alpha * _adjacency(network)
        solution = sparse_linalg.spsolve(sparse.csc_array(system), np.ones(network.n))
        return _by_agent(network, (float(v) for v in np.atleast_1d(solution)))


@agent_measures.register
class PageRank(AgentMeasure):
    """An agent's PageRank, with damping ``damping`` (networkx, :data:`PAGERANK_TOLERANCE`).

    Parameters
    ----------
    kind
        The component's registered name, ``"pagerank"``.
    damping
        The damping factor, in (0, 1); :data:`PAGERANK_DAMPING` by default (named in
        the column otherwise).
    """

    kind: Literal["pagerank"] = "pagerank"
    damping: float = Field(default=PAGERANK_DAMPING, gt=0, lt=1)

    @override
    def column(self) -> str:
        return (
            "pagerank" if self.damping == PAGERANK_DAMPING else f"pagerank_d{_label(self.damping)}"
        )

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        scores = pagerank(
            _graph(network), alpha=self.damping, tol=PAGERANK_TOLERANCE, max_iter=10_000
        )
        return _by_agent(network, (float(scores[a]) for a in network.agents))


@agent_measures.register
class CoreNumber(AgentMeasure):
    """An agent's core number: the largest k such that she is in the network's k-core.

    Parameters
    ----------
    kind
        The component's registered name, ``"core_number"``.
    """

    kind: Literal["core_number"] = "core_number"

    @override
    def column(self) -> str:
        return "core_number"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        cores = _core_numbers(network)
        return _by_agent(network, (cores[a] for a in network.agents))


@agent_measures.register
class SquareClustering(AgentMeasure):
    """An agent's square clustering coefficient (Lind et al. 2005).

    The local clustering that is meaningful on bipartite networks, which have no
    triangles.

    Parameters
    ----------
    kind
        The component's registered name, ``"square_clustering"``.
    """

    kind: Literal["square_clustering"] = "square_clustering"

    @override
    def column(self) -> str:
        return "square_clustering"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        squares = _squares(network)
        return _by_agent(network, (float(squares[a]) for a in network.agents))


@agent_measures.register
class AgentCoverage(AgentMeasure):
    """An agent's coverage at depth k: the share of the network within k links of her.

    Parameters
    ----------
    kind
        The component's registered name, ``"coverage"``.
    depth
        The depth k, at least 1.
    """

    kind: Literal["coverage"] = "coverage"
    depth: int = Field(ge=1)

    @override
    def column(self) -> str:
        return f"coverage_k{self.depth}"

    @override
    def values(self, network: Network) -> Mapping[str, MeasureValue]:
        return _by_agent(network, (float(v) for v in _ball_shares(network, self.depth)))


# --- computing measures -----------------------------------------------------------------


def _network_of(network: Network | BuyerSellerMarket) -> Network:
    return network.network if isinstance(network, BuyerSellerMarket) else network


def check_unique_columns(names: Iterable[str], what: str) -> None:
    """Raise if a column name repeats.

    Parameters
    ----------
    names
        The column names.
    what
        What the columns belong to, for the message.

    Raises
    ------
    ValueError
        If a name appears twice.
    """
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"{what}: column {name!r} appears twice")
        seen.add(name)


def measure_network(
    network: Network | BuyerSellerMarket, measures: Sequence[NetworkMeasure]
) -> dict[str, MeasureValue]:
    """Return the values of network-level ``measures`` on a network or a market's network.

    Parameters
    ----------
    network
        The network, or a market (its network is measured).
    measures
        The measures.

    Returns
    -------
    dict of str to float, int or None
        Every measure's columns, in order.

    Raises
    ------
    ValueError
        If two measures give the same column.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import HypercubeTopology
    >>> from barnet.networks import Distances, SpectralRadius, measure_network
    >>> cube = HypercubeTopology(d=3).build(np.random.default_rng(0))
    >>> values = measure_network(cube, [Distances(), SpectralRadius()])
    >>> values["diameter"], round(values["spectral_radius"], 9)
    (3, 3.0)
    """
    check_unique_columns((c for m in measures for c in m.columns()), "network measures")
    target = _network_of(network)
    values: dict[str, MeasureValue] = {}
    for measure in measures:
        given = measure.values(target)
        values.update({column: given[column] for column in measure.columns()})
    return values


def measure_agents(
    network: Network | BuyerSellerMarket, measures: Sequence[AgentMeasure]
) -> dict[str, dict[str, MeasureValue]]:
    """Return the values of agent-level ``measures``: column, then agent, to value.

    Parameters
    ----------
    network
        The network, or a market (its network is measured).
    measures
        The measures.

    Returns
    -------
    dict of str to dict of str to float, int or None
        Each measure's column, mapped to every agent's value.

    Raises
    ------
    ValueError
        If two measures give the same column.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import StarTopology
    >>> from barnet.networks import AgentDegree, Betweenness, measure_agents
    >>> star = StarTopology(center="buyer", leaves=3).build(np.random.default_rng(0))
    >>> values = measure_agents(star, [AgentDegree(), Betweenness()])
    >>> values["degree"]["b0"], values["betweenness"]["b0"], values["betweenness"]["s0"]
    (3, 1.0, 0.0)
    """
    check_unique_columns((m.column() for m in measures), "agent measures")
    target = _network_of(network)
    return {measure.column(): dict(measure.values(target)) for measure in measures}
