"""Networks as objects of study: sides rules, network measures and network tools.

A topology builds a role-free :class:`~barnet.Network`; a buyer-seller market gets its
buyers and sellers from it through a sides rule (``MarketConfig.sides``). Network-level
measures (diameter, spectral radius, clustering, ...) and agent-level measures (degree,
betweenness, Katz-Bonacich centrality, ...) describe a network; the ``network`` metric
records the former in experiments. The base classes (:class:`~barnet.SidesRule`,
:class:`~barnet.NetworkMeasure`, :class:`~barnet.AgentMeasure`) are in ``barnet`` with
the other extension points' bases; their registries are in ``barnet.registries``.

What the built-in measures mean on buyer-seller networks, and which of them are
degenerate there, is explained in :doc:`/explanation/networks`.
"""

from barnet.bipartite import NotBipartiteError, two_coloring
from barnet.degrees import PoissonDegrees, PowerLawDegrees, SequenceDegrees
from barnet.network_measures import (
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
    spectral_radius,
)
from barnet.network_sources import network_from_graph, project_root, resolve_generator
from barnet.sides import (
    AsBuilt,
    ByMeasure,
    DoubleCover,
    MaxCut,
    RandomSides,
    Sides,
    sides_from_colors,
)
from barnet.transforms import components

__all__ = [
    "DENSE_LIMIT",
    "AgentCoverage",
    "AgentDegree",
    "AlgebraicConnectivity",
    "AsBuilt",
    "Assortativity",
    "Betweenness",
    "ByMeasure",
    "Closeness",
    "Clustering",
    "Components",
    "CoreNumber",
    "Coverage",
    "Degeneracy",
    "Degrees",
    "Distances",
    "DoubleCover",
    "Eccentricity",
    "Eigenvector",
    "Girth",
    "Harmonic",
    "Katz",
    "Matching",
    "MaxCut",
    "NotBipartiteError",
    "PageRank",
    "PoissonDegrees",
    "PowerLawDegrees",
    "RandomSides",
    "SequenceDegrees",
    "Sides",
    "Size",
    "SpectralGap",
    "SpectralRadius",
    "SquareClustering",
    "components",
    "measure_agents",
    "measure_network",
    "network_from_graph",
    "project_root",
    "resolve_generator",
    "sides_from_colors",
    "spectral_radius",
    "two_coloring",
]
