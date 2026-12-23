"""Bargaining agents in networked markets.

Price formation in stationary bipartite buyer-seller networks with boundedly
rational (depth-k) agents, benchmarked against Talamàs (2019).

The public API is what barnet's namespaces export (their ``__all__``):

- ``barnet``: markets, topologies and types, the example markets, run
  configurations, agents and their local models, the evaluator and the simulator,
  and the base classes for new components;
- ``barnet.talamas``: the fully rational benchmark (Talamàs's equilibrium);
- ``barnet.networks``: networks as objects of study: sides rules, network measures
  and network tools;
- ``barnet.metrics``: outcome metrics and market partitions;
- ``barnet.symbolic``: symbolic mode (closed forms);
- ``barnet.registries``: the component registries, where projects add components;
- ``barnet.testing``: contract checks for a project's own components;
- ``barnet.conjectures``: checks of claims over seeded samples;
- ``barnet.experiments`` (with ``barnet.experiments.index``): experiments, the store
  and its index;
- ``barnet.analysis``: claims, summaries, studies, sensitivity and figures.

Every other module is internal.
"""

from importlib.metadata import version

from barnet.agent_table import AgentOutcome, PlayedRun, play
from barnet.agents import (
    Agent,
    AgentStrategy,
    DepthByAgent,
    DepthBySide,
    ExplicitStrategies,
    FullyRational,
    FullyRationalAgent,
    LocalTalamas,
    Population,
    StationaryAgent,
)
from barnet.arithmetic import EXACT, FLOAT, Numbers
from barnet.by_measure import DepthByMeasure, MeasureTypes, QuantileBins
from barnet.components import Component, Registry
from barnet.evaluator import (
    Offer,
    PeriodOutcomeDistribution,
    PriceAtom,
    TransactionPriceDistribution,
    evaluate,
    evaluate_market,
)
from barnet.examples import talamas_m_double_prime, talamas_m_prime, talamas_w
from barnet.families import (
    BarabasiAlbertTopology,
    CompleteTopology,
    ConfigurationTopology,
    ErdosRenyiTopology,
    RandomGeometricTopology,
    StochasticBlockTopology,
    TreeTopology,
    WattsStrogatzTopology,
)
from barnet.genericity import GenericityReport, Tie, genericity_report
from barnet.local_models import (
    BoundaryRule,
    InducedSubgraph,
    LocalCutoffs,
    LocalModel,
    LocalNetwork,
    Pessimistic,
    Prior,
    TreeUnravelling,
    Truncation,
    local_cutoffs,
    local_cutoffs_in,
)
from barnet.market import BipartiteNetwork, BuyerSellerMarket, Network
from barnet.market_config import BreakdownCost, MarketConfig
from barnet.metric_columns import Metric
from barnet.network_measures import AgentMeasure, NetworkMeasure
from barnet.network_sources import FileTopology, NetworkxTopology
from barnet.run_config import RunConfig
from barnet.sides import SidesRule
from barnet.simulator import (
    EventLog,
    IdleEvent,
    OfferEvent,
    PeriodEnd,
    ReplacementEvent,
    TradeEvent,
    simulate,
)
from barnet.topologies import (
    CompleteBipartiteTopology,
    CountedNetwork,
    CycleTopology,
    ExplicitTopology,
    HypercubeTopology,
    LatticeTopology,
    PathTopology,
    RandomBipartiteTopology,
    RandomRegularTopology,
    ScaleFreeTopology,
    StarTopology,
    Topology,
)
from barnet.transforms import ConnectedTransform, RewiredTransform, TargetedTransform
from barnet.two_sided_families import (
    BipartiteBlockTopology,
    BipartiteConfigurationTopology,
    BipartiteGeometricTopology,
    BipartiteSmallWorldTopology,
)
from barnet.type_assignments import ExplicitTypes, TypeAssignment, Types, UniformTypes

__version__ = version(__name__)

__all__ = [
    "EXACT",
    "FLOAT",
    "Agent",
    "AgentMeasure",
    "AgentOutcome",
    "AgentStrategy",
    "BarabasiAlbertTopology",
    "BipartiteBlockTopology",
    "BipartiteConfigurationTopology",
    "BipartiteGeometricTopology",
    "BipartiteNetwork",
    "BipartiteSmallWorldTopology",
    "BoundaryRule",
    "BreakdownCost",
    "BuyerSellerMarket",
    "CompleteBipartiteTopology",
    "CompleteTopology",
    "Component",
    "ConfigurationTopology",
    "ConnectedTransform",
    "CountedNetwork",
    "CycleTopology",
    "DepthByAgent",
    "DepthByMeasure",
    "DepthBySide",
    "ErdosRenyiTopology",
    "EventLog",
    "ExplicitStrategies",
    "ExplicitTopology",
    "ExplicitTypes",
    "FileTopology",
    "FullyRational",
    "FullyRationalAgent",
    "GenericityReport",
    "HypercubeTopology",
    "IdleEvent",
    "InducedSubgraph",
    "LatticeTopology",
    "LocalCutoffs",
    "LocalModel",
    "LocalNetwork",
    "LocalTalamas",
    "MarketConfig",
    "MeasureTypes",
    "Metric",
    "Network",
    "NetworkMeasure",
    "NetworkxTopology",
    "Numbers",
    "Offer",
    "OfferEvent",
    "PathTopology",
    "PeriodEnd",
    "PeriodOutcomeDistribution",
    "Pessimistic",
    "PlayedRun",
    "Population",
    "PriceAtom",
    "Prior",
    "QuantileBins",
    "RandomBipartiteTopology",
    "RandomGeometricTopology",
    "RandomRegularTopology",
    "Registry",
    "ReplacementEvent",
    "RewiredTransform",
    "RunConfig",
    "ScaleFreeTopology",
    "SidesRule",
    "StarTopology",
    "StationaryAgent",
    "StochasticBlockTopology",
    "TargetedTransform",
    "Tie",
    "Topology",
    "TradeEvent",
    "TransactionPriceDistribution",
    "TreeTopology",
    "TreeUnravelling",
    "Truncation",
    "TypeAssignment",
    "Types",
    "UniformTypes",
    "WattsStrogatzTopology",
    "evaluate",
    "evaluate_market",
    "genericity_report",
    "local_cutoffs",
    "local_cutoffs_in",
    "play",
    "simulate",
    "talamas_m_double_prime",
    "talamas_m_prime",
    "talamas_w",
]
