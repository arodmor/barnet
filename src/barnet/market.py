"""Networks and buyer-seller markets: who can trade with whom, and the agents' primitives.

A :class:`Network` is role-free: agents, undirected links and named groups of agents. The
buyer-seller market is the baseline market of Talamàs (2019); its network is a
:class:`BipartiteNetwork`, a network whose ``buyer`` and ``seller`` groups split the
agents in two with every link across. Later components use the market's role-free
queries (agents, neighbors, discount factors, proposer probabilities, surplus) wherever
the theory allows, so that markets with other roles can be added as new market kinds
(decision D-E6).
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

type Side = Literal["buyer", "seller"]
type Link = tuple[str, str]


@dataclass(frozen=True, init=False)
class Network:
    """A network of who can bargain with whom: agents, undirected links, named groups.

    A link is an unordered pair of distinct agents, stored with the agent that comes
    first in ``agents`` first; links are kept sorted, so that iteration is reproducible
    across processes. Groups are named tuples of agents (in agent order); they need not
    cover every agent and may overlap, and a market kind gives them their meaning.

    Parameters
    ----------
    agents
        The agents' ids, in order.
    links
        The pairs of agents that can bargain, in any order and orientation.
    groups
        Named groups of agents; none if omitted.

    Raises
    ------
    ValueError
        If an agent is repeated, a link joins an agent to herself or to an agent not in
        the network, a link is repeated, or a group names an unknown agent or repeats
        one.

    Examples
    --------
    >>> from barnet import Network
    >>> triangle = Network(("a", "b", "c"), (("b", "a"), ("c", "b"), ("a", "c")))
    >>> triangle.links
    (('a', 'b'), ('a', 'c'), ('b', 'c'))
    >>> triangle.neighbors("b")
    ('a', 'c')
    """

    agents: tuple[str, ...]
    links: tuple[Link, ...]
    groups: Mapping[str, tuple[str, ...]]
    _neighbors: Mapping[str, tuple[str, ...]] = field(compare=False, repr=False)

    def __init__(
        self,
        agents: Iterable[str],
        links: Iterable[Link],
        groups: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        agents = tuple(agents)
        repeated = sorted(agent for agent, count in Counter(agents).items() if count > 1)
        if repeated:
            raise ValueError(f"{repeated[0]!r} appears more than once")
        position = {agent: k for k, agent in enumerate(agents)}
        canonical: list[Link] = []
        for link in links:
            i, j = link
            if i not in position or j not in position:
                raise ValueError(f"link {link!r} must join two agents of the network")
            if i == j:
                raise ValueError(f"link {link!r} joins {i!r} to herself")
            canonical.append((i, j) if position[i] < position[j] else (j, i))
        if len(set(canonical)) != len(canonical):
            raise ValueError("duplicate link in the network")
        frozen_groups: dict[str, tuple[str, ...]] = {}
        for name, given in (groups or {}).items():
            members = tuple(given)
            for agent in members:
                if agent not in position:
                    raise ValueError(f"group {name!r} names {agent!r}, not an agent")
            if len(set(members)) != len(members):
                raise ValueError(f"group {name!r} repeats an agent")
            frozen_groups[name] = tuple(sorted(members, key=position.__getitem__))
        neighbors: dict[str, list[str]] = {agent: [] for agent in agents}
        for i, j in canonical:
            neighbors[i].append(j)
            neighbors[j].append(i)
        object.__setattr__(self, "agents", agents)
        object.__setattr__(self, "links", tuple(sorted(canonical)))
        object.__setattr__(self, "groups", MappingProxyType(frozen_groups))
        frozen = {agent: tuple(sorted(ns)) for agent, ns in neighbors.items()}
        object.__setattr__(self, "_neighbors", MappingProxyType(frozen))

    def __hash__(self) -> int:
        """Hash the agents, the links and the groups."""
        return hash((self.agents, self.links, tuple(sorted(self.groups.items()))))

    @property
    def n(self) -> int:
        """The number of agents."""
        return len(self.agents)

    def neighbors(self, agent: str) -> tuple[str, ...]:
        """Return the agents linked to ``agent``, sorted.

        Parameters
        ----------
        agent
            An agent of the network.

        Returns
        -------
        tuple of str
            The agents linked to it, sorted.
        """
        return self._neighbors[agent]


class BipartiteNetwork(Network):
    """A buyer-seller network: a :class:`Network` whose links each join a buyer and a seller.

    The buyers and the sellers are the network's ``buyer`` and ``seller`` groups; the
    agents are the buyers, then the sellers. Links are stored as (buyer, seller) pairs,
    sorted.

    Parameters
    ----------
    buyers
        The buyers' ids.
    sellers
        The sellers' ids.
    links
        The (buyer, seller) pairs that can trade, in any order.
    groups
        Further named groups of agents (not ``buyer`` or ``seller``); none if omitted.

    Raises
    ------
    ValueError
        If an agent is on both sides, a link does not join a buyer and a seller, a link
        is repeated, or a further group is named ``buyer`` or ``seller``.
    """

    def __init__(
        self,
        buyers: Iterable[str],
        sellers: Iterable[str],
        links: Iterable[Link],
        groups: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        buyers, sellers, links = tuple(buyers), tuple(sellers), tuple(links)
        for side in (buyers, sellers):
            repeated = sorted(agent for agent, count in Counter(side).items() if count > 1)
            if repeated:
                raise ValueError(f"{repeated[0]!r} appears more than once")
        both = set(buyers) & set(sellers)
        if both:
            raise ValueError(f"{sorted(both)[0]!r} is both a buyer and a seller")
        buyer_set, seller_set = set(buyers), set(sellers)
        for link in links:
            buyer, seller = link
            if buyer not in buyer_set or seller not in seller_set:
                raise ValueError(f"link {link!r} must join a buyer and a seller of the network")
        further = dict(groups or {})
        for name in ("buyer", "seller"):
            if name in further:
                raise ValueError(f"the {name!r} group is set by the sides")
        super().__init__(buyers + sellers, links, {"buyer": buyers, "seller": sellers} | further)

    def __repr__(self) -> str:
        """Show the buyers, the sellers and the links."""
        return (
            f"BipartiteNetwork(buyers={self.buyers!r}, sellers={self.sellers!r}, "
            f"links={self.links!r})"
        )

    @property
    def buyers(self) -> tuple[str, ...]:
        """The buyers, in order."""
        return self.groups["buyer"]

    @property
    def sellers(self) -> tuple[str, ...]:
        """The sellers, in order."""
        return self.groups["seller"]


@dataclass(frozen=True, init=False)
class BuyerSellerMarket:
    """A market of buyers and sellers trading along the links of a network.

    Parameters
    ----------
    network
        Who can trade with whom.
    v
        Each buyer's value.
    c
        Each seller's cost.
    delta
        Each agent's discount factor, in (0, 1).
    q
        Each agent's proposer probability; uniform (1/n) if omitted.
    dropped_links
        The links of the network a topology built that the sides rule dropped, because
        they joined two buyers or two sellers (``barnet.sides``); 0 if omitted.
    erased_links
        The drawn pairs the topology erased while drawing the network (an erased
        configuration model's; :class:`~barnet.topologies.CountedNetwork`); 0 if omitted.
    proposer_cost
        The proposer cost c^pro, what the proposer of a rejected offer pays; 0 if
        omitted.
    approached_cost
        The approached cost c^app, what the agent who rejects an offer pays; 0 if
        omitted. A positive approached cost needs a positive proposer cost and a common
        discount factor (the breakdown-cost benchmark assumes one).

    Raises
    ------
    ValueError
        If a type, discount factor or proposer probability is missing, given for an
        unknown agent, or out of range, or the proposer probabilities do not sum to 1,
        or ``dropped_links`` or ``erased_links`` is negative; or if a breakdown cost is
        negative or not finite, or the approached cost is positive while the proposer
        cost is 0 or the discount factors differ.
    """

    network: BipartiteNetwork
    v: Mapping[str, float]
    c: Mapping[str, float]
    delta: Mapping[str, float]
    q: Mapping[str, float]
    dropped_links: int
    erased_links: int
    proposer_cost: float
    approached_cost: float
    _neighbors: Mapping[str, tuple[str, ...]] = field(compare=False, repr=False)

    def __init__(
        self,
        network: BipartiteNetwork,
        v: Mapping[str, float],
        c: Mapping[str, float],
        delta: Mapping[str, float],
        q: Mapping[str, float] | None = None,
        *,
        dropped_links: int = 0,
        erased_links: int = 0,
        proposer_cost: float = 0.0,
        approached_cost: float = 0.0,
    ) -> None:
        agents = network.agents
        if dropped_links < 0:
            raise ValueError(f"dropped_links must not be negative, got {dropped_links}")
        if erased_links < 0:
            raise ValueError(f"erased_links must not be negative, got {erased_links}")
        _check_keys(v, network.buyers, "value", "buyer")
        _check_keys(c, network.sellers, "cost", "seller")
        _check_keys(delta, agents, "discount factor", "agent")
        for agent, value in (*v.items(), *c.items()):
            if not math.isfinite(value):
                raise ValueError(f"type of {agent!r} must be finite, got {value}")
        for agent, factor in delta.items():
            if not 0 < factor < 1:
                raise ValueError(f"discount factor of {agent!r} must be in (0, 1), got {factor}")
        if q is None:
            q = dict.fromkeys(agents, 1 / len(agents))
        _check_keys(q, agents, "proposer probability", "agent")
        if any(p <= 0 for p in q.values()):
            raise ValueError("proposer probabilities must be positive")
        if not math.isclose(math.fsum(q.values()), 1.0, rel_tol=1e-9):
            raise ValueError(f"proposer probabilities must sum to 1, got {math.fsum(q.values())}")
        _check_costs(proposer_cost, approached_cost, delta)
        neighbors: dict[str, list[str]] = {agent: [] for agent in agents}
        for buyer, seller in network.links:
            neighbors[buyer].append(seller)
            neighbors[seller].append(buyer)
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "v", MappingProxyType(dict(v)))
        object.__setattr__(self, "c", MappingProxyType(dict(c)))
        object.__setattr__(self, "delta", MappingProxyType(dict(delta)))
        object.__setattr__(self, "q", MappingProxyType(dict(q)))
        object.__setattr__(self, "dropped_links", dropped_links)
        object.__setattr__(self, "erased_links", erased_links)
        object.__setattr__(self, "proposer_cost", proposer_cost)
        object.__setattr__(self, "approached_cost", approached_cost)
        frozen = {agent: tuple(sorted(ns)) for agent, ns in neighbors.items()}
        object.__setattr__(self, "_neighbors", MappingProxyType(frozen))

    @property
    def buyers(self) -> tuple[str, ...]:
        """The buyers, in network order."""
        return self.network.buyers

    @property
    def sellers(self) -> tuple[str, ...]:
        """The sellers, in network order."""
        return self.network.sellers

    @property
    def links(self) -> tuple[Link, ...]:
        """The (buyer, seller) links, in canonical order."""
        return self.network.links

    @property
    def agents(self) -> tuple[str, ...]:
        """All agents: the buyers, then the sellers."""
        return self.network.agents

    @property
    def n(self) -> int:
        """The number of agents."""
        return len(self.agents)

    def neighbors(self, agent: str) -> tuple[str, ...]:
        """Return the agents linked to ``agent``, in sorted order.

        Parameters
        ----------
        agent
            An agent of the market.

        Returns
        -------
        tuple of str
            The agents linked to it, sorted.
        """
        return self._neighbors[agent]

    def side(self, agent: str) -> Side:
        """Return whether ``agent`` is a buyer or a seller.

        Parameters
        ----------
        agent
            An agent of the market.

        Returns
        -------
        Side
            ``"buyer"`` or ``"seller"``.

        Raises
        ------
        KeyError
            If ``agent`` is not an agent of the market.
        """
        if agent in self.v:
            return "buyer"
        if agent in self.c:
            return "seller"
        raise KeyError(agent)

    def type_of(self, agent: str) -> float:
        """Return ``agent``'s type: a buyer's value or a seller's cost.

        Parameters
        ----------
        agent
            An agent of the market.

        Returns
        -------
        float
            Its value (a buyer) or cost (a seller).

        Raises
        ------
        KeyError
            If ``agent`` is not an agent of the market.
        """
        if agent in self.v:
            return self.v[agent]
        if agent in self.c:
            return self.c[agent]
        raise KeyError(agent)

    def link(self, i: str, j: str) -> Link:
        """Return the pair as a (buyer, seller) link, given in either order.

        Parameters
        ----------
        i
            One agent of the pair.
        j
            The other agent.

        Returns
        -------
        Link
            The pair as (buyer, seller).

        Raises
        ------
        ValueError
            If ``i`` and ``j`` are not one buyer and one seller.
        """
        if i in self.v and j in self.c:
            return (i, j)
        if j in self.v and i in self.c:
            return (j, i)
        raise ValueError(f"a link needs one buyer and one seller, got {i!r} and {j!r}")

    def surplus(self, i: str, j: str) -> float:
        """Return the surplus of a buyer and a seller, ``v_b - c_s``, in either order.

        Defined for every buyer-seller pair, linked or not.

        Parameters
        ----------
        i
            One agent of the pair.
        j
            The other agent.

        Returns
        -------
        float
            The buyer's value minus the seller's cost.

        Raises
        ------
        ValueError
            If ``i`` and ``j`` are not one buyer and one seller.
        """
        buyer, seller = self.link(i, j)
        return self.v[buyer] - self.c[seller]


def _check_keys(
    mapping: Mapping[str, float], expected: tuple[str, ...], quantity: str, role: str
) -> None:
    for agent in expected:
        if agent not in mapping:
            raise ValueError(f"{role} {agent!r} has no {quantity}")
    allowed = set(expected)
    for agent in mapping:
        if agent not in allowed:
            raise ValueError(f"{quantity} given for {agent!r}, which is not a {role}")


def _check_costs(proposer: float, approached: float, delta: Mapping[str, float]) -> None:
    for name, cost in (("proposer_cost", proposer), ("approached_cost", approached)):
        if not (math.isfinite(cost) and cost >= 0):
            raise ValueError(f"{name} must be finite and at least 0, got {cost}")
    if approached > 0 and proposer == 0:
        raise ValueError(
            f"proposer_cost must be positive when approached_cost is, got {approached}"
        )
    if approached > 0 and len(set(delta.values())) > 1:
        raise ValueError(
            "a positive approached_cost needs a common discount factor, got "
            f"{sorted(set(delta.values()))}"
        )
