"""Sides rules: how a buyer-seller market gets its buyers and sellers from a network.

A topology builds a role-free :class:`~barnet.market.Network`; a buyer-seller market needs
a :class:`~barnet.market.BipartiteNetwork`, whose every link joins a buyer and a seller.
The market configuration's sides rule makes one from the other. Each sides rule is a
component (``barnet.components``) registered in :data:`sides_rules`; a random rule draws
from the run's ``"sides"`` stream.

The default, :class:`AsBuilt`, never changes a network: it uses the network's own
``buyer`` and ``seller`` groups, or 2-colors a bipartite network, and refuses a network
that is not bipartite. The other rules are opt-in, because they change the network that
is played.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Annotated, Literal, override

import numpy as np
from pydantic import Field

from barnet.bipartite import NotBipartiteError, two_coloring
from barnet.components import Component, Registry
from barnet.market import BipartiteNetwork, Network
from barnet.network_measures import AgentMeasure, agent_measures


@dataclass(frozen=True)
class Sides:
    """A sides rule's result: the two-sided network and how many links it dropped.

    Parameters
    ----------
    network
        The buyer-seller network.
    dropped
        The links of the built network that join two agents on the same side, dropped.
    """

    network: BipartiteNetwork
    dropped: int


class SidesRule(Component):
    """Base of every sides rule."""

    @abstractmethod
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        """Give ``network``'s agents sides, drawing any randomness from ``rng``.

        Parameters
        ----------
        network
            The network a topology built.
        rng
            The run's ``"sides"`` stream; a deterministic rule ignores it.

        Returns
        -------
        Sides
            The buyer-seller network and the number of links dropped.
        """


sides_rules: Registry[SidesRule] = Registry(SidesRule)


def _further_groups(network: Network) -> dict[str, tuple[str, ...]]:
    return {name: m for name, m in network.groups.items() if name not in ("buyer", "seller")}


def sides_from_colors(network: Network, color: dict[str, int]) -> Sides:
    """Return the buyer-seller network of a coloring: 0 buyers, 1 sellers.

    Links between two agents of the same color are dropped.

    Parameters
    ----------
    network
        The network.
    color
        Each agent's color.

    Returns
    -------
    Sides
        The two-sided network and the number of links dropped.
    """
    buyers = tuple(a for a in network.agents if color[a] == 0)
    sellers = tuple(a for a in network.agents if color[a] == 1)
    links = [(i, j) if color[i] == 0 else (j, i) for i, j in network.links if color[i] != color[j]]
    two_sided = BipartiteNetwork(buyers, sellers, links, _further_groups(network))
    return Sides(two_sided, len(network.links) - len(links))


@sides_rules.register
class AsBuilt(SidesRule):
    """Use the network as built: its own sides, or its 2-coloring; refuse odd cycles.

    A :class:`~barnet.market.BipartiteNetwork`, or a network with ``buyer`` and ``seller``
    groups, keeps its sides. Any other network must be bipartite: it is 2-colored, and
    in each of its components the agent first in the network's order is a buyer. Nothing
    is ever dropped.

    Parameters
    ----------
    kind
        The component's registered name, ``"as_built"``.

    Raises
    ------
    NotBipartiteError
        From :meth:`build`, if the network has an odd cycle.

    Examples
    --------
    A path of four agents alternates buyer, seller, buyer, seller:

    >>> import numpy as np
    >>> from barnet import Network
    >>> from barnet.sides import AsBuilt
    >>> path = Network(("a", "b", "c", "d"), (("a", "b"), ("b", "c"), ("c", "d")))
    >>> AsBuilt().build(path, np.random.default_rng(0)).network.buyers
    ('a', 'c')
    """

    kind: Literal["as_built"] = "as_built"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        if isinstance(network, BipartiteNetwork):
            return Sides(network, 0)
        groups = network.groups
        if "buyer" in groups and "seller" in groups:
            buyers = set(groups["buyer"])
            links = [(i, j) if i in buyers else (j, i) for i, j in network.links]
            two_sided = BipartiteNetwork(
                groups["buyer"], groups["seller"], links, _further_groups(network)
            )
            if two_sided.n != network.n:
                raise ValueError("the buyer and seller groups must cover every agent")
            return Sides(two_sided, 0)
        return sides_from_colors(network, two_coloring(network))


@sides_rules.register
class RandomSides(SidesRule):
    """Make each agent a buyer with probability ``buyer_share``, independently.

    Links between two buyers or two sellers are dropped.

    Parameters
    ----------
    kind
        The component's registered name, ``"random"``.
    buyer_share
        The probability that an agent is a buyer, strictly between 0 and 1.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import Network
    >>> from barnet.networks import RandomSides
    >>> triangle = Network(("a", "b", "c"), (("a", "b"), ("b", "c"), ("a", "c")))
    >>> sides = RandomSides().build(triangle, np.random.default_rng(1))
    >>> len(sides.network.links) + sides.dropped
    3
    """

    kind: Literal["random"] = "random"
    buyer_share: float = Field(default=0.5, gt=0, lt=1)

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        draws = rng.random(network.n)
        color = {a: int(u >= self.buyer_share) for a, u in zip(network.agents, draws, strict=True)}
        return sides_from_colors(network, color)


@sides_rules.register
class MaxCut(SidesRule):
    """Choose sides that keep many links: a local search for a maximum cut.

    A bipartite network is 2-colored, which keeps every link. Any other network starts
    from a random coloring (each agent a buyer or a seller with probability 1/2, drawn
    as ``rng.integers(0, 2, n)``); then, in sweeps over the agents in network order, an
    agent with more neighbors on its own side than on the other changes side, until no
    agent does. Each change keeps strictly more links, so the search ends, at a coloring
    no single change improves. That is a local optimum, not always a maximum cut: the
    rule is approximate. It keeps at least half of every agent's links, so at least half
    of all links.

    Parameters
    ----------
    kind
        The component's registered name, ``"max_cut"``.

    Examples
    --------
    A triangle loses one link, whatever the start:

    >>> import numpy as np
    >>> from barnet import Network
    >>> from barnet.networks import MaxCut
    >>> triangle = Network(("a", "b", "c"), (("a", "b"), ("b", "c"), ("a", "c")))
    >>> MaxCut().build(triangle, np.random.default_rng(0)).dropped
    1
    """

    kind: Literal["max_cut"] = "max_cut"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        try:
            color = two_coloring(network)
        except NotBipartiteError:
            color = _local_max_cut(network, rng)
        return sides_from_colors(network, color)


def _local_max_cut(network: Network, rng: np.random.Generator) -> dict[str, int]:
    """Return a coloring no single change of side improves, from a random start."""
    start = rng.integers(0, 2, size=network.n)
    color = {a: int(c) for a, c in zip(network.agents, start, strict=True)}
    changed = True
    while changed:
        changed = False
        for agent in network.agents:
            neighbors = network.neighbors(agent)
            same = sum(color[j] == color[agent] for j in neighbors)
            if 2 * same > len(neighbors):
                color[agent] = 1 - color[agent]
                changed = True
    return color


@sides_rules.register
class ByMeasure(SidesRule):
    """Choose sides by an agent-level measure: the highest-ranked agents are sellers.

    The agents are ranked by ``measure``, highest first, with ties in an order drawn
    from the stream. The number of sellers is ``seller_share`` times the number of
    agents, rounded to the nearest whole number (halves up). With ``high = "seller"``
    the first agents in the ranking are the sellers; with ``high = "buyer"`` the last
    ones are, so the highest-ranked agents are buyers. Links within a side are dropped.

    Parameters
    ----------
    kind
        The component's registered name, ``"by_measure"``.
    measure
        The agent-level measure that ranks the agents (``barnet.networks``).
    seller_share
        The share of agents that are sellers, strictly between 0 and 1.
    high
        The side of the highest-ranked agents: ``"seller"`` (the default) or ``"buyer"``.

    Raises
    ------
    ValueError
        From :meth:`build`, if the measure is undefined for some agent.

    Examples
    --------
    The center of a star is its one seller:

    >>> import numpy as np
    >>> from barnet import Network
    >>> from barnet.networks import AgentDegree, ByMeasure
    >>> star = Network(("x", "a", "b", "c"), (("x", "a"), ("x", "b"), ("x", "c")))
    >>> rule = ByMeasure(measure=AgentDegree(), seller_share=0.25)
    >>> rule.build(star, np.random.default_rng(0)).network.sellers
    ('x',)
    """

    kind: Literal["by_measure"] = "by_measure"
    measure: Annotated[AgentMeasure, agent_measures]
    seller_share: float = Field(default=0.5, gt=0, lt=1)
    high: Literal["seller", "buyer"] = "seller"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        values = self.measure.values(network)
        ranked_values: dict[str, float] = {}
        for agent in network.agents:
            value = values[agent]
            if value is None:
                raise ValueError(
                    f"the measure {self.measure.column()!r} is undefined for agent {agent!r}, "
                    "so it cannot rank the agents for the by_measure sides rule"
                )
            ranked_values[agent] = float(value)
        shuffled: list[str] = [network.agents[int(k)] for k in rng.permutation(network.n)]
        ranked = sorted(shuffled, key=lambda agent: -ranked_values[agent])
        n_sellers = int(self.seller_share * network.n + 0.5)
        sellers = ranked[:n_sellers] if self.high == "seller" else ranked[network.n - n_sellers :]
        seller_set = set(sellers)
        color = {a: int(a in seller_set) for a in network.agents}
        return sides_from_colors(network, color)


@sides_rules.register
class DoubleCover(SidesRule):
    """Make every agent both a buyer and a seller: the bipartite double cover.

    Agent ``i`` becomes the buyer ``i.b`` and the seller ``i.s``, and each link i-j
    becomes the two links i.b-j.s and j.b-i.s. No link is dropped: every link is played
    twice, once in each direction of trade. The cover's adjacency spectrum is the
    network's together with its negatives, so its spectral radius is the network's. A
    network that is already bipartite gets two disconnected copies of itself, one for
    each way of giving its two sides the roles: use ``as_built`` for it instead. A
    further group of the network holds both copies of each of its agents; ``buyer`` and
    ``seller`` groups are not kept.

    Parameters
    ----------
    kind
        The component's registered name, ``"double_cover"``.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import Network
    >>> from barnet.networks import DoubleCover
    >>> pair = Network(("a", "b"), (("a", "b"),))
    >>> DoubleCover().build(pair, np.random.default_rng(0)).network.links
    (('a.b', 'b.s'), ('b.b', 'a.s'))
    """

    kind: Literal["double_cover"] = "double_cover"

    @override
    def build(self, network: Network, rng: np.random.Generator) -> Sides:
        buyers = tuple(f"{a}.b" for a in network.agents)
        sellers = tuple(f"{a}.s" for a in network.agents)
        links = [(f"{i}.b", f"{j}.s") for i, j in network.links]
        links += [(f"{j}.b", f"{i}.s") for i, j in network.links]
        groups = {
            name: tuple(f"{a}.{side}" for a in members for side in ("b", "s"))
            for name, members in _further_groups(network).items()
        }
        return Sides(BipartiteNetwork(buyers, sellers, links, groups), 0)
