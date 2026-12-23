"""Two-colorings of networks: who is on which side of a bipartite network.

A network is bipartite when its agents can be split into two sides with every link
joining the two; :func:`two_coloring` finds such a split, or names an odd cycle, which
rules one out. The sides rules (``barnet.sides``) and the network measures
(``barnet.network_measures``) both use it.
"""

from collections import deque

from barnet.market import Network

#: The rules a non-bipartite network can be given, named in :class:`NotBipartiteError`.
OPT_IN_RULES = ("random", "max_cut", "by_measure", "double_cover")
#: The agents of an odd cycle that an error message shows.
SHOWN_CYCLE = 8


class NotBipartiteError(ValueError):
    """A network with an odd cycle was given to a market that needs two sides.

    Parameters
    ----------
    cycle
        The agents of an odd cycle of the network, in order around it.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        shown = ", ".join(cycle[:SHOWN_CYCLE]) + (", ..." if len(cycle) > SHOWN_CYCLE else "")
        rules = ", ".join(OPT_IN_RULES)
        super().__init__(
            f"the network is not bipartite: it has a cycle of odd length {len(cycle)} "
            f"({shown}), so a buyer-seller market, whose links each join a buyer and a "
            f"seller, cannot use it as built. Set the market's `sides` to a rule that "
            f"converts it ({rules}); see the how-to guide 'Convert a non-bipartite network'"
        )
        self.cycle = cycle


def two_coloring(network: Network) -> dict[str, int]:
    """Return a 2-coloring of a bipartite network: 0 for buyers, 1 for sellers.

    In each component, the agent that comes first in the network's order gets 0.

    Parameters
    ----------
    network
        The network.

    Returns
    -------
    dict of str to int
        Each agent's color.

    Raises
    ------
    NotBipartiteError
        If the network has an odd cycle; the error names one.

    Examples
    --------
    >>> from barnet import Network
    >>> from barnet.networks import two_coloring
    >>> two_coloring(Network(("a", "b", "c", "d"), (("a", "b"), ("b", "c"), ("c", "d"))))
    {'a': 0, 'b': 1, 'c': 0, 'd': 1}
    """
    color: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    for root in network.agents:
        if root in color:
            continue
        color[root], parent[root] = 0, None
        queue = deque([root])
        while queue:
            agent = queue.popleft()
            for neighbor in network.neighbors(agent):
                if neighbor not in color:
                    color[neighbor], parent[neighbor] = 1 - color[agent], agent
                    queue.append(neighbor)
                elif color[neighbor] == color[agent]:
                    raise NotBipartiteError(_odd_cycle(parent, agent, neighbor))
    return color


def _odd_cycle(parent: dict[str, str | None], i: str, j: str) -> tuple[str, ...]:
    """Return the cycle closed by link i-j, between two agents at the same BFS parity."""

    def path(agent: str) -> list[str]:
        nodes = [agent]
        while (up := parent[nodes[-1]]) is not None:
            nodes.append(up)
        return nodes

    from_i, from_j = path(i), path(j)
    on_j = set(from_j)
    meet = next(agent for agent in from_i if agent in on_j)
    down = from_j[: from_j.index(meet)]
    return tuple(from_i[: from_i.index(meet) + 1] + down[::-1])
