"""General network families: the standard role-free families of graph theory.

Each family is a topology (``barnet.topologies``) that builds a role-free
:class:`~barnet.market.Network` on the agents ``a0``, ..., ``a<n-1>``. A buyer-seller
market gives it sides through its sides rule (``MarketConfig.sides``): a tree is
bipartite and becomes a market as built; the other families have odd cycles in general
and need an opt-in rule (``max_cut``, ``random``, ``by_measure`` or ``double_cover``).

Parameters are named as networkx names them where networkx has the family. The
generators are barnet's own, drawing only from the generator they are given (the run's
``"topology"`` stream), so a network depends on the seed and barnet's code, not on the
installed networkx.
"""

import heapq
from typing import Annotated, Literal, Self, override

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from barnet.degrees import DegreeLaw, SequenceDegrees, degree_bounds, draw_degrees
from barnet.market import Network
from barnet.topologies import CountedNetwork, Topology, topologies

#: The fewest agents whose random tree is drawn from a Prüfer sequence (of n - 2 >= 1 terms).
SMALLEST_PRUFER = 3

type Pairs = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]


def _agents(n: int) -> tuple[str, ...]:
    return tuple(f"a{k}" for k in range(n))


def _network(
    n: int,
    pairs: "list[tuple[int, int]] | Pairs",
    groups: dict[str, tuple[str, ...]] | None = None,
) -> Network:
    agents = _agents(n)
    if isinstance(pairs, tuple):
        rows, cols = pairs
        links = [(agents[int(i)], agents[int(j)]) for i, j in zip(rows, cols, strict=True)]
    else:
        links = [(agents[i], agents[j]) for i, j in pairs]
    return Network(agents, links, groups)


def _bernoulli_pairs(rng: np.random.Generator, probability: npt.NDArray[np.float64]) -> Pairs:
    """Link each pair i < j independently with probability ``probability[i, j]``."""
    rows, cols = np.triu_indices(probability.shape[0], k=1)
    keep = rng.random(rows.size) < probability[rows, cols]
    return rows[keep].astype(np.int64), cols[keep].astype(np.int64)


@topologies.register
class CompleteTopology(Topology):
    """The complete network on ``n`` agents: every pair is linked.

    Parameters
    ----------
    kind
        The component's registered name, ``"complete"``.
    n
        The number of agents, at least 2.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import CompleteTopology
    >>> len(CompleteTopology(n=4).build(np.random.default_rng(0)).links)
    6
    """

    kind: Literal["complete"] = "complete"
    n: int = Field(ge=2)

    @override
    def build(self, rng: np.random.Generator) -> Network:
        rows, cols = np.triu_indices(self.n, k=1)
        return _network(self.n, (rows.astype(np.int64), cols.astype(np.int64)))


@topologies.register
class ErdosRenyiTopology(Topology):
    """The Erdős-Rényi network G(n, π): each pair is linked with probability π.

    Parameters
    ----------
    kind
        The component's registered name, ``"erdos_renyi"``.
    n
        The number of agents, at least 1.
    link_probability
        The probability π of each link, in [0, 1].
    """

    kind: Literal["erdos_renyi"] = "erdos_renyi"
    n: int = Field(ge=1)
    link_probability: float = Field(ge=0, le=1)

    @override
    def build(self, rng: np.random.Generator) -> Network:
        probability = np.full((self.n, self.n), self.link_probability)
        return _network(self.n, _bernoulli_pairs(rng, probability))


@topologies.register
class WattsStrogatzTopology(Topology):
    """The Watts-Strogatz small world: a ring lattice with rewired links.

    The agents sit on a ring, each linked to the d / 2 nearest on either side. Then, for
    j = 1, ..., d / 2 and each agent u in order, the link from u to the agent j places
    after it is rewired with probability ``rewiring_probability``: its far end moves to
    an agent drawn uniformly among those not u and not already linked to u (an agent
    linked to every other is skipped). Rewiring keeps the number of links, n d / 2. With
    no rewiring the network is the ring lattice; with ``rewiring_probability = 1`` it is
    close to a random network.

    Parameters
    ----------
    kind
        The component's registered name, ``"watts_strogatz"``.
    n
        The number of agents, at least 3.
    d
        Each agent's degree in the ring lattice: even, at least 2 and less than ``n``
        (networkx's ``k``).
    rewiring_probability
        The probability of rewiring each link, in [0, 1].

    Raises
    ------
    ValueError
        If ``d`` is odd or not less than ``n``.
    """

    kind: Literal["watts_strogatz"] = "watts_strogatz"
    n: int = Field(ge=3)
    d: int = Field(ge=2)
    rewiring_probability: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _check_k(self) -> Self:
        if self.d % 2:
            raise ValueError("d must be even: d / 2 neighbors on each side of the ring")
        if self.d >= self.n:
            raise ValueError("d must be less than n")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        n, half = self.n, self.d // 2
        neighbors: list[set[int]] = [set() for _ in range(n)]
        for u in range(n):
            for j in range(1, half + 1):
                v = (u + j) % n
                neighbors[u].add(v)
                neighbors[v].add(u)
        for j in range(1, half + 1):
            for u in range(n):
                if rng.random() >= self.rewiring_probability or len(neighbors[u]) >= n - 1:
                    continue
                v = (u + j) % n
                w = int(rng.integers(n))
                while w == u or w in neighbors[u]:
                    w = int(rng.integers(n))
                neighbors[u].discard(v)
                neighbors[v].discard(u)
                neighbors[u].add(w)
                neighbors[w].add(u)
        pairs = [(u, v) for u in range(n) for v in sorted(neighbors[u]) if u < v]
        return _network(n, pairs)


@topologies.register
class BarabasiAlbertTopology(Topology):
    """The Barabási-Albert network: growth with preferential attachment.

    Write a for ``attachments``. It starts from a star on a + 1 agents (center ``a0``).
    Each later agent links to a distinct earlier agents, drawn with probability
    proportional to their degree: a (n - a) links in all. Every agent added after the
    star has degree at least a; the star's leaves start at degree 1.

    Parameters
    ----------
    kind
        The component's registered name, ``"barabasi_albert"``.
    n
        The number of agents, at least 2.
    attachments
        The links each new agent makes: at least 1, less than ``n``.

    Raises
    ------
    ValueError
        If ``attachments`` is not less than ``n``.
    """

    kind: Literal["barabasi_albert"] = "barabasi_albert"
    n: int = Field(ge=2)
    attachments: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_m(self) -> Self:
        if self.attachments >= self.n:
            raise ValueError("attachments must be less than n")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        m = self.attachments
        pairs = [(0, leaf) for leaf in range(1, m + 1)]
        # Each agent appears once per link end: drawing from it is drawing by degree.
        ends = [0] * m + list(range(1, m + 1))
        for source in range(m + 1, self.n):
            targets: set[int] = set()
            while len(targets) < m:
                targets.add(ends[int(rng.integers(len(ends)))])
            chosen = sorted(targets)
            pairs += [(t, source) for t in chosen]
            ends += chosen + [source] * m
        return _network(self.n, pairs)


@topologies.register
class ConfigurationTopology(Topology):
    """The erased configuration model: a random network with given degrees.

    Each agent gets as many link ends as its degree; the ends are paired uniformly at
    random. Pairs that join an agent to itself, and repeats of a pair, are dropped (the
    "erased" model), so realized degrees can fall short of the drawn ones; the
    ``degrees`` network measure shows the realized ones, and the ``network`` metric's
    ``network.erased_link_share`` the share of drawn pairs dropped. With a degree law
    of finite variance, the expected number dropped is about a constant,
    ⟨k(k-1)⟩ / (2⟨k⟩) self-pairs plus (⟨k(k-1)⟩ / ⟨k⟩)² / 4 repeats (Newman, *Networks*,
    2018), so its share of the links falls like 1 / n; with a power law of
    exponent below 3 it does not, and erasure trims the largest degrees.

    Parameters
    ----------
    kind
        The component's registered name, ``"configuration"``.
    degrees
        The degree law: a given sequence (``{"law": "sequence", "values": [...]}``), or
        drawn degrees (``{"law": "poisson", "n": ..., "mean": ...}`` or
        ``{"law": "power_law", "n": ..., "gamma": ..., "min_degree": ...}``). No degree
        exceeds n - 1; a drawn sum that is odd is made even by moving one agent's degree
        by one.

    Raises
    ------
    ValueError
        If a degree exceeds n - 1, a sequence's sum is odd, or the power law's bounds
        are inconsistent.
    """

    kind: Literal["configuration"] = "configuration"
    degrees: DegreeLaw

    @model_validator(mode="after")
    def _check_degrees(self) -> Self:
        degree_bounds(self.degrees, self.degrees.n - 1)
        if isinstance(self.degrees, SequenceDegrees) and sum(self.degrees.values) % 2:
            raise ValueError("the degrees must have an even sum: each link has two ends")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        return self.build_counted(rng).network

    @override
    def build_counted(self, rng: np.random.Generator) -> CountedNetwork:
        largest = self.degrees.n - 1
        degrees = draw_degrees(self.degrees, rng, largest)
        if int(degrees.sum()) % 2:
            # Drawn degrees only (a sequence's sum is even): one agent, drawn uniformly,
            # gets one more link end, or one fewer if it is at the largest degree.
            agent = int(rng.integers(degrees.size))
            degrees[agent] += 1 if degrees[agent] < largest else -1
        ends = rng.permutation(np.repeat(np.arange(degrees.size), degrees))
        pairs = {
            (min(int(i), int(j)), max(int(i), int(j)))
            for i, j in zip(ends[0::2], ends[1::2], strict=True)
            if i != j
        }
        drawn = ends.size // 2
        return CountedNetwork(_network(degrees.size, sorted(pairs)), drawn - len(pairs))


@topologies.register
class StochasticBlockTopology(Topology):
    """The stochastic block model: blocks of agents, linked with block-pair probabilities.

    The agents are numbered block by block; agents i and j in blocks r and s are linked
    with probability ``p[r][s]``, independently. Each block is a group of the network,
    ``block0``, ``block1``, ...

    Parameters
    ----------
    kind
        The component's registered name, ``"stochastic_block"``.
    sizes
        The number of agents in each block, each at least 1.
    link_probabilities
        The link probabilities between blocks: a symmetric matrix, one row per block,
        with entries in [0, 1].

    Raises
    ------
    ValueError
        If ``link_probabilities`` is not square of the blocks' size, not symmetric, or
        out of [0, 1].
    """

    kind: Literal["stochastic_block"] = "stochastic_block"
    sizes: tuple[Annotated[int, Field(ge=1)], ...] = Field(min_length=1)
    link_probabilities: tuple[tuple[float, ...], ...]

    @model_validator(mode="after")
    def _check_p(self) -> Self:
        blocks = len(self.sizes)
        matrix = self.link_probabilities
        if len(matrix) != blocks or any(len(row) != blocks for row in matrix):
            raise ValueError(
                "link_probabilities must have one row per block and one entry per block in "
                "each row"
            )
        if any(not 0 <= q <= 1 for row in matrix for q in row):
            raise ValueError("the entries of link_probabilities must be between 0 and 1")
        if any(matrix[r][s] != matrix[s][r] for r in range(blocks) for s in range(r)):
            raise ValueError(
                "link_probabilities must be symmetric: the probability of a link has no direction"
            )
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        block = np.repeat(np.arange(len(self.sizes)), self.sizes)
        probability = np.array(self.link_probabilities, dtype=np.float64)[np.ix_(block, block)]
        n = int(block.size)
        agents = _agents(n)
        groups = {
            f"block{r}": tuple(agents[k] for k in np.flatnonzero(block == r))
            for r in range(len(self.sizes))
        }
        return _network(n, _bernoulli_pairs(rng, probability), groups)


def within(
    difference: npt.NDArray[np.float64], radius: float, periodic: bool
) -> npt.NDArray[np.bool_]:
    """Return whether each difference of points in the unit cube is at most ``radius`` long.

    ``difference`` holds coordinate differences on its last axis. With ``periodic``, each
    coordinate wraps around (the cube is a torus).
    """
    gap = np.abs(difference)
    if periodic:
        gap = np.minimum(gap, 1 - gap)
    return (gap**2).sum(axis=-1) <= radius**2


@topologies.register
class RandomGeometricTopology(Topology):
    """The random geometric network: agents in the unit cube, linked within a radius.

    The agents are placed uniformly in [0, 1]^d, and two are linked when their
    Euclidean distance is at most ``connection_radius``. With ``periodic``, distances
    wrap around each side (the cube is a torus), so there are no edge effects.

    Parameters
    ----------
    kind
        The component's registered name, ``"random_geometric"``.
    n
        The number of agents, at least 1.
    connection_radius
        The linking distance, greater than 0.
    d
        The dimension of the cube, at least 1.
    periodic
        Whether distances wrap around each side (a torus), as in a periodic lattice.
    """

    kind: Literal["random_geometric"] = "random_geometric"
    n: int = Field(ge=1)
    connection_radius: float = Field(gt=0)
    d: int = Field(default=2, ge=1)
    periodic: bool = False

    @override
    def build(self, rng: np.random.Generator) -> Network:
        position = rng.random((self.n, self.d))
        rows, cols = np.triu_indices(self.n, k=1)
        keep = within(position[rows] - position[cols], self.connection_radius, self.periodic)
        return _network(self.n, (rows[keep].astype(np.int64), cols[keep].astype(np.int64)))


@topologies.register
class TreeTopology(Topology):
    """A tree: balanced (branching and height) or uniformly random on ``n`` agents.

    The balanced tree has root ``a0``; agent ``a<k>``'s children are ``a<b k + 1>``, ...,
    ``a<b k + b>`` for branching b, down to the given height (networkx's
    ``balanced_tree``). The random tree is drawn uniformly among the n^(n - 2) labeled
    trees on n agents (Cayley), by decoding a uniform Prüfer sequence. Trees are
    bipartite, so they become buyer-seller markets as built.

    Parameters
    ----------
    kind
        The component's registered name, ``"tree"``.
    n
        For a random tree: the number of agents, at least 1.
    branching
        For a balanced tree: each inner agent's number of children, at least 1.
    height
        For a balanced tree: the number of levels below the root, at least 0.

    Raises
    ------
    ValueError
        Unless exactly one form is given: ``n``, or ``branching`` and ``height``.
    """

    kind: Literal["tree"] = "tree"
    n: int | None = Field(default=None, ge=1)
    branching: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_form(self) -> Self:
        balanced = self.branching is not None and self.height is not None
        partial = (self.branching is None) != (self.height is None)
        if partial or balanced == (self.n is not None):
            raise ValueError("give either n, or branching and height")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        if self.n is not None:
            return _network(self.n, _prufer_tree(rng, self.n))
        # The validator guarantees branching and height when n is missing.
        b, height = self.branching or 1, self.height or 0
        n = sum(b**level for level in range(height + 1))
        children = [(k, b * k + c) for k in range(n) for c in range(1, b + 1)]
        return _network(n, [(k, child) for k, child in children if child < n])


def _prufer_tree(rng: np.random.Generator, n: int) -> list[tuple[int, int]]:
    """Return the links of a uniformly random labeled tree on n agents."""
    if n < SMALLEST_PRUFER:
        return [(0, 1)][: n - 1]  # one agent: no link; two agents: one
    sequence = [int(x) for x in rng.integers(n, size=n - 2)]
    remaining = [1] * n
    for agent in sequence:
        remaining[agent] += 1
    leaves = [agent for agent in range(n) if remaining[agent] == 1]
    heapq.heapify(leaves)
    pairs: list[tuple[int, int]] = []
    for agent in sequence:
        leaf = heapq.heappop(leaves)
        pairs.append((min(leaf, agent), max(leaf, agent)))
        remaining[agent] -= 1
        if remaining[agent] == 1:
            heapq.heappush(leaves, agent)
    last, first = heapq.heappop(leaves), heapq.heappop(leaves)
    pairs.append((min(last, first), max(last, first)))
    return pairs
