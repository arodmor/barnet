"""Topologies: the shape families of networks.

Each topology is a component (``barnet.components``) registered in :data:`topologies`
and builds a :class:`~barnet.market.Network`. Two-sided families build a
:class:`~barnet.market.BipartiteNetwork`, with buyers and sellers; role-free families
(lattices, hypercubes, ...) build a plain network, which a buyer-seller market gives
sides through its sides rule (``barnet.sides``). Random topologies draw from the
generator they are given (the run's ``"topology"`` stream).
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Literal, Self, override

import numpy as np
from pydantic import Field, model_validator

from barnet.components import Component, Registry
from barnet.degrees import move_to_total, power_law
from barnet.market import BipartiteNetwork, Link, Network, Side


@dataclass(frozen=True)
class CountedNetwork:
    """A network as a topology drew it, with the number of drawn pairs it erased.

    An erased configuration model pairs link ends at random and drops the pairs that
    join an agent to itself or repeat a pair; ``erased`` counts them. It describes how
    the network was drawn, not the network, so it lives here and not on
    :class:`~barnet.market.Network`.

    Parameters
    ----------
    network
        The network built.
    erased
        The drawn pairs that were dropped; 0 for a topology that never erases.

    Raises
    ------
    ValueError
        If ``erased`` is negative.
    """

    network: Network
    erased: int = 0

    def __post_init__(self) -> None:
        """Check that the erased count is not negative."""
        if self.erased < 0:
            raise ValueError(f"the erased count must not be negative, got {self.erased}")


class Topology(Component):
    """Base of every topology.

    A topology implements :meth:`build`. One that drops drawn pairs (the erased
    configuration models) also overrides :meth:`build_counted` to report how many; the
    market is built through :meth:`build_counted`.
    """

    @abstractmethod
    def build(self, rng: np.random.Generator) -> Network:
        """Build a network, drawing any randomness from ``rng``.

        Parameters
        ----------
        rng
            The run's ``"topology"`` stream; a deterministic topology ignores it.

        Returns
        -------
        Network
            The agents and their links; a two-sided family returns a
            :class:`~barnet.market.BipartiteNetwork`.
        """

    def build_counted(self, rng: np.random.Generator) -> CountedNetwork:
        """Build a network and count the drawn pairs erased on the way.

        By default the network of :meth:`build`, with nothing erased.

        Parameters
        ----------
        rng
            The run's ``"topology"`` stream.

        Returns
        -------
        CountedNetwork
            The network and the number of drawn pairs dropped.
        """
        return CountedNetwork(self.build(rng))


topologies: Registry[Topology] = Registry(Topology)


@topologies.register
class ExplicitTopology(Topology):
    """A network given link by link: the route for networks from papers or files.

    Parameters
    ----------
    kind
        The component's registered name, ``"explicit"``.
    buyers
        The buyers' ids.
    sellers
        The sellers' ids.
    links
        The (buyer, seller) pairs that can trade.
    """

    kind: Literal["explicit"] = "explicit"
    buyers: tuple[str, ...]
    sellers: tuple[str, ...]
    links: tuple[Link, ...]

    @model_validator(mode="after")
    def _check_network(self) -> Self:
        BipartiteNetwork(self.buyers, self.sellers, self.links)
        return self

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return BipartiteNetwork(self.buyers, self.sellers, self.links)


def agent_names(prefix: str, count: int) -> tuple[str, ...]:
    """Return the agent ids ``<prefix>0``, ..., ``<prefix><count - 1>``."""
    return tuple(f"{prefix}{i}" for i in range(count))


@topologies.register
class PathTopology(Topology):
    """A path of ``n`` agents b0, s0, b1, s1, ..., alternating buyer and seller.

    Link ``k`` joins positions ``k`` and ``k + 1``: buyer ``(k + 1) // 2`` and seller
    ``k // 2``.

    Parameters
    ----------
    kind
        The component's registered name, ``"path"``.
    n
        The number of agents on the path, at least 2.
    """

    kind: Literal["path"] = "path"
    n: int = Field(ge=2)

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers = agent_names("b", (self.n + 1) // 2)
        sellers = agent_names("s", self.n // 2)
        links = tuple((buyers[(k + 1) // 2], sellers[k // 2]) for k in range(self.n - 1))
        return BipartiteNetwork(buyers, sellers, links)


@topologies.register
class StarTopology(Topology):
    """One agent (the center) linked to ``leaves`` agents of the other side.

    Parameters
    ----------
    kind
        The component's registered name, ``"star"``.
    center
        The center's side, ``"buyer"`` or ``"seller"``.
    leaves
        The number of agents linked to the center, at least 1.
    """

    kind: Literal["star"] = "star"
    center: Side
    leaves: int = Field(ge=1)

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        if self.center == "buyer":
            buyers, sellers = ("b0",), agent_names("s", self.leaves)
            links = tuple(("b0", s) for s in sellers)
        else:
            buyers, sellers = agent_names("b", self.leaves), ("s0",)
            links = tuple((b, "s0") for b in buyers)
        return BipartiteNetwork(buyers, sellers, links)


@topologies.register
class CompleteBipartiteTopology(Topology):
    """Every one of ``n_b`` buyers linked to every one of ``n_s`` sellers.

    Parameters
    ----------
    kind
        The component's registered name, ``"complete_bipartite"``.
    n_b
        The number of buyers, at least 1.
    n_s
        The number of sellers, at least 1.
    """

    kind: Literal["complete_bipartite"] = "complete_bipartite"
    n_b: int = Field(ge=1)
    n_s: int = Field(ge=1)

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers, sellers = agent_names("b", self.n_b), agent_names("s", self.n_s)
        return BipartiteNetwork(buyers, sellers, tuple((b, s) for b in buyers for s in sellers))


@topologies.register
class RandomBipartiteTopology(Topology):
    """``n_b`` buyers and ``n_s`` sellers, each pair linked with ``link_probability``.

    Links are independent across pairs.

    Agents may end up without links; they are simply dummies.

    Parameters
    ----------
    kind
        The component's registered name, ``"random_bipartite"``.
    n_b
        The number of buyers, at least 1.
    n_s
        The number of sellers, at least 1.
    link_probability
        The probability that a buyer-seller pair is linked, in [0, 1].
    """

    kind: Literal["random_bipartite"] = "random_bipartite"
    n_b: int = Field(ge=1)
    n_s: int = Field(ge=1)
    link_probability: float = Field(ge=0, le=1)

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers, sellers = agent_names("b", self.n_b), agent_names("s", self.n_s)
        linked = rng.random((self.n_b, self.n_s)) < self.link_probability
        rows, cols = np.nonzero(linked)
        links = tuple((buyers[i], sellers[j]) for i, j in zip(rows, cols, strict=True))
        return BipartiteNetwork(buyers, sellers, links)


@topologies.register
class ScaleFreeTopology(Topology):
    """A bipartite scale-free network: configuration model with power-law degrees.

    Buyers' degrees are drawn independently from P(d) proportional to d**-gamma on
    [min_degree, n_s], and sellers' degrees from the same law on [min_degree, n_b].
    To equalize the stub totals, randomly chosen sellers gain or lose a stub each until
    the sellers' total is as close to the buyers' as their degree bounds allow; only if a
    gap remains (few buyers, many sellers) do buyers' degrees move. Buyers' degrees are
    therefore an exact power-law draw whenever the sellers can absorb the difference.
    Stubs are paired uniformly at random, the bipartite configuration model of Newman,
    Strogatz and Watts (2001, Phys. Rev. E 64, 026118, §IV), and repeated links are
    collapsed, so realized degrees are only approximately power-law.

    Parameters
    ----------
    kind
        The component's registered name, ``"scale_free"``.
    n_b
        The number of buyers, at least 1.
    n_s
        The number of sellers, at least 1.
    gamma
        The power-law exponent of the degree distribution, greater than 1.
    min_degree
        The smallest degree drawn, at least 1.
    """

    kind: Literal["scale_free"] = "scale_free"
    n_b: int = Field(ge=1)
    n_s: int = Field(ge=1)
    gamma: float = Field(gt=1)
    min_degree: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_min_degree(self) -> Self:
        if self.min_degree > min(self.n_b, self.n_s):
            raise ValueError("min_degree must not exceed the size of either side")
        return self

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyer_degrees = power_law(rng, self.n_b, self.gamma, self.min_degree, self.n_s)
        seller_degrees = power_law(rng, self.n_s, self.gamma, self.min_degree, self.n_b)
        seller_total = int(
            np.clip(buyer_degrees.sum(), self.n_s * self.min_degree, self.n_s * self.n_b)
        )
        seller_degrees = move_to_total(
            rng, seller_degrees, seller_total, self.min_degree, self.n_b
        )
        buyer_degrees = move_to_total(rng, buyer_degrees, seller_total, self.min_degree, self.n_s)
        buyer_stubs = np.repeat(np.arange(self.n_b), buyer_degrees)
        seller_stubs = rng.permutation(np.repeat(np.arange(self.n_s), seller_degrees))
        pairs = sorted({(int(i), int(j)) for i, j in zip(buyer_stubs, seller_stubs, strict=True)})
        buyers, sellers = agent_names("b", self.n_b), agent_names("s", self.n_s)
        return BipartiteNetwork(buyers, sellers, tuple((buyers[i], sellers[j]) for i, j in pairs))


@topologies.register
class CycleTopology(Topology):
    """A ring of ``m`` buyers and ``m`` sellers: b_i links s_i and s_(i+1 mod m).

    Every agent has degree 2: the simplest regular network.

    Parameters
    ----------
    kind
        The component's registered name, ``"cycle"``.
    m
        The number of buyers, and of sellers, at least 2.
    """

    kind: Literal["cycle"] = "cycle"
    m: int = Field(ge=2)

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers, sellers = agent_names("b", self.m), agent_names("s", self.m)
        links = tuple(
            (buyers[i], sellers[(i + step) % self.m]) for i in range(self.m) for step in (0, 1)
        )
        return BipartiteNetwork(buyers, sellers, links)


#: Draws a random regular network may reject before giving up (repeated links).
REGULAR_ATTEMPTS = 10_000


@topologies.register
class RandomRegularTopology(Topology):
    """``m`` buyers and ``m`` sellers, every agent of degree exactly ``d``.

    The pairing (configuration) model: the m·d buyer stubs are paired with a uniformly
    random permutation of the m·d seller stubs, and a draw with a repeated link is
    rejected and redrawn. Every simple graph is produced by the same number of
    permutations, (d!)^(2m), so the result is uniform over simple d-regular bipartite
    graphs (Bollobás 1980, Eur. J. Combin. 1, 311-316, the pairing model). For d > m/2
    the complement, an (m - d)-regular graph drawn the same way, is drawn instead:
    complementing within the complete bipartite graph is a bijection between d- and
    (m - d)-regular graphs, so it is uniform too. A draw is simple with probability
    tending to exp(-(d - 1)^2 / 2) for fixed d (McKay 1984, "Asymptotics for 0-1 matrices
    with prescribed line sums", Enumeration and Design, 225-238), so the model suits
    small d.

    Parameters
    ----------
    kind
        The component's registered name, ``"random_regular"``.
    m
        The number of buyers, and of sellers, at least 1.
    d
        Every agent's degree, at least 1 and at most ``m``.

    Raises
    ------
    ValueError
        At build time, if no simple graph is drawn in ``REGULAR_ATTEMPTS`` attempts.
    """

    kind: Literal["random_regular"] = "random_regular"
    m: int = Field(ge=1)
    d: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_degree(self) -> Self:
        if self.d > self.m:
            raise ValueError("d must not exceed m")
        return self

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers, sellers = agent_names("b", self.m), agent_names("s", self.m)
        # Above m/2 draw the complement, which is uniform too and far likelier simple.
        degree = self.d if 2 * self.d <= self.m else self.m - self.d
        pairs = self._pairs(rng, degree, self.d)
        if degree != self.d:
            pairs = {(i, j) for i in range(self.m) for j in range(self.m)} - pairs
        links = tuple((buyers[i], sellers[j]) for i, j in sorted(pairs))
        return BipartiteNetwork(buyers, sellers, links)

    def _pairs(self, rng: np.random.Generator, degree: int, asked: int) -> set[tuple[int, int]]:
        stubs = np.repeat(np.arange(self.m), degree)
        for _ in range(REGULAR_ATTEMPTS):
            pairs = {(int(i), int(j)) for i, j in zip(stubs, rng.permutation(stubs), strict=True)}
            if len(pairs) == self.m * degree:
                return pairs
        raise ValueError(
            f"no simple {asked}-regular graph on {self.m} + {self.m} agents drawn in "
            f"{REGULAR_ATTEMPTS} attempts (drawing degree {degree})"
        )


#: The largest hypercube dimension: 2**16 agents.
MAX_HYPERCUBE_DIMENSION = 16


@topologies.register
class LatticeTopology(Topology):
    """A rectangular lattice (grid): agents at integer points, linked to their neighbors.

    Agent ``a<k>`` sits at the point whose coordinates are the digits of ``k`` in the
    mixed radix of ``dimensions``, last coordinate fastest (row-major): in a 3 x 4 grid,
    ``a5`` is at (1, 1). Two agents are linked if their points differ by 1 in one
    coordinate; with ``periodic``, also across the edges (a torus). A lattice is
    bipartite, by the parity of the coordinates' sum, unless it is periodic along a
    dimension of odd size.

    Parameters
    ----------
    kind
        The component's registered name, ``"lattice"``.
    dimensions
        The number of points along each dimension, each at least 2; one or more.
    periodic
        Whether opposite edges are linked (a torus); a periodic dimension needs at least
        3 points.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import LatticeTopology
    >>> grid = LatticeTopology(dimensions=(2, 3)).build(np.random.default_rng(0))
    >>> grid.n, len(grid.links)
    (6, 7)
    """

    kind: Literal["lattice"] = "lattice"
    dimensions: tuple[int, ...] = Field(min_length=1)
    periodic: bool = False

    @model_validator(mode="after")
    def _check_dimensions(self) -> Self:
        smallest = 3 if self.periodic else 2
        if any(size < smallest for size in self.dimensions):
            raise ValueError(f"every dimension needs at least {smallest} points")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        points = list(np.ndindex(*self.dimensions))
        index = {point: k for k, point in enumerate(points)}
        links: list[Link] = []
        for point in points:
            for axis, size in enumerate(self.dimensions):
                step = point[axis] + 1
                if step == size:
                    if not self.periodic:
                        continue
                    step = 0
                other = (*point[:axis], step, *point[axis + 1 :])
                links.append((f"a{index[point]}", f"a{index[other]}"))
        return Network(agent_names("a", len(points)), links)


@topologies.register
class HypercubeTopology(Topology):
    """The hypercube of dimension ``d``: 2**d agents, linked when their labels differ in one bit.

    Agent ``a<k>`` is labeled by the bits of ``k``. Every agent has degree ``d``; the
    hypercube is bipartite (by the parity of the label's bits), its diameter is ``d``
    and its spectral radius is ``d``.

    Parameters
    ----------
    kind
        The component's registered name, ``"hypercube"``.
    d
        The dimension, from 1 to ``MAX_HYPERCUBE_DIMENSION``.
    """

    kind: Literal["hypercube"] = "hypercube"
    d: int = Field(ge=1, le=MAX_HYPERCUBE_DIMENSION)

    @override
    def build(self, rng: np.random.Generator) -> Network:
        size = 2**self.d
        links = [
            (f"a{k}", f"a{k ^ (1 << bit)}")
            for k in range(size)
            for bit in range(self.d)
            if k < k ^ (1 << bit)
        ]
        return Network(agent_names("a", size), links)
