"""Two-sided network families: every link joins a buyer and a seller.

Each family builds a :class:`~barnet.market.BipartiteNetwork` with buyers ``b0``, ... and
sellers ``s0``, ..., so its parameters describe the market that is played: a buyer-seller
market uses it as built, dropping nothing. They are the two-sided counterparts of the
general families (``barnet.families``): a small world, a configuration model, a block
model and a geometric network.
"""

from typing import Annotated, Literal, Self, override

import numpy as np
from pydantic import Field, model_validator

from barnet.degrees import (
    DegreeLaw,
    SequenceDegrees,
    degree_bounds,
    draw_degrees,
    move_to_total,
)
from barnet.families import within
from barnet.market import BipartiteNetwork
from barnet.topologies import CountedNetwork, Topology, agent_names, topologies


def _two_sided(
    n_b: int,
    n_s: int,
    pairs: list[tuple[int, int]],
    groups: dict[str, tuple[str, ...]] | None = None,
) -> BipartiteNetwork:
    buyers, sellers = agent_names("b", n_b), agent_names("s", n_s)
    links = [(buyers[i], sellers[j]) for i, j in pairs]
    return BipartiteNetwork(buyers, sellers, links, groups)


@topologies.register
class BipartiteSmallWorldTopology(Topology):
    """A two-sided small world: a buyer-seller ring lattice with rewired links.

    There are ``m`` buyers and ``m`` sellers; buyer ``b<i>`` links sellers ``s<i>``, ...,
    ``s<i + d - 1>`` (indices mod m). Then, for each offset t = 0, ..., d - 1 and each
    buyer i in order, the link from ``b<i>`` to ``s<i + t>`` is rewired with probability
    ``rewiring_probability``: its seller end moves to a seller drawn uniformly among
    those ``b<i>`` is not linked to (a buyer linked to every seller is skipped). Every
    buyer keeps degree d. With no rewiring the network is the ring lattice, and with
    d = 1 also a perfect matching.

    Parameters
    ----------
    kind
        The component's registered name, ``"bipartite_small_world"``.
    m
        The number of buyers, and of sellers, at least 1.
    d
        Each buyer's number of sellers: at least 1 and at most ``m``.
    rewiring_probability
        The probability of rewiring each link, in [0, 1].

    Raises
    ------
    ValueError
        If ``d`` exceeds ``m``.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import BipartiteSmallWorldTopology
    >>> lattice = BipartiteSmallWorldTopology(m=3, d=2, rewiring_probability=0.0)
    >>> ring = lattice.build(np.random.default_rng(0))
    >>> ring.neighbors("b2")
    ('s0', 's2')
    """

    kind: Literal["bipartite_small_world"] = "bipartite_small_world"
    m: int = Field(ge=1)
    d: int = Field(ge=1)
    rewiring_probability: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _check_d(self) -> Self:
        if self.d > self.m:
            raise ValueError("d must be at most m, the number of sellers")
        return self

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        m = self.m
        sellers = [{(i + t) % m for t in range(self.d)} for i in range(m)]
        for t in range(self.d):
            for i in range(m):
                if rng.random() >= self.rewiring_probability or len(sellers[i]) == m:
                    continue
                free = [j for j in range(m) if j not in sellers[i]]
                sellers[i].remove((i + t) % m)
                sellers[i].add(free[int(rng.integers(len(free)))])
        return _two_sided(m, m, [(i, j) for i in range(m) for j in sorted(sellers[i])])


@topologies.register
class BipartiteConfigurationTopology(Topology):
    """The erased two-sided configuration model: a random buyer-seller network with given degrees.

    Each buyer and each seller gets as many link ends as its degree, and buyer ends are
    paired with seller ends uniformly at random; repeats of a pair are dropped (the
    "erased" model), so realized degrees can fall short of the drawn ones, by the same
    total on both sides; the ``degrees`` network measure shows the realized ones, and the
    ``network`` metric's ``network.erased_link_share`` the share of drawn pairs dropped.
    With degree laws of finite variance, about
    ⟨k_b(k_b-1)⟩⟨k_s(k_s-1)⟩ / (2⟨k_b⟩⟨k_s⟩) repeats are dropped whatever the size: with
    Poisson degrees of mean 3 on both sides, about 4.5 (4.27 at 15 agents per side, 9%
    of the drawn pairs, a mean over 20,000 draws with standard error 0.015; 0.15% of
    them at 1,000 per side). With a power law of exponent below 3 the
    share does not fall with size (about 6% at exponent 2.5 and 1,000 per side), and
    erasure trims the largest degrees. Given sequences lose sum(sequence) minus the
    realized ``links``. The two sides need equal totals: two sequences must have them;
    otherwise the drawn side or sides are moved to a common total, a degree at a time,
    within their bounds (a given sequence is never changed).

    Parameters
    ----------
    kind
        The component's registered name, ``"bipartite_configuration"``.
    buyer_degrees
        The buyers' degree law (``barnet.networks``: a sequence, Poisson or power law);
        its size is the number of buyers, and no degree exceeds the number of sellers.
    seller_degrees
        The sellers' degree law, likewise.

    Raises
    ------
    ValueError
        If a degree cannot fit (more than the other side's agents), two sequences have
        different totals, or a sequence's total is out of the other side's reach.
    """

    kind: Literal["bipartite_configuration"] = "bipartite_configuration"
    buyer_degrees: DegreeLaw
    seller_degrees: DegreeLaw

    @model_validator(mode="after")
    def _check_degrees(self) -> Self:
        buyer, seller = self.buyer_degrees, self.seller_degrees
        low_b, high_b = degree_bounds(buyer, seller.n)
        low_s, high_s = degree_bounds(seller, buyer.n)
        reach_b, reach_s = (
            (buyer.n * low_b, buyer.n * high_b),
            (seller.n * low_s, seller.n * high_s),
        )
        if isinstance(buyer, SequenceDegrees) and isinstance(seller, SequenceDegrees):
            if sum(buyer.values) != sum(seller.values):
                raise ValueError("the buyer and seller degree sequences must have equal totals")
        elif isinstance(buyer, SequenceDegrees):
            if not reach_s[0] <= sum(buyer.values) <= reach_s[1]:
                raise ValueError("the seller degrees cannot reach the buyer sequence's total")
        elif isinstance(seller, SequenceDegrees):
            if not reach_b[0] <= sum(seller.values) <= reach_b[1]:
                raise ValueError("the buyer degrees cannot reach the seller sequence's total")
        elif max(reach_b[0], reach_s[0]) > min(reach_b[1], reach_s[1]):
            raise ValueError("the buyer and seller degree bounds admit no common total")
        return self

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        return self._draw(rng)[0]

    @override
    def build_counted(self, rng: np.random.Generator) -> CountedNetwork:
        network, erased = self._draw(rng)
        return CountedNetwork(network, erased)

    def _draw(self, rng: np.random.Generator) -> tuple[BipartiteNetwork, int]:
        """Draw the network and count the repeated pairs dropped."""
        buyer, seller = self.buyer_degrees, self.seller_degrees
        n_b, n_s = buyer.n, seller.n
        low_b, high_b = degree_bounds(buyer, n_s)
        low_s, high_s = degree_bounds(seller, n_b)
        b = draw_degrees(buyer, rng, n_s)
        s = draw_degrees(seller, rng, n_b)
        if isinstance(buyer, SequenceDegrees):
            total = int(b.sum())
        elif isinstance(seller, SequenceDegrees):
            total = int(s.sum())
        else:
            low, high = max(n_b * low_b, n_s * low_s), min(n_b * high_b, n_s * high_s)
            total = int(np.clip(b.sum(), low, high))
        if not isinstance(buyer, SequenceDegrees):
            b = move_to_total(rng, b, total, low_b, high_b)
        if not isinstance(seller, SequenceDegrees):
            s = move_to_total(rng, s, total, low_s, high_s)
        buyer_ends = np.repeat(np.arange(n_b), b)
        seller_ends = rng.permutation(np.repeat(np.arange(n_s), s))
        pairs = sorted({(int(i), int(j)) for i, j in zip(buyer_ends, seller_ends, strict=True)})
        return _two_sided(n_b, n_s, pairs), buyer_ends.size - len(pairs)


@topologies.register
class BipartiteBlockTopology(Topology):
    """The two-sided block model: groups of buyers and of sellers, linked by group pair.

    Buyers and sellers are numbered group by group; a buyer of buyer group r and a seller
    of seller group c are linked with probability ``link_probabilities[r][c]``,
    independently. The groups
    are groups of the network: ``buyer_block0``, ... and ``seller_block0``, ...

    Parameters
    ----------
    kind
        The component's registered name, ``"bipartite_block"``.
    buyer_sizes
        The number of buyers in each buyer group, each at least 1.
    seller_sizes
        The number of sellers in each seller group, each at least 1.
    link_probabilities
        The link probabilities: one row per buyer group, one entry per seller group in
        each row, each in [0, 1].

    Raises
    ------
    ValueError
        If ``link_probabilities`` has the wrong shape or an entry out of [0, 1].
    """

    kind: Literal["bipartite_block"] = "bipartite_block"
    buyer_sizes: tuple[Annotated[int, Field(ge=1)], ...] = Field(min_length=1)
    seller_sizes: tuple[Annotated[int, Field(ge=1)], ...] = Field(min_length=1)
    link_probabilities: tuple[tuple[float, ...], ...]

    @model_validator(mode="after")
    def _check_p(self) -> Self:
        columns = len(self.seller_sizes)
        matrix = self.link_probabilities
        if len(matrix) != len(self.buyer_sizes) or any(len(row) != columns for row in matrix):
            raise ValueError(
                "link_probabilities must have one row per buyer group and one entry per "
                "seller group in each row"
            )
        if any(not 0 <= q <= 1 for row in matrix for q in row):
            raise ValueError("the entries of link_probabilities must be between 0 and 1")
        return self

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        group_b = np.repeat(np.arange(len(self.buyer_sizes)), self.buyer_sizes)
        group_s = np.repeat(np.arange(len(self.seller_sizes)), self.seller_sizes)
        probability = np.array(self.link_probabilities, dtype=np.float64)[np.ix_(group_b, group_s)]
        rows, cols = np.nonzero(rng.random(probability.shape) < probability)
        buyers, sellers = agent_names("b", group_b.size), agent_names("s", group_s.size)
        groups = {
            f"buyer_block{r}": tuple(buyers[k] for k in np.flatnonzero(group_b == r))
            for r in range(len(self.buyer_sizes))
        } | {
            f"seller_block{c}": tuple(sellers[k] for k in np.flatnonzero(group_s == c))
            for c in range(len(self.seller_sizes))
        }
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True)]
        return _two_sided(group_b.size, group_s.size, pairs, groups)


@topologies.register
class BipartiteGeometricTopology(Topology):
    """A two-sided geometric network: buyers and sellers in the unit cube, linked when near.

    Buyers and sellers are placed uniformly in [0, 1]^d, and a buyer and a seller are
    linked when their Euclidean distance is at most ``connection_radius``. With
    ``periodic``, distances wrap around each side (the cube is a torus), so there are no
    edge effects.

    Parameters
    ----------
    kind
        The component's registered name, ``"bipartite_geometric"``.
    n_b
        The number of buyers, at least 1.
    n_s
        The number of sellers, at least 1.
    connection_radius
        The linking distance, greater than 0.
    d
        The dimension of the cube, at least 1; 2 (the unit square) by default.
    periodic
        Whether distances wrap around each side (a torus), as in a periodic lattice.
    """

    kind: Literal["bipartite_geometric"] = "bipartite_geometric"
    n_b: int = Field(ge=1)
    n_s: int = Field(ge=1)
    connection_radius: float = Field(gt=0)
    d: int = Field(default=2, ge=1)
    periodic: bool = False

    @override
    def build(self, rng: np.random.Generator) -> BipartiteNetwork:
        buyers = rng.random((self.n_b, self.d))
        sellers = rng.random((self.n_s, self.d))
        near = within(
            buyers[:, None, :] - sellers[None, :, :], self.connection_radius, self.periodic
        )
        rows, cols = np.nonzero(near)
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True)]
        return _two_sided(self.n_b, self.n_s, pairs)
