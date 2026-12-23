"""Network transforms: topologies that change a base topology's network.

A transform is a topology with a ``base`` topology, registered like any other, so
transforms nest (``targeted`` of ``connected`` of a family) and their fields are axis
paths (``market.topology.target``). The base draws from the topology stream exactly as
it would alone; the transform draws from a named child of that stream
(:func:`barnet.rng.child`, keyed by the transform's kind and its depth in a chain of
transforms), which the base's draws do not move. So a transform's parameters never
change the base network: within a replication, every value of ``swaps`` or ``target``
starts from the same base network.

- ``connected`` makes the network connected: redraw the base, or keep its largest
  component.
- ``rewired`` randomizes the links by degree-preserving swaps.
- ``targeted`` swaps toward a target value of a network-level measure.

A transform keeps the count of drawn pairs its base erased (an erased configuration
model's; :meth:`~barnet.topologies.Topology.build_counted`): a swap never repeats a link,
``redraw`` keeps the count of the draw it kept, and ``largest_component`` the count of
the whole draw.

A swap replaces two links a-b and c-d by a-d and c-b (or a-c and d-b). It keeps every
agent's degree; on a two-sided network (a :class:`~barnet.market.BipartiteNetwork`, or a
network with ``buyer`` and ``seller`` groups) it exchanges two links' sellers, so it
also keeps the sides. A swap that would create a self-link or a repeated link is
rejected, leaving the network unchanged.
"""

from collections import deque
from collections.abc import Sequence
from typing import Annotated, Literal, Self, override

import numpy as np
from pydantic import Field, model_validator

from barnet.market import BipartiteNetwork, Link, Network
from barnet.network_measures import NetworkMeasure, network_measures
from barnet.rng import child
from barnet.topologies import CountedNetwork, Topology, topologies

#: The links a swap exchanges.
SWAPPED_LINKS = 2


def _child(rng: np.random.Generator, kind: str, base: Topology) -> np.random.Generator:
    """Return a transform's own stream: a child of ``rng`` keyed by kind and depth.

    The depth is the number of transforms in the chain, this one included, so a
    transform of a transform of the same kind draws from its own stream.
    """
    depth = 1
    while isinstance(base, _TRANSFORMS):
        depth += 1
        base = base.base
    return child(rng, f"transform:{kind}:{depth}")


def components(network: Network) -> list[tuple[str, ...]]:
    """Return the network's connected components, each in network order.

    Components are ordered by their first agent in network order.

    Parameters
    ----------
    network
        The network.

    Returns
    -------
    list of tuple of str
        The components.
    """
    seen: set[str] = set()
    found: list[tuple[str, ...]] = []
    order = {agent: k for k, agent in enumerate(network.agents)}
    for root in network.agents:
        if root in seen:
            continue
        seen.add(root)
        members, queue = [root], deque([root])
        while queue:
            for neighbor in network.neighbors(queue.popleft()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    members.append(neighbor)
                    queue.append(neighbor)
        found.append(tuple(sorted(members, key=order.__getitem__)))
    return found


def _restricted(network: Network, keep: set[str]) -> Network:
    """Return the network on the agents in ``keep``: their links and groups."""
    links = [(i, j) for i, j in network.links if i in keep and j in keep]
    groups = {name: tuple(a for a in m if a in keep) for name, m in network.groups.items()}
    if isinstance(network, BipartiteNetwork):
        buyers = tuple(a for a in network.buyers if a in keep)
        sellers = tuple(a for a in network.sellers if a in keep)
        further = {k: v for k, v in groups.items() if k not in ("buyer", "seller")}
        return BipartiteNetwork(buyers, sellers, links, further)
    return Network(tuple(a for a in network.agents if a in keep), links, groups)


@topologies.register
class ConnectedTransform(Topology):
    """Make a base topology's network connected.

    With ``mode = "redraw"`` the base is built again until its network is connected, at
    most ``attempts`` times. Each draw comes from the topology stream, which the previous
    draws have advanced. A base whose draw leaves that stream untouched would repeat
    itself: a transform over a deterministic base, such as ``rewired`` over ``explicit``,
    draws from child streams that depend only on how the topology stream was seeded. After
    such a draw, each later draw ``i`` (counting from 0) comes from the topology stream's
    child ``redraw:<i>`` instead, so every draw that succeeded before still does, with the
    same network. A base with no randomness at all fails after ``attempts`` equal draws.

    With ``mode = "largest_component"`` the network keeps its largest component (the
    first in network order among equals), with its links and groups; the ``size``
    network measure records the agents left.

    Parameters
    ----------
    kind
        The component's registered name, ``"connected"``.
    base
        The topology whose network is made connected.
    mode
        ``"redraw"`` or ``"largest_component"``.
    attempts
        The most draws of the base with ``redraw``, at least 1.

    Raises
    ------
    ValueError
        From :meth:`build`, if no draw is connected within ``attempts``.
    """

    kind: Literal["connected"] = "connected"
    base: Annotated[Topology, topologies]
    mode: Literal["redraw", "largest_component"] = "redraw"
    attempts: int = Field(default=100, ge=1)

    @override
    def build(self, rng: np.random.Generator) -> Network:
        return self.build_counted(rng).network

    @override
    def build_counted(self, rng: np.random.Generator) -> CountedNetwork:
        if self.mode == "largest_component":
            drawn = self.base.build_counted(rng)
            parts = components(drawn.network)
            if len(parts) == 1:
                return drawn
            largest = max(parts, key=len)  # max keeps the first of equals
            return CountedNetwork(_restricted(drawn.network, set(largest)), drawn.erased)
        parts_seen = 0
        repeats = False  # a draw left the stream untouched, so the next would repeat it
        for attempt in range(self.attempts):
            stream = child(rng, f"redraw:{attempt}") if repeats else rng
            before = rng.bit_generator.state
            drawn = self.base.build_counted(stream)
            repeats = repeats or rng.bit_generator.state == before
            parts_seen = len(components(drawn.network))
            if parts_seen == 1:
                return drawn
        raise ValueError(
            f"the base network was disconnected in all {self.attempts} draws (the last had "
            f"{parts_seen} components); raise `attempts`, change the base, or use "
            "mode 'largest_component'"
        )


class _Swapper:
    """Degree-preserving swaps on a network's links, keeping sides if it has them."""

    def __init__(self, network: Network) -> None:
        self.network = network
        groups = network.groups
        self.two_sided = "buyer" in groups and "seller" in groups
        buyers = set(groups["buyer"]) if self.two_sided else set[str]()
        self.links: list[Link] = [
            (i, j) if not self.two_sided or i in buyers else (j, i) for i, j in network.links
        ]
        self.present = {frozenset(link) for link in self.links}

    def propose(self, rng: np.random.Generator) -> tuple[int, int, Link, Link] | None:
        """Return a valid swap (the two link positions and their new links), or None."""
        if len(self.links) < SWAPPED_LINKS:
            return None
        first, second = (
            int(k) for k in rng.choice(len(self.links), size=SWAPPED_LINKS, replace=False)
        )
        (a, b), (c, d) = self.links[first], self.links[second]
        if not self.two_sided and rng.integers(2):  # a fair coin: which end of c-d is which
            c, d = d, c
        new_first, new_second = (a, d), (c, b)
        if a == d or c == b:
            return None
        if frozenset(new_first) in self.present or frozenset(new_second) in self.present:
            return None
        return first, second, new_first, new_second

    def apply(self, swap: tuple[int, int, Link, Link]) -> None:
        """Make the swap."""
        first, second, new_first, new_second = swap
        self.present -= {frozenset(self.links[first]), frozenset(self.links[second])}
        self.present |= {frozenset(new_first), frozenset(new_second)}
        self.links[first], self.links[second] = new_first, new_second

    def result(self, links: Sequence[Link] | None = None) -> Network:
        """Return the network with the current (or the given) links."""
        network, chosen = self.network, self.links if links is None else links
        if isinstance(network, BipartiteNetwork):
            further = {k: v for k, v in network.groups.items() if k not in ("buyer", "seller")}
            return BipartiteNetwork(network.buyers, network.sellers, chosen, further)
        return Network(network.agents, chosen, network.groups)

    def trial(self, swap: tuple[int, int, Link, Link]) -> Network:
        """Return the network the swap would give, without making it."""
        first, second, new_first, new_second = swap
        links = list(self.links)
        links[first], links[second] = new_first, new_second
        return self.result(links)


@topologies.register
class RewiredTransform(Topology):
    """Randomize a base network's links by degree-preserving swaps.

    It proposes ``swaps`` swaps (or ``swaps_per_link`` times the number of links,
    rounded), each drawn uniformly among pairs of links; a proposal that would create a
    self-link or a repeated link is rejected and counts as made. Every agent keeps its
    degree, and a two-sided network keeps its sides. Many swaps per link (10 is common)
    approach a uniformly random network with the base's degrees.

    Parameters
    ----------
    kind
        The component's registered name, ``"rewired"``.
    base
        The topology whose network is rewired.
    swaps
        The number of proposed swaps, at least 0.
    swaps_per_link
        Instead of ``swaps``: proposed swaps per link, at least 0.

    Raises
    ------
    ValueError
        Unless exactly one of ``swaps`` and ``swaps_per_link`` is given.
    """

    kind: Literal["rewired"] = "rewired"
    base: Annotated[Topology, topologies]
    swaps: int | None = Field(default=None, ge=0)
    swaps_per_link: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_swaps(self) -> Self:
        if (self.swaps is None) == (self.swaps_per_link is None):
            raise ValueError("give exactly one of swaps and swaps_per_link")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        return self.build_counted(rng).network

    @override
    def build_counted(self, rng: np.random.Generator) -> CountedNetwork:
        drawn = self.base.build_counted(rng)
        network = drawn.network
        draws = _child(rng, self.kind, self.base)
        swapper = _Swapper(network)
        count = self.swaps if self.swaps is not None else self._per_link(len(network.links))
        for _ in range(count):
            swap = swapper.propose(draws)
            if swap is not None:
                swapper.apply(swap)
        return CountedNetwork(swapper.result(), drawn.erased)

    def _per_link(self, links: int) -> int:
        return round((self.swaps_per_link or 0.0) * links)


@topologies.register
class TargetedTransform(Topology):
    """Move a network-level measure of a base network toward a target, by swaps.

    Swaps are proposed as in ``rewired``; one is kept only if it brings the measure's
    ``column`` strictly closer to ``target`` (and, with ``keep_connected``, leaves the
    network with no more components than before). It stops once the value is within
    ``tolerance`` of the target; if ``max_swaps`` proposals pass first, building fails
    with the value reached. Degrees and sides are kept throughout.

    The search is greedy: it can stop at a network where no single swap moves the value
    closer, short of the target. Many measures (the spectral radius among them) change in
    steps on small networks, so a tolerance narrower than those steps may not be reached;
    widen the tolerance, or start from a larger network.

    Each proposal measures the network once, so the cost is ``max_swaps`` measure
    evaluations at worst: cheap for ``size``, ``degrees``, ``assortativity`` and
    ``clustering`` (triangle), costlier for ``spectral_radius`` (an eigenvalue problem)
    and ``distances`` (all shortest paths).

    Parameters
    ----------
    kind
        The component's registered name, ``"targeted"``.
    base
        The topology whose network is moved.
    measure
        The network-level measure (``barnet.networks``, or a project's own).
    column
        The measure's column to target; may be omitted when the measure has one.
    target
        The value to reach.
    tolerance
        How close counts as reached, greater than 0.
    max_swaps
        The most proposals, at least 1.
    keep_connected
        Whether to reject swaps that split the network.

    Raises
    ------
    ValueError
        If ``column`` is missing or not one of the measure's; from :meth:`build`, if the
        target is not reached within ``max_swaps`` proposals, or the measure is
        undefined on the base network.
    """

    kind: Literal["targeted"] = "targeted"
    base: Annotated[Topology, topologies]
    measure: Annotated[NetworkMeasure, network_measures]
    column: str | None = None
    target: float
    tolerance: float = Field(gt=0)
    max_swaps: int = Field(default=10_000, ge=1)
    keep_connected: bool = False

    @model_validator(mode="after")
    def _check_column(self) -> Self:
        columns = self.measure.columns()
        if self.column is None and len(columns) != 1:
            raise ValueError(f"name the column to target: one of {', '.join(columns)}")
        if self.column is not None and self.column not in columns:
            raise ValueError(f"{self.column!r} is not a column of the measure: {columns}")
        return self

    @property
    def targeted_column(self) -> str:
        """The column moved toward the target."""
        return self.column if self.column is not None else self.measure.columns()[0]

    def _value(self, network: Network) -> float | None:
        value = self.measure.values(network)[self.targeted_column]
        return None if value is None else float(value)

    @override
    def build(self, rng: np.random.Generator) -> Network:
        return self.build_counted(rng).network

    @override
    def build_counted(self, rng: np.random.Generator) -> CountedNetwork:
        drawn = self.base.build_counted(rng)
        network = drawn.network
        draws = _child(rng, self.kind, self.base)
        current = self._value(network)
        if current is None:
            raise ValueError(f"{self.targeted_column!r} is undefined on the base network")
        swapper = _Swapper(network)
        parts = len(components(network)) if self.keep_connected else 0
        for _ in range(self.max_swaps):
            if abs(current - self.target) <= self.tolerance:
                return CountedNetwork(swapper.result(), drawn.erased)
            swap = swapper.propose(draws)
            if swap is None:
                continue
            trial = swapper.trial(swap)
            value = self._value(trial)
            if value is None or abs(value - self.target) >= abs(current - self.target):
                continue
            if self.keep_connected and len(components(trial)) > parts:
                continue
            swapper.apply(swap)
            current = value
        if abs(current - self.target) <= self.tolerance:
            return CountedNetwork(swapper.result(), drawn.erased)
        raise ValueError(
            f"{self.targeted_column} reached {current:.6g}, not within {self.tolerance:g} of "
            f"the target {self.target:g}, after {self.max_swaps} proposed swaps; the target "
            "may be out of reach for these degrees, need more swaps, or lie past a local optimum "
            "the greedy search cannot leave (widen the tolerance)"
        )


#: The transforms, whose depth in a chain keys their streams.
_TRANSFORMS = (ConnectedTransform, RewiredTransform, TargetedTransform)
