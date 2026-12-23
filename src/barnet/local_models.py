"""Local models of depth-k agents (``design/03 §1.4``, D-S1, D-S2).

An agent of depth k builds a **local model** of the market: a cutoff system
(``barnet.talamas.system``) over what she sees within k links of her, with the market's
true chi (D-S4), and its approached cost and true q and delta (renormalizing q over
the nodes she sees would change who approaches whom). Two extension points shape it,
each a component registered by kind:

- the **local network** (:data:`local_networks`) says which nodes and links the model
  has, and which of its nodes are **edge agents**, at distance exactly k;
- the **boundary rule** (:data:`boundary_rules`) says what she assumes about edge
  agents, whose links beyond her view she cannot see.

Solving the model gives her **local cutoffs**: her own, her neighbors', and the
neighbor she would propose to (:func:`local_cutoffs`).

A local network works on the market's cutoff system, not on the market, so that every
local model carries the market's true chi and 1 - chi. A future local network that
needs more than the system holds (an information regime, say) widens this input.
Solving a model checks that it carries the market's approached cost and, when that is
positive, each agent's q and delta (:func:`local_cutoffs_in`).
"""

from abc import abstractmethod
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Annotated, Literal, override

from pydantic import AfterValidator, Field, FiniteFloat

from barnet.arithmetic import Numbers
from barnet.components import Component, Registry
from barnet.exact import simplest_fraction
from barnet.market import BuyerSellerMarket, Link
from barnet.talamas import CutoffSystem, Equilibrium, NearTie, solve_system

# A depth: at least 1 link (an integer, not a float or a string), or None for unbounded,
# k = infinity: the agent's whole component.
type Depth = Annotated[int, Field(ge=1, strict=True)] | None


@dataclass(frozen=True)
class LocalModel[N: (float, Fraction)]:
    """An agent's local cutoff system.

    Parameters
    ----------
    system
        The local cutoff system.
    root
        The agent's own node.
    agent_of
        The market agent each node stands for, for nodes that stand for one.
    unseen
        For each edge node (at distance exactly k; none at unbounded depth), the number
        of its agent's links the agent cannot see.
    stand_ins
        The nodes a boundary rule added that stand for no market agent.
    """

    system: CutoffSystem[N]
    root: str
    agent_of: Mapping[str, str]
    unseen: Mapping[str, int]
    stand_ins: frozenset[str] = frozenset()

    @property
    def edge(self) -> frozenset[str]:
        """The edge nodes: at distance exactly k from the root."""
        return frozenset(self.unseen)

    @property
    def neighbor_nodes(self) -> Mapping[str, str]:
        """Each of the agent's neighbors, mapped to the node standing for her next to the root."""
        return {self.agent_of[node]: node for node in self.system.neighbors[self.root]}


class LocalNetwork(Component):
    """Base of every local network: how an agent's view becomes a cutoff system."""

    @abstractmethod
    def build[N: (float, Fraction)](
        self, system: CutoffSystem[N], agent: str, depth: Depth
    ) -> LocalModel[N]:
        """Build ``agent``'s local model of the market's ``system`` at ``depth``.

        Parameters
        ----------
        system
            The market's cutoff system, with the true chi, q and delta and its
            approached cost; the model must carry them (:func:`local_cutoffs_in`).
        agent
            The agent whose model it is.
        depth
            Her depth; ``None`` is k = infinity.

        Returns
        -------
        LocalModel
            Her local cutoff system, before the boundary rule.
        """


class BoundaryRule(Component):
    """Base of every boundary rule: what an agent assumes about her edge agents."""

    @abstractmethod
    def apply[N: (float, Fraction)](self, model: LocalModel[N]) -> LocalModel[N]:
        """Return ``model`` with its edge agents treated by the rule.

        Parameters
        ----------
        model
            A local model from a local network.

        Returns
        -------
        LocalModel
            The model with its edge agents treated by the rule; other agents unchanged.
        """


local_networks: Registry[LocalNetwork] = Registry(LocalNetwork)
boundary_rules: Registry[BoundaryRule] = Registry(BoundaryRule)


def _distances[N: (float, Fraction)](
    system: CutoffSystem[N], agent: str, depth: Depth
) -> dict[str, int]:
    """Breadth-first distances from ``agent``, up to ``depth`` links."""
    distance = {agent: 0}
    queue = deque([agent])
    while queue:
        i = queue.popleft()
        if depth is not None and distance[i] == depth:
            continue
        for j in system.neighbors[i]:
            if j not in distance:
                distance[j] = distance[i] + 1
                queue.append(j)
    return distance


def _project[N: (float, Fraction)](
    system: CutoffSystem[N], copies: Mapping[str, str], links: tuple[Link, ...]
) -> CutoffSystem[N]:
    """Return a cutoff system on ``copies`` (node -> agent), each node with its agent's numbers."""
    # A system built by hand without costs may have no q or delta; with a positive
    # approached cost every agent has both, and solving checks they were carried.
    return CutoffSystem(
        sides={node: system.sides[i] for node, i in copies.items()},
        types={node: system.types[i] for node, i in copies.items()},
        links=links,
        chi={node: system.chi[i] for node, i in copies.items()},
        omega={node: system.omega[i] for node, i in copies.items()},
        approached_cost=system.approached_cost,
        q={node: system.q[i] for node, i in copies.items() if i in system.q},
        delta={node: system.delta[i] for node, i in copies.items() if i in system.delta},
    )


@local_networks.register
class InducedSubgraph(LocalNetwork):
    """The induced subgraph G[N_k(i)]: everyone within k links and every link among them.

    Parameters
    ----------
    kind
        The component's registered name, ``"induced"``.
    """

    kind: Literal["induced"] = "induced"

    @override
    def build[N: (float, Fraction)](
        self, system: CutoffSystem[N], agent: str, depth: Depth
    ) -> LocalModel[N]:
        distance = _distances(system, agent, depth)
        copies = {i: i for i in system.agents if i in distance}
        links = tuple((b, s) for b, s in system.links if b in distance and s in distance)
        local = _project(system, copies, links)
        unseen = {
            i: len(system.neighbors[i]) - len(local.neighbors[i])
            for i in copies
            if depth is not None and distance[i] == depth
        }
        return LocalModel(local, agent, copies, unseen)


@local_networks.register
class TreeUnravelling(LocalNetwork):
    """Sadler's tree unravelling (D-S1): one node per non-backtracking walk from the agent.

    A walk of length at most k that never steps straight back is a node; it carries the
    type, chi, 1 - chi, q and delta of its last agent, and is linked to its parent walk and its
    one-step extensions. On a tree-shaped market this is the induced subgraph; on a
    market with cycles an agent can appear more than once. The model grows like the
    number of such walks, roughly (degree - 1)**k, so large depths are expensive.
    Unbounded depth is the agent's whole component, as for :class:`InducedSubgraph`
    (``design/03 §1.4``): the infinite unravelling is not built.

    Node ids are ``"<index>:<agent>"``, with the root at index 0.

    Parameters
    ----------
    kind
        The component's registered name, ``"tree"``.
    """

    kind: Literal["tree"] = "tree"

    @override
    def build[N: (float, Fraction)](
        self, system: CutoffSystem[N], agent: str, depth: Depth
    ) -> LocalModel[N]:
        if depth is None:
            return InducedSubgraph().build(system, agent, None)
        root = f"0:{agent}"
        copies = {root: agent}
        links: list[Link] = []
        edge: set[str] = set()
        # (node, agent it copies, the agent it came from, its distance from the root)
        queue: deque[tuple[str, str, str | None, int]] = deque([(root, agent, None, 0)])
        while queue:
            node, i, parent, distance = queue.popleft()
            if distance == depth:
                edge.add(node)
                continue
            for j in system.neighbors[i]:
                if j == parent:
                    continue
                child = f"{len(copies)}:{j}"
                copies[child] = j
                links.append((node, child) if system.sides[i] == "buyer" else (child, node))
                queue.append((child, j, i, distance + 1))
        # Only the link to its parent walk is visible from an edge copy.
        unseen = {node: len(system.neighbors[copies[node]]) - 1 for node in edge}
        return LocalModel(_project(system, copies, tuple(links)), root, copies, unseen)


@boundary_rules.register
class Truncation(BoundaryRule):
    """Edge agents keep only the links the agent sees; nothing beyond is assumed.

    Parameters
    ----------
    kind
        The component's registered name, ``"truncation"``.
    """

    kind: Literal["truncation"] = "truncation"

    @override
    def apply[N: (float, Fraction)](self, model: LocalModel[N]) -> LocalModel[N]:
        return model


@boundary_rules.register
class Pessimistic(BoundaryRule):
    """Edge agents gain nothing from trade: pinned at surplus 0, at their own type (D-S2).

    Every edge agent is pinned, whether or not she has links beyond the view: without
    degree visibility, which D-S2 pairs with the prior rule, the agent cannot tell.

    Parameters
    ----------
    kind
        The component's registered name, ``"pessimistic"``.
    """

    kind: Literal["pessimistic"] = "pessimistic"

    @override
    def apply[N: (float, Fraction)](self, model: LocalModel[N]) -> LocalModel[N]:
        zero = model.system.zero
        system = replace(model.system, pinned=dict.fromkeys(model.edge, zero))
        return replace(model, system=system)


def _read_in[N: (float, Fraction)](system: CutoffSystem[N], x: float) -> N:
    """Return ``x`` in ``system``'s arithmetic: exact mode reads it as its simplest fraction."""
    zero = system.zero
    return zero + simplest_fraction(x) if isinstance(zero, Fraction) else zero + x


def _ordered(bounds: tuple[float, float]) -> tuple[float, float]:
    low, high = bounds
    if low > high:
        raise ValueError(f"bounds need lower <= upper, got {bounds}")
    return bounds


# Uniform bounds of a type prior: finite, lower <= upper.
type UniformBounds = Annotated[tuple[FiniteFloat, FiniteFloat], AfterValidator(_ordered)]


@boundary_rules.register
class Prior(BoundaryRule):
    """Edge agents have unseen partners of typical quality (D-S2).

    The agent sees each edge agent's degree, so she knows how many of the edge agent's
    links, u, lie beyond her view. If u >= 1, the rule adds one **stand-in** for the
    edge agent's best unseen partner: a node of the other side, linked only to the edge
    agent, and solved like every other node of the model (not pinned). Its type is the
    expected best of u draws from the uniform type prior: lo + (hi - lo) u / (u + 1) for
    a value, lo + (hi - lo) / (u + 1) for a cost. It carries the edge agent's chi and
    1 - chi (the market's, for a common delta and uniform q). A stand-in stands for no
    agent and so has no true q or delta: with a positive approached cost its model is
    refused (and ``local_talamas`` refuses the rule).

    Stand-in ids are ``prior:<edge node>``. They take part in the solver's tie order as
    strings: in an induced model with ``b``/``s`` agent ids a stand-in buyer sorts after
    the buyers and a stand-in seller before the sellers; in a tree model, whose node ids
    start with digits, every stand-in sorts after every real node. That matters only at
    an exact tie with a real partner, and such ties are reported.

    Parameters
    ----------
    kind
        The component's registered name, ``"prior"``.
    value_range
        The (low, high) bounds of the uniform prior on values.
    cost_range
        The (low, high) bounds of the uniform prior on costs.

    Raises
    ------
    ValueError
        From :meth:`apply`, if a stand-in id is already a node of the model (a market
        agent named ``prior:<id>``).
    """

    kind: Literal["prior"] = "prior"
    value_range: UniformBounds = (0.0, 1.0)
    cost_range: UniformBounds = (0.0, 1.0)

    @override
    def apply[N: (float, Fraction)](self, model: LocalModel[N]) -> LocalModel[N]:
        system = model.system
        sides, types = dict(system.sides), dict(system.types)
        chi, omega = dict(system.chi), dict(system.omega)
        links = list(system.links)
        stand_ins: set[str] = set()
        for edge, unseen in model.unseen.items():
            if unseen == 0:
                continue
            node = f"prior:{edge}"
            if node in sides:
                raise ValueError(f"stand-in id {node!r} is already a node of the model")
            stand_ins.add(node)
            if system.sides[edge] == "seller":
                low, high = (_read_in(system, x) for x in self.value_range)
                sides[node], types[node] = "buyer", low + (high - low) * unseen / (unseen + 1)
                links.append((node, edge))
            else:
                low, high = (_read_in(system, x) for x in self.cost_range)
                sides[node], types[node] = "seller", low + (high - low) / (unseen + 1)
                links.append((edge, node))
            chi[node], omega[node] = system.chi[edge], system.omega[edge]
        extended = CutoffSystem(
            sides,
            types,
            tuple(links),
            chi,
            omega,
            system.pinned,
            system.approached_cost,
            system.q,
            system.delta,
        )
        return replace(model, system=extended, stand_ins=frozenset(stand_ins))


@dataclass(frozen=True)
class LocalCutoffs[N: (float, Fraction)]:
    """An agent's cutoffs in her own local model, and her choice of receiver.

    Parameters
    ----------
    own
        Her own local cutoff.
    neighbors
        Her estimate of each neighbor's cutoff, by id.
    receiver
        The neighbor she proposes to, or ``None``: no gain, no offer.
    ties
        The close choices in her local model (D-T5), with node ids as the local network
        names them.
    nodes
        The local cutoff of every node of her model that stands for a market agent
        (stand-ins are left out).
    agent_of
        The market agent each of those nodes stands for.
    rounds
        The best-response rounds her model's selection took (``Equilibrium.rounds``); 0
        without a breakdown cost.
    """

    own: N
    neighbors: Mapping[str, N]
    receiver: str | None
    ties: tuple[NearTie, ...]
    nodes: Mapping[str, N]
    agent_of: Mapping[str, str]
    rounds: int = 0


def local_cutoffs_in[N: (float, Fraction)](
    system: CutoffSystem[N],
    agent: str,
    depth: Depth,
    local_network: LocalNetwork,
    boundary: BoundaryRule,
) -> LocalCutoffs[N]:
    """Return ``agent``'s local cutoffs, given the market's cutoff ``system``.

    Parameters
    ----------
    system
        The market's cutoff system.
    agent
        The agent.
    depth
        Her depth; ``None`` is k = infinity.
    local_network
        How she builds the network she sees.
    boundary
        How she treats the agents at the edge of her view.

    Returns
    -------
    LocalCutoffs
        Her cutoffs and her choice of receiver.

    Raises
    ------
    ValueError
        If her model does not carry the system's approached cost, or, when it is
        positive, the q and delta of every agent a node stands for; or if the solve
        fails (``barnet.talamas.solve_system``).
    """
    model = _carried_model(system, agent, depth, local_network, boundary)
    return _read(model, solve_system(model.system))


def _carried_model[N: (float, Fraction)](
    system: CutoffSystem[N],
    agent: str,
    depth: Depth,
    local_network: LocalNetwork,
    boundary: BoundaryRule,
) -> LocalModel[N]:
    """Build and complete ``agent``'s local model, checking that it carries the costs."""
    model = boundary.apply(local_network.build(system, agent, depth))
    _check_carried(system, model)
    return model


def _check_carried[N: (float, Fraction)](system: CutoffSystem[N], model: LocalModel[N]) -> None:
    """Raise unless ``model`` carries the market's approached cost, q and delta."""
    local, owner = model.system, model.agent_of[model.root]
    if local.approached_cost != system.approached_cost:
        raise ValueError(
            f"the local model of {owner!r} does not carry the market's approached cost "
            f"({local.approached_cost} instead of {system.approached_cost})"
        )
    if system.approached_cost == 0:
        return
    for node, agent in model.agent_of.items():
        carried = (local.q.get(node), local.delta.get(node))
        if carried != (system.q[agent], system.delta[agent]):
            raise ValueError(
                f"the local model of {owner!r} does not carry the market's q and delta of "
                f"{agent!r} at node {node!r} ({carried} instead of "
                f"{(system.q[agent], system.delta[agent])})"
            )


def _read[N: (float, Fraction)](
    model: LocalModel[N], equilibrium: Equilibrium[N]
) -> LocalCutoffs[N]:
    """Return the root's local cutoffs in its solved model."""
    choice = equilibrium.pp[model.root]
    return LocalCutoffs(
        own=equilibrium.rho[model.root],
        neighbors={j: equilibrium.rho[node] for j, node in model.neighbor_nodes.items()},
        receiver=None if choice is None else model.agent_of[choice],
        ties=equilibrium.ties,
        nodes={node: equilibrium.rho[node] for node in model.agent_of},
        agent_of=model.agent_of,
        rounds=equilibrium.rounds,
    )


def unbounded_cutoffs[N: (float, Fraction)](
    system: CutoffSystem[N],
    agents: Iterable[str],
    local_network: LocalNetwork,
    boundary: BoundaryRule,
) -> dict[str, LocalCutoffs[N]]:
    """Return the local cutoffs of ``agents`` at unbounded depth: one solve per component.

    At unbounded depth an agent's model is her whole component, the same model for every
    agent of it but for its root (the local-network contract), and it has no edge agents,
    so the boundary rule leaves it as it is. One solve per component therefore serves
    every agent of it, each reading her cutoffs at her own node: the results are those
    of :func:`local_cutoffs_in` at depth ``None``, bit for bit, for a run's cost of one
    full solve instead of one per agent.

    Parameters
    ----------
    system
        The market's cutoff system.
    agents
        The agents of unbounded depth.
    local_network
        How they build the network they see.
    boundary
        How they treat the agents at the edge of their view (none at unbounded depth).

    Returns
    -------
    dict of str to LocalCutoffs
        Each agent's cutoffs and choice of receiver.

    Raises
    ------
    ValueError
        As :func:`local_cutoffs_in`.
    """
    wanted = list(agents)
    found: dict[str, LocalCutoffs[N]] = {}
    for agent in wanted:
        if agent in found:
            continue
        model = _carried_model(system, agent, None, local_network, boundary)
        equilibrium = solve_system(model.system)
        node_of = {member: node for node, member in model.agent_of.items()}
        for other in wanted:
            if other in node_of and other not in found:
                found[other] = _read(replace(model, root=node_of[other]), equilibrium)
    return found


def local_cutoffs[N: (float, Fraction)](
    market: BuyerSellerMarket,
    agent: str,
    depth: Depth,
    local_network: LocalNetwork,
    boundary: BoundaryRule,
    numbers: Numbers[N],
) -> LocalCutoffs[N]:
    """Return ``agent``'s local cutoffs at ``depth``, in the arithmetic of ``numbers``.

    Parameters
    ----------
    market
        The market.
    agent
        The agent.
    depth
        Her depth; ``None`` is k = infinity.
    local_network
        How she builds the network she sees.
    boundary
        How she treats the agents at the edge of her view.
    numbers
        The arithmetic, ``FLOAT`` or ``EXACT``.

    Returns
    -------
    LocalCutoffs
        Her cutoffs and her choice of receiver.
    """
    return local_cutoffs_in(numbers.system(market), agent, depth, local_network, boundary)
