"""Agents and populations: who plays the market, and how they are built for it.

An agent acts through three questions (``design/05 §3.1``): whom to propose to, what to
offer, and whether to accept an offer. Agents here are stationary and deterministic
(D-S5): the same question always gets the same answer, which the exact evaluator relies
on.

A **population** is the extension point: a component (``barnet.components``) registered
in :data:`populations` that builds the agents for every agent of a market at once, so a
kind that needs a market-wide computation (the solver, for fully rational agents) does
it once. Agents work in the run's arithmetic (``barnet.arithmetic``): their prices are
floats, or fractions in exact mode.
"""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Annotated, Literal, Protocol, Self, override

from pydantic import AfterValidator, FiniteFloat, PlainSerializer, model_validator

from barnet.arithmetic import Numbers
from barnet.by_measure import DepthByMeasure
from barnet.components import Component, Registry
from barnet.local_models import (
    BoundaryRule,
    Depth,
    InducedSubgraph,
    LocalNetwork,
    Truncation,
    boundary_rules,
    local_cutoffs_in,
    local_networks,
    unbounded_cutoffs,
)
from barnet.market import BuyerSellerMarket, Side


class Agent[N: (float, Fraction)](Protocol):
    """A stationary, deterministic agent in a buyer-seller market, with prices in ``N``."""

    @property
    def cutoff(self) -> N:
        """Her own cutoff as receiver: she accepts offers at least as good as it."""
        ...

    def choose_receiver(self) -> str | None:
        """Return the neighbor she proposes to, or ``None`` to make no offer."""
        ...

    def offer(self, receiver: str) -> N:
        """Return the price she offers ``receiver``.

        Parameters
        ----------
        receiver
            The agent she proposes to.

        Returns
        -------
        N
            The price she offers.
        """
        ...

    def accepts(self, price: N) -> bool:
        """Return whether she accepts an offer of ``price``.

        Parameters
        ----------
        price
            The price offered to her.

        Returns
        -------
        bool
            Whether she accepts it.
        """
        ...


def accepts_at_cutoff[N: (float, Fraction)](side: Side, cutoff: N, price: N) -> bool:
    """Cutoff acceptance: a buyer takes ``price <= cutoff``, a seller ``price >= cutoff``.

    Equality accepts, which is what makes an offer at the receiver's cutoff succeed
    (``design/04 §5``).
    """
    return price <= cutoff if side == "buyer" else price >= cutoff


class Population(Component):
    """Base of every population: which kind of agent plays."""

    @abstractmethod
    def build[N: (float, Fraction)](
        self, market: BuyerSellerMarket, numbers: Numbers[N]
    ) -> Mapping[str, Agent[N]]:
        """Build an agent for every agent of ``market``, in the arithmetic of ``numbers``.

        Parameters
        ----------
        market
            The market the agents play in.
        numbers
            The run's arithmetic, ``FLOAT`` or ``EXACT``; offers and cutoffs are in it.

        Returns
        -------
        Mapping of str to Agent
            Each agent of the market, by id.
        """

    def depths(self, market: BuyerSellerMarket) -> dict[str, int | None]:
        """Return every agent's depth; ``None`` is k = infinity, or no depth.

        A population without depths (fully rational agents, explicit strategies) gives
        ``None`` for everyone; depth-k populations override this.

        Parameters
        ----------
        market
            The market the agents play in.

        Returns
        -------
        dict of str to int or None
            Each agent's depth, by id.
        """
        return dict.fromkeys(market.agents)


populations: Registry[Population] = Registry(Population)


@dataclass(frozen=True)
class FullyRationalAgent[N: (float, Fraction)]:
    """Plays the Talamàs equilibrium (``design/04 §5``).

    She proposes to her preferred partner ``pp`` (none as a dummy) at that neighbor's
    cutoff in ``neighbor_cutoffs``, and accepts offers at least as good as her own
    ``cutoff``.

    Parameters
    ----------
    side
        ``"buyer"`` or ``"seller"``.
    pp
        Her preferred partner, or ``None`` as a dummy.
    cutoff
        Her equilibrium cutoff.
    neighbor_cutoffs
        Each neighbor's equilibrium cutoff, by id.
    """

    side: Side
    pp: str | None
    cutoff: N
    neighbor_cutoffs: Mapping[str, N]

    def choose_receiver(self) -> str | None:
        """Return her preferred partner, or ``None`` as a dummy.

        Returns
        -------
        str or None
            The receiver of her offer, or ``None``.
        """
        return self.pp

    def offer(self, receiver: str) -> N:
        """Return the receiver's cutoff price.

        Parameters
        ----------
        receiver
            The agent she proposes to.

        Returns
        -------
        N
            That agent's cutoff.
        """
        return self.neighbor_cutoffs[receiver]

    def accepts(self, price: N) -> bool:
        """Return whether ``price`` is at least as good as her cutoff.

        Parameters
        ----------
        price
            The price offered to her.

        Returns
        -------
        bool
            Whether she accepts it.
        """
        return accepts_at_cutoff(self.side, self.cutoff, price)


@populations.register
class FullyRational(Population):
    """Every agent plays the finite-δ equilibrium of the market (k = ∞).

    Parameters
    ----------
    kind
        The component's registered name, ``"fully_rational"``.
    """

    kind: Literal["fully_rational"] = "fully_rational"

    @override
    def build[N: (float, Fraction)](
        self, market: BuyerSellerMarket, numbers: Numbers[N]
    ) -> Mapping[str, Agent[N]]:
        equilibrium = numbers.solve(market)
        return {
            i: FullyRationalAgent(
                side=market.side(i),
                pp=equilibrium.pp[i],
                cutoff=equilibrium.rho[i],
                neighbor_cutoffs={j: equilibrium.rho[j] for j in market.neighbors(i)},
            )
            for i in market.agents
        }


class AgentStrategy(Component):
    """One agent's stationary strategy: her receiver and offer (or neither), and her cutoff.

    Without a receiver she makes no offer. As receiver she accepts by cutoff semantics
    (:func:`accepts_at_cutoff`).

    Parameters
    ----------
    receiver
        The agent she proposes to, or ``None`` for no offer.
    offer
        The price she offers; given exactly when ``receiver`` is.
    cutoff
        Her cutoff as receiver.
    """

    receiver: str | None = None
    offer: FiniteFloat | None = None
    cutoff: FiniteFloat

    @model_validator(mode="after")
    def _check_offer(self) -> Self:
        if (self.receiver is None) != (self.offer is None):
            raise ValueError(
                "a receiver and an offer go together: give both or neither, got receiver "
                f"{self.receiver!r} and offer {self.offer!r}"
            )
        return self


def _read_only[V](mapping: Mapping[str, V]) -> Mapping[str, V]:
    return MappingProxyType(dict(mapping))


def _plain[V](mapping: Mapping[str, V]) -> dict[str, V]:
    return dict(mapping)


type StrategyMap = Annotated[
    Mapping[str, AgentStrategy],
    AfterValidator(_read_only),
    PlainSerializer(_plain, return_type=dict[str, AgentStrategy]),
]


@dataclass(frozen=True)
class StationaryAgent[N: (float, Fraction)]:
    """Plays a fixed strategy: ``price`` to ``receiver`` (or no offer), and ``cutoff``.

    Parameters
    ----------
    side
        ``"buyer"`` or ``"seller"``.
    receiver
        The agent she proposes to, or ``None``.
    price
        The price she offers, or ``None`` with no receiver.
    cutoff
        Her cutoff as receiver.
    """

    side: Side
    receiver: str | None
    price: N | None
    cutoff: N

    def choose_receiver(self) -> str | None:
        """Return the given receiver, or ``None``.

        Returns
        -------
        str or None
            The receiver of her offer, or ``None``.
        """
        return self.receiver

    def offer(self, receiver: str) -> N:
        """Return the given offer.

        Parameters
        ----------
        receiver
            The agent she proposes to.

        Returns
        -------
        N
            The given price.

        Raises
        ------
        ValueError
            If ``receiver`` is not her given receiver.
        """
        if receiver != self.receiver or self.price is None:
            raise ValueError(f"her strategy makes no offer to {receiver!r}")
        return self.price

    def accepts(self, price: N) -> bool:
        """Return whether ``price`` is at least as good as her given cutoff.

        Parameters
        ----------
        price
            The price offered to her.

        Returns
        -------
        bool
            Whether she accepts it.
        """
        return accepts_at_cutoff(self.side, self.cutoff, price)


@populations.register
class ExplicitStrategies(Population):
    """Every agent plays a strategy given agent by agent.

    Parameters
    ----------
    kind
        The component's registered name, ``"explicit_strategy"``.
    strategies
        Each agent's strategy, by id.
    """

    kind: Literal["explicit_strategy"] = "explicit_strategy"
    strategies: StrategyMap

    @override
    def build[N: (float, Fraction)](
        self, market: BuyerSellerMarket, numbers: Numbers[N]
    ) -> Mapping[str, Agent[N]]:
        """Build the agents, reading offers and cutoffs in the arithmetic of ``numbers``.

        Parameters
        ----------
        market
            The market the agents play in.
        numbers
            The run's arithmetic, ``FLOAT`` or ``EXACT``; offers and cutoffs are in it.

        Returns
        -------
        Mapping of str to Agent
            Each agent of the market, by id.

        Raises
        ------
        ValueError
            If an agent of the market has no strategy, a strategy names an agent the
            market does not have, or a receiver is not the proposer's neighbor.
        """
        known = set(market.agents)
        for agent in self.strategies:
            if agent not in known:
                raise ValueError(
                    f"strategy for an agent that is not an agent of the market: {agent!r}"
                )
        agents: dict[str, Agent[N]] = {}
        for agent in market.agents:
            strategy = self.strategies.get(agent)
            if strategy is None:
                raise ValueError(f"no strategy for {agent!r}")
            receiver = strategy.receiver
            if receiver is not None and receiver not in market.neighbors(agent):
                raise ValueError(f"{agent!r} offers to {receiver!r}, who is not her neighbor")
            price = None if strategy.offer is None else numbers.read(strategy.offer)
            cutoff = numbers.read(strategy.cutoff)
            agents[agent] = StationaryAgent(market.side(agent), receiver, price, cutoff)
        return agents


# A read-only per-agent map of depths in a config, serialized as a plain JSON object.
type DepthMap = Annotated[
    Mapping[str, Depth],
    AfterValidator(_read_only),
    PlainSerializer(_plain, return_type=dict[str, Depth]),
]


class DepthBySide(Component):
    """One depth for every buyer and another for every seller.

    Parameters
    ----------
    buyers
        The buyers' depth; ``None`` is k = infinity.
    sellers
        The sellers' depth; ``None`` is k = infinity.
    """

    buyers: Depth
    sellers: Depth


class DepthByAgent(Component):
    """A depth for every agent of the market, checked when the population is built.

    Parameters
    ----------
    agents
        Each agent's depth, by id; ``None`` is k = infinity.
    """

    agents: DepthMap


@populations.register
class LocalTalamas(Population):
    """Depth-k local Talamas agents (L1, ``design/03 §1.4``).

    Each agent builds her local model (``barnet.local_models``) at her depth with the
    given local network and boundary rule, solves it with the market's true chi, and
    plays her local cutoffs: she proposes to the neighbor her model prefers at that
    neighbor's local cutoff (no offer if her model gives her no gain), and accepts any
    offer at least as good as her own local cutoff. A run solves one local model per
    agent.

    With a positive approached cost each local model carries the market's cost and
    true q and delta and is solved by the same selection as the benchmark
    (:mod:`barnet.talamas.breakdown`). Only :class:`~barnet.local_models.Truncation` is
    allowed then: what the other boundary rules mean with costs is open.

    ``depth`` is one depth for everyone, a :class:`DepthBySide`, a
    :class:`DepthByAgent` or a :class:`~barnet.by_measure.DepthByMeasure` (by an agent
    measure's quantile bins); ``None`` is k = infinity, so fully rational agents can be
    mixed in.

    Parameters
    ----------
    kind
        The component's registered name, ``"local_talamas"``.
    depth
        The agents' depths, as described above.
    local_network
        How an agent builds the network she sees.
    boundary
        How she treats the agents at the edge of her view. With a positive approached
        cost only truncation is allowed (:meth:`check_approached_cost`).
    """

    kind: Literal["local_talamas"] = "local_talamas"
    depth: Depth | DepthBySide | DepthByAgent | DepthByMeasure
    local_network: Annotated[LocalNetwork, local_networks] = InducedSubgraph()
    boundary: Annotated[BoundaryRule, boundary_rules] = Truncation()

    @override
    def build[N: (float, Fraction)](
        self, market: BuyerSellerMarket, numbers: Numbers[N]
    ) -> Mapping[str, Agent[N]]:
        self.check_approached_cost(market.approached_cost)
        system = numbers.system(market)
        depths = self.depths(market)
        # One solve per component serves every agent of unbounded depth in it.
        unbounded = unbounded_cutoffs(
            system,
            (i for i in market.agents if depths[i] is None),
            self.local_network,
            self.boundary,
        )
        agents: dict[str, Agent[N]] = {}
        for i in market.agents:
            cutoffs = (
                unbounded[i]
                if depths[i] is None
                else local_cutoffs_in(system, i, depths[i], self.local_network, self.boundary)
            )
            receiver = cutoffs.receiver
            price = None if receiver is None else cutoffs.neighbors[receiver]
            agents[i] = StationaryAgent(market.side(i), receiver, price, cutoffs.own)
        return agents

    def check_approached_cost(self, approached_cost: float) -> None:
        """Refuse a boundary rule other than truncation with a positive approached cost.

        Run configurations call it at validation, and :meth:`build` again for markets
        built directly.

        Parameters
        ----------
        approached_cost
            The market's approached cost, c^app.

        Raises
        ------
        ValueError
            If ``approached_cost`` is positive and the boundary rule is not
            :class:`~barnet.local_models.Truncation`: what the other rules do with costs
            is an open question.
        """
        if approached_cost > 0 and not isinstance(self.boundary, Truncation):
            raise ValueError(
                f"boundary rule {type(self.boundary).__name__} is not supported with a "
                "positive approached cost, only truncation: its bias with costs is an open "
                "question"
            )

    @override
    def depths(self, market: BuyerSellerMarket) -> dict[str, int | None]:
        """Return every agent's depth.

        Parameters
        ----------
        market
            The market the agents play in.

        Returns
        -------
        dict of str to int or None
            Each agent's depth, by id; ``None`` is k = infinity.

        Raises
        ------
        ValueError
            If a per-agent map misses an agent of the market or names one it lacks, or
            the measure of a :class:`~barnet.by_measure.DepthByMeasure` is undefined for
            an agent.
        """
        depth = self.depth
        if isinstance(depth, DepthByMeasure):
            return depth.depths(market)
        if isinstance(depth, DepthBySide):
            return {
                i: depth.buyers if market.side(i) == "buyer" else depth.sellers
                for i in market.agents
            }
        if isinstance(depth, DepthByAgent):
            known = set(market.agents)
            for agent in depth.agents:
                if agent not in known:
                    raise ValueError(
                        f"depth for an agent that is not an agent of the market: {agent!r}"
                    )
            for agent in market.agents:
                if agent not in depth.agents:
                    raise ValueError(f"no depth for {agent!r}")
            return dict(depth.agents)
        return dict.fromkeys(market.agents, depth)
