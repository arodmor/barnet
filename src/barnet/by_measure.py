"""Agents tied to network position: types and depths by an agent-level measure.

Two components let a market's agents depend on where they sit in the network:

- the ``by_measure`` type assignment (:class:`MeasureTypes`) couples each side's types to
  an agent-level measure (``barnet.network_measures``) through a Gaussian copula with a
  correlation per side;
- :class:`DepthByMeasure`, a depth setting of the ``local_talamas`` population, gives
  each agent the depth of her measure's quantile bin, within her side or among all
  agents.

Together with the two-sided families they declare markets such as "sellers have higher
degree and higher k than buyers".
"""

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Self, override

import numpy as np
from pydantic import Field, model_validator
from scipy.stats import norm

from barnet.components import Component
from barnet.local_models import Depth
from barnet.market import BipartiteNetwork, BuyerSellerMarket, Network
from barnet.network_measures import AgentMeasure, agent_measures
from barnet.type_assignments import Bounds, TypeAssignment, Types, UniformTypes, type_assignments

__all__ = ["DepthByMeasure", "MeasureTypes", "QuantileBins", "defined_values"]

#: The centered rank scores of n agents are the normal quantiles at (i + 1/2) / n.
HALF = 0.5
#: A side needs this many agents to have ranks to couple.
FEWEST_RANKED = 2


def defined_values(network: Network, measure: AgentMeasure, purpose: str) -> dict[str, float]:
    """Return every agent's value of ``measure``, refusing an agent where it is undefined.

    Parameters
    ----------
    network
        The network to measure.
    measure
        An agent-level measure.
    purpose
        What the values are for, to complete the message ("rank the agents ...").

    Returns
    -------
    dict of str to float
        Each agent's value, by id.

    Raises
    ------
    ValueError
        If the measure is undefined (``None``) for an agent.
    """
    values = measure.values(network)
    defined: dict[str, float] = {}
    for agent in network.agents:
        value = values[agent]
        if value is None:
            raise ValueError(
                f"the measure {measure.column()!r} is undefined for agent {agent!r}, "
                f"so it cannot {purpose}"
            )
        defined[agent] = float(value)
    return defined


def _couple(
    draws: Mapping[str, float],
    agents: Sequence[str],
    r: float,
    bounds: Bounds,
    values: Mapping[str, float],
    ties: Mapping[str, float],
) -> dict[str, float]:
    """Reassign one side's draws so that their ranks follow a Gaussian copula with ``values``.

    Each agent's latent score is r * s + sqrt(1 - r^2) * e, where s is the standardized
    normal score of her measure's rank (ties broken by ``ties``) and e the normal
    quantile of her own draw; the side's sorted draws are then dealt out in the order of
    the latent scores. The draws themselves never change, so the marginal distribution
    is the uniform one and r = 0 gives each agent her own draw.
    """
    n = len(agents)
    if r == 0 or n < FEWEST_RANKED:
        return {agent: draws[agent] for agent in agents}
    order = sorted(agents, key=lambda agent: (values[agent], ties[agent]))
    raw = norm.ppf((np.arange(n) + HALF) / n)
    scores = raw / math.sqrt(float(np.mean(raw**2)))
    score = {agent: float(scores[i]) for i, agent in enumerate(order)}
    low, high = bounds
    noise_weight = math.sqrt(max(0.0, 1.0 - r * r))
    latent: dict[str, float] = {}
    for agent in agents:
        own = float(norm.ppf((draws[agent] - low) / (high - low))) if noise_weight else 0.0
        latent[agent] = r * score[agent] + noise_weight * own
    dealt = sorted(agents, key=lambda agent: (latent[agent], ties[agent]))
    sorted_draws = sorted(draws[agent] for agent in agents)
    return {agent: sorted_draws[i] for i, agent in enumerate(dealt)}


@type_assignments.register
class MeasureTypes(TypeAssignment):
    """Uniform types coupled to an agent-level measure, by a Gaussian copula per side.

    The draws are those of ``uniform`` with the same ranges, from the same stream, in
    the same order; a side's draws are then dealt out so that their ranks follow a
    Gaussian copula with correlation ``buyer_r`` (``seller_r``) with the ranks of the
    measure. Ties in the measure are broken by the types stream, after the draws. So
    r = 0 reproduces ``uniform`` exactly, varying r reuses the same draws, and types stay
    continuous (D-T5). Spearman's rank correlation of types and measure is about
    (6 / pi) asin(r / 2).

    Parameters
    ----------
    kind
        The component's registered name, ``"by_measure"``.
    measure
        The agent-level measure the types follow.
    buyer_r
        The copula correlation of buyers' values with the measure, in [-1, 1].
    seller_r
        The copula correlation of sellers' costs with the measure, in [-1, 1].
    v_range
        The (low, high) bounds of buyers' values.
    c_range
        The (low, high) bounds of sellers' costs.

    Raises
    ------
    ValueError
        If a range is not finite with low < high; from :meth:`build`, if a correlation is
        not 0 and the measure is undefined for an agent.

    Examples
    --------
    With r = 0 the types are exactly ``uniform``'s:

    >>> import numpy as np
    >>> from barnet import CycleTopology
    >>> from barnet.registries import type_assignments
    >>> cycle = CycleTopology(m=4).build(np.random.default_rng(0))
    >>> uniform = type_assignments.validate({"kind": "uniform"})
    >>> by_degree = type_assignments.validate(
    ...     {"kind": "by_measure", "measure": {"kind": "degree"}}
    ... )
    >>> by_degree.build(cycle, np.random.default_rng(1)) == uniform.build(
    ...     cycle, np.random.default_rng(1)
    ... )
    True
    """

    kind: Literal["by_measure"] = "by_measure"
    measure: Annotated[AgentMeasure, agent_measures]
    buyer_r: float = Field(default=0.0, ge=-1, le=1)
    seller_r: float = Field(default=0.0, ge=-1, le=1)
    v_range: Bounds = (0.0, 1.0)
    c_range: Bounds = (0.0, 1.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        UniformTypes(v_range=self.v_range, c_range=self.c_range)
        return self

    @override
    def build(self, network: BipartiteNetwork, rng: np.random.Generator) -> Types:
        draws = UniformTypes(v_range=self.v_range, c_range=self.c_range).build(network, rng)
        if self.buyer_r == 0 and self.seller_r == 0:
            return draws
        ties = dict(zip(network.agents, rng.random(network.n).tolist(), strict=True))
        values = defined_values(network, self.measure, "couple types to it")
        return Types(
            v=_couple(draws.v, network.buyers, self.buyer_r, self.v_range, values, ties),
            c=_couple(draws.c, network.sellers, self.seller_r, self.c_range, values, ties),
        )


class QuantileBins(Component):
    """Quantile cut points and a depth per bin.

    An agent's quantile is the share of her group whose measure is strictly below hers,
    so equal values share a quantile; her bin is the number of cut points at or below
    it.

    Parameters
    ----------
    cuts
        The cut points, increasing, strictly between 0 and 1.
    depths
        One depth per bin, one more than the cut points; ``None`` is k = infinity.
    """

    cuts: tuple[float, ...] = ()
    depths: tuple[Depth, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if len(self.depths) != len(self.cuts) + 1:
            raise ValueError("give one depth more than cuts: one depth per bin")
        if any(not 0 < cut < 1 for cut in self.cuts):
            raise ValueError(f"cut points must lie strictly between 0 and 1, got {self.cuts}")
        if any(a >= b for a, b in zip(self.cuts, self.cuts[1:], strict=False)):
            raise ValueError(f"cut points must be increasing, got {self.cuts}")
        return self

    def assign(self, values: Mapping[str, float]) -> dict[str, int | None]:
        """Return each agent's depth from her quantile among ``values``.

        Parameters
        ----------
        values
            The group's measure values, by agent.

        Returns
        -------
        dict of str to int or None
            Each agent's depth.
        """
        ordered = np.sort(np.fromiter(values.values(), dtype=float, count=len(values)))
        depths: dict[str, int | None] = {}
        for agent, value in values.items():
            below = int(np.searchsorted(ordered, value, side="left")) / len(ordered)
            depths[agent] = self.depths[sum(1 for cut in self.cuts if cut <= below)]
        return depths


class DepthByMeasure(Component):
    """Depths by an agent-level measure: the depth of each agent's quantile bin.

    Give ``bins`` to bin all agents together, or ``buyers`` and ``sellers`` to bin each
    side among itself. Agents with equal values get equal depths, so the assignment is
    deterministic.

    Parameters
    ----------
    measure
        The agent-level measure.
    bins
        The bins for all agents together.
    buyers
        The buyers' bins (with ``sellers``).
    sellers
        The sellers' bins (with ``buyers``).

    Raises
    ------
    ValueError
        Unless exactly ``bins``, or both ``buyers`` and ``sellers``, are given; from
        :meth:`depths`, if the measure is undefined for an agent.
    """

    measure: Annotated[AgentMeasure, agent_measures]
    bins: QuantileBins | None = None
    buyers: QuantileBins | None = None
    sellers: QuantileBins | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        per_side = (self.buyers is not None, self.sellers is not None)
        if not (
            (self.bins is not None and per_side == (False, False))
            or (self.bins is None and per_side == (True, True))
        ):
            raise ValueError("give bins, or both buyers and sellers")
        return self

    def depths(self, market: BuyerSellerMarket) -> dict[str, int | None]:
        """Return every agent's depth in ``market``.

        Parameters
        ----------
        market
            The market the agents play in.

        Returns
        -------
        dict of str to int or None
            Each agent's depth, by id; ``None`` is k = infinity.
        """
        values = defined_values(market.network, self.measure, "bin the agents by depth")
        depths: dict[str, int | None] = {}
        groups = (
            (market.agents, self.bins),
            (market.buyers, self.buyers),
            (market.sellers, self.sellers),
        )
        for agents, bins in groups:
            if bins is not None:
                depths |= bins.assign({agent: values[agent] for agent in agents})
        return {agent: depths[agent] for agent in market.agents}
