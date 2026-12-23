"""Market configurations: everything needed to build a market from a run seed."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from barnet.components import Component
from barnet.market import BuyerSellerMarket
from barnet.rng import stream
from barnet.sides import AsBuilt, SidesRule, sides_rules
from barnet.topologies import Topology, topologies
from barnet.type_assignments import TypeAssignment, type_assignments


class BreakdownCost(Component):
    """The fixed costs of a rejected offer: c^pro to its proposer, c^app to the approached.

    Both are common to every agent in the role, common knowledge and anticipated
    (``design/01`` §8; decided 2026-12-18). With both 0, the default, the protocol is
    the baseline's. A positive approached cost needs a positive proposer cost: with
    c^pro = 0 an agent could make an offer she knows is rejected at no cost to herself.

    Parameters
    ----------
    proposer
        The proposer cost c^pro, paid by the proposer of a rejected offer; finite and
        at least 0.
    approached
        The approached cost c^app, paid by the agent who rejects it; finite and at
        least 0, and 0 unless ``proposer`` is positive.

    Raises
    ------
    ValueError
        If a cost is negative or not finite, or ``approached`` is positive while
        ``proposer`` is 0.
    """

    proposer: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    approached: float = Field(default=0.0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.approached > 0 and self.proposer == 0:
            raise ValueError(
                f"the proposer cost must be positive when the approached cost is "
                f"(got approached {self.approached}, proposer 0)"
            )
        return self

    @property
    def positive(self) -> bool:
        """Whether either cost is positive."""
        return self.proposer > 0 or self.approached > 0


class MarketConfig(Component):
    """A buyer-seller market configuration: topology, type assignment, discount factor.

    ``kind`` names the market model, so stored configurations stay valid when other
    kinds of market are added (decision D-E6). Proposer probabilities are uniform.

    Parameters
    ----------
    kind
        The market model; ``"buyer_seller"``, the only one so far.
    schema_version
        The configuration schema's version, for stored configurations.
    topology
        Who can trade with whom: a registered topology component.
    types
        How buyers' values and sellers' costs are assigned: a registered type
        assignment.
    sides
        How the network's agents become buyers and sellers: a registered sides rule. The
        default, ``as_built``, keeps a two-sided network's sides, 2-colors a bipartite
        one, and refuses a network with an odd cycle (``barnet.sides``).
    delta
        The common discount factor per period, in (0, 1).
    breakdown_cost
        The costs of a rejected offer; none by default. Always in the configuration's
        dump, so axes and sampled parameters find ``breakdown_cost.proposer`` and
        ``breakdown_cost.approached`` from any base.

    Examples
    --------
    A cycle of three buyers and three sellers with uniformly drawn types:

    >>> from barnet import MarketConfig
    >>> config = MarketConfig.model_validate({
    ...     "topology": {"kind": "cycle", "m": 3},
    ...     "types": {"kind": "uniform"},
    ...     "delta": 0.9,
    ... })
    >>> market = config.build(run_seed=1)
    >>> len(market.buyers), len(market.links)
    (3, 6)
    """

    kind: Literal["buyer_seller"] = "buyer_seller"
    schema_version: Literal[1] = 1
    topology: Annotated[Topology, topologies]
    types: Annotated[TypeAssignment, type_assignments]
    sides: Annotated[SidesRule, sides_rules] = AsBuilt()
    delta: float = Field(gt=0, lt=1, description="Common discount factor per period.")
    breakdown_cost: BreakdownCost = BreakdownCost()

    def build(self, run_seed: int) -> BuyerSellerMarket:
        """Build the market of the run with seed ``run_seed``.

        The topology draws from the run's ``"topology"`` stream, the sides rule from its
        ``"sides"`` stream and the type assignment from its ``"types"`` stream
        (``barnet.rng``).

        Parameters
        ----------
        run_seed
            The run seed.

        Returns
        -------
        BuyerSellerMarket
            The market, with the configured delta for every agent and the configured
            breakdown costs.
        """
        built = self.topology.build_counted(stream(run_seed, "topology"))
        sides = self.sides.build(built.network, stream(run_seed, "sides"))
        network = sides.network
        types = self.types.build(network, stream(run_seed, "types"))
        delta = dict.fromkeys(network.agents, self.delta)
        return BuyerSellerMarket(
            network,
            types.v,
            types.c,
            delta,
            dropped_links=sides.dropped,
            erased_links=built.erased,
            proposer_cost=self.breakdown_cost.proposer,
            approached_cost=self.breakdown_cost.approached,
        )
