"""The take-it-or-leave-it bilateral protocol, decision D-T1.

The proposer makes one offer; the receiver accepts, and they trade at that price (both
are replaced by **replicas**), or rejects, and both stay.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from barnet.agents import Agent
from barnet.protocols.random_proposer import Encounter


@dataclass(frozen=True)
class Offer[N: (float, Fraction)]:
    """An offer to ``receiver`` at ``price``, and whether the receiver accepted it.

    Parameters
    ----------
    receiver
        The agent the offer is made to.
    price
        The price offered.
    accepted
        Whether the receiver accepts it.
    """

    receiver: str
    price: N
    accepted: bool


def bargain[N: (float, Fraction)](
    agents: Mapping[str, Agent[N]], encounter: Encounter
) -> Offer[N]:
    """Run one encounter: the proposer's offer and the receiver's answer."""
    price = agents[encounter.proposer].offer(encounter.receiver)
    return Offer(encounter.receiver, price, agents[encounter.receiver].accepts(price))
