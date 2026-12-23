"""The random-proposer market protocol of Talamàs (2019), decision D-T1.

Each period one agent is drawn as **proposer** with her **proposer probability** q_i,
and she chooses her **receiver** (or makes no offer, an idle period). The evaluator
enumerates the draws (:func:`proposer_draws`); the simulator samples them
(:func:`sample_proposers`).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.typing as npt

from barnet.agents import Agent
from barnet.market import BuyerSellerMarket


@dataclass(frozen=True)
class Encounter:
    """A proposer and the receiver she chose."""

    proposer: str
    receiver: str


@dataclass(frozen=True)
class ProposerDraw[N: (float, Fraction)]:
    """One possible start of a period: ``proposer`` is drawn with ``probability``.

    ``encounter`` is ``None`` when she makes no offer.
    """

    proposer: str
    probability: N
    encounter: Encounter | None


def proposer_draws[N: (float, Fraction)](
    market: BuyerSellerMarket, agents: Mapping[str, Agent[N]], q: Mapping[str, N]
) -> tuple[ProposerDraw[N], ...]:
    """Enumerate the period's proposer draws, in market agent order, with probabilities ``q``."""
    return tuple(ProposerDraw(i, q[i], encounter(agents, i)) for i in market.agents)


def encounter[N: (float, Fraction)](
    agents: Mapping[str, Agent[N]], proposer: str
) -> Encounter | None:
    """Return the encounter ``proposer`` starts: her chosen receiver, or None (idle)."""
    receiver = agents[proposer].choose_receiver()
    return None if receiver is None else Encounter(proposer, receiver)


def sample_proposers(
    market: BuyerSellerMarket, rng: np.random.Generator, periods: int
) -> npt.NDArray[np.intp]:
    """Draw the proposer of each of ``periods`` periods, as indices into ``market.agents``.

    In this protocol proposers are independent across periods and of history, each drawn
    with her proposer probability, so drawing them all at once is the same as drawing
    them period by period. A protocol whose draws depend on the state (entry and exit,
    PLAN track F; other protocols, tracks A and E) will draw period by period instead;
    the market-protocol interface is extracted when that second protocol arrives.
    """
    q = np.array([market.q[i] for i in market.agents])
    return rng.choice(market.n, size=periods, p=q)
