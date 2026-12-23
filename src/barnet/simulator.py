"""The simulator: a run played period by period, recorded as events (``design/05 §3``).

Each period the market protocol draws a **proposer** (from the run's ``"proposers"``
random stream), she chooses her **receiver**, and the bilateral protocol runs the
**encounter**; a trade replaces both traders by **replicas**. The agents and protocols
are the evaluator's, so a period's outcome has exactly the probabilities the evaluator
computes. The loop calls the agents every period, which is what history-dependent
agents will need.

The **event log** keeps one row per period in columns (proposer, receiver, price, how
the period ended) and yields typed events in order: an idle period, or an offer with its
answer, then, on a trade, the trade and the two replacements. Replacements are not
stored: under exact replicas they follow from the trade. A replacement policy that
changes agents (PLAN track F) will add a column for them.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import numpy.typing as npt

from barnet.arithmetic import FLOAT
from barnet.protocols.random_proposer import encounter, sample_proposers
from barnet.protocols.take_it_or_leave_it import bargain
from barnet.rng import stream
from barnet.run_config import RunConfig


class PeriodEnd(IntEnum):
    """How a period ended: no offer, a rejected offer, or a trade."""

    IDLE = 0
    REJECTED = 1
    TRADED = 2


@dataclass(frozen=True)
class IdleEvent:
    """A period in which the proposer made no offer.

    Parameters
    ----------
    period
        The period, from 0.
    proposer
        The agent chosen to propose.
    """

    period: int
    proposer: str


@dataclass(frozen=True)
class OfferEvent:
    """An offer from ``proposer`` to ``receiver`` at ``price``, and its answer.

    Parameters
    ----------
    period
        The period, from 0.
    proposer
        The agent making the offer.
    receiver
        The agent receiving it.
    price
        The price offered.
    accepted
        Whether the receiver accepted it.
    """

    period: int
    proposer: str
    receiver: str
    price: float
    accepted: bool


@dataclass(frozen=True)
class TradeEvent:
    """An accepted offer: ``buyer`` paid ``seller`` the ``price``.

    Parameters
    ----------
    period
        The period, from 0.
    buyer
        The buyer.
    seller
        The seller.
    price
        The transaction price.
    """

    period: int
    buyer: str
    seller: str
    price: float


@dataclass(frozen=True)
class ReplacementEvent:
    """A trader replaced by her replica after a trade.

    Parameters
    ----------
    period
        The period, from 0.
    agent
        The agent replaced.
    """

    period: int
    agent: str


type Event = IdleEvent | OfferEvent | TradeEvent | ReplacementEvent


@dataclass(frozen=True, eq=False)
class EventLog:
    """The events of a simulated run, one row per period.

    Parameters
    ----------
    agents
        The market's agents, in order.
    buyers
        The agents that are buyers.
    proposer
        Each period's proposer, as an index into ``agents``.
    receiver
        Each period's receiver, as an index into ``agents``; -1 in idle periods.
    price
        Each period's offer; NaN without one.
    outcome
        How each period ended, a :class:`PeriodEnd` value.
    """

    agents: tuple[str, ...]
    buyers: frozenset[str]
    proposer: npt.NDArray[np.intp]
    receiver: npt.NDArray[np.intp]
    price: npt.NDArray[np.float64]
    outcome: npt.NDArray[np.int8]

    @property
    def periods(self) -> int:
        """The number of periods."""
        return len(self.outcome)

    def __iter__(self) -> Iterator[Event]:
        """Yield the events in order."""
        for t in range(self.periods):
            proposer = self.agents[int(self.proposer[t])]
            if self.outcome[t] == PeriodEnd.IDLE:
                yield IdleEvent(t, proposer)
                continue
            receiver = self.agents[int(self.receiver[t])]
            price = float(self.price[t])
            accepted = bool(self.outcome[t] == PeriodEnd.TRADED)
            yield OfferEvent(t, proposer, receiver, price, accepted)
            if accepted:
                buyer, seller = (
                    (proposer, receiver) if proposer in self.buyers else (receiver, proposer)
                )
                yield TradeEvent(t, buyer, seller, price)
                yield ReplacementEvent(t, buyer)
                yield ReplacementEvent(t, seller)

    def same_history(self, other: "EventLog") -> bool:
        """Return whether both logs record the same market and the same periods.

        Parameters
        ----------
        other
            Another log.

        Returns
        -------
        bool
            Whether the markets and every period agree.
        """
        return (
            self.agents == other.agents
            and np.array_equal(self.proposer, other.proposer)
            and np.array_equal(self.receiver, other.receiver)
            and np.array_equal(self.price, other.price, equal_nan=True)
            and np.array_equal(self.outcome, other.outcome)
        )


def simulate(run: RunConfig, run_seed: int, periods: int, chain: int | None = None) -> EventLog:
    """Play the run configured by ``run`` with seed ``run_seed`` for ``periods`` periods.

    The market is built from ``run_seed``. Proposers come from the run's ``"proposers"``
    stream, or, for chain j of a multi-chain run, from its
    ``"proposers/chain-j"`` stream: chains play one market and share no randomness.
    The draws of a shorter run are a prefix of a longer run's, so a run can be extended
    in stages.

    Parameters
    ----------
    run
        The run configuration; its arithmetic must be float.
    run_seed
        The seed for the run's random draws.
    periods
        The number of periods to play, positive.
    chain
        The chain's index in a multi-chain run, or ``None`` for a single chain.

    Returns
    -------
    EventLog
        The events of the run, one row per period.

    Raises
    ------
    ValueError
        If ``periods`` is not positive, ``chain`` is negative, or the run asks for exact
        arithmetic (a sampled history gains nothing from it).

    Examples
    --------
    >>> from barnet import RunConfig, talamas_w
    >>> run = RunConfig.model_validate({
    ...     "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...     "population": {"kind": "local_talamas", "depth": 1},
    ... })
    >>> from barnet import simulate
    >>> from barnet.metrics import Outcome, rates
    >>> log = simulate(run, run_seed=0, periods=1000)
    >>> len(log.outcome)
    1000
    >>> rates(Outcome.of_log(run.market.build(run_seed=0), log)).trade  # seed 0's draw
    0.819

    The evaluator's exact trade mass for this run is 0.8.
    """
    if chain is not None and chain < 0:
        raise ValueError(f"a chain index must be non-negative, got {chain}")
    if periods < 1:
        raise ValueError(f"a simulation needs at least one period, got {periods}")
    if run.arithmetic != "float":
        raise ValueError("simulations run in floating point; set arithmetic to 'float'")
    market = run.market.build(run_seed)
    agents = run.population.build(market, FLOAT)
    index = {agent: i for i, agent in enumerate(market.agents)}
    name = "proposers" if chain is None else f"proposers/chain-{chain}"
    proposers = sample_proposers(market, stream(run_seed, name), periods)
    receivers = np.full(periods, -1, dtype=np.intp)
    prices = np.full(periods, np.nan)
    outcomes = np.zeros(periods, dtype=np.int8)
    for t in range(periods):
        started = encounter(agents, market.agents[int(proposers[t])])
        if started is None:
            continue
        offer = bargain(agents, started)
        receivers[t] = index[started.receiver]
        prices[t] = offer.price
        outcomes[t] = PeriodEnd.TRADED if offer.accepted else PeriodEnd.REJECTED
        # Exact replicas: a trader's replica is the same stationary agent, so nothing changes.
    return EventLog(
        agents=market.agents,
        buyers=frozenset(market.buyers),
        proposer=proposers,
        receiver=receivers,
        price=prices,
        outcome=outcomes,
    )
