"""The exact evaluator: the outcome distribution of a period (``design/05 §1.2``).

With replicas and stationary, deterministic agents, every period is independent and
identically distributed. A period's outcome depends only on who is drawn as proposer,
so its distribution is the mixture, weighted by proposer probability, of each
proposer's offer and its answer. No sampling is needed.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, overload

from barnet.agents import Agent, Population
from barnet.arithmetic import EXACT, FLOAT, Numbers
from barnet.exact import Arithmetic
from barnet.market import BuyerSellerMarket
from barnet.protocols.random_proposer import proposer_draws
from barnet.protocols.take_it_or_leave_it import Offer, bargain
from barnet.run_config import RunConfig

__all__ = [
    "Offer",
    "PeriodOutcomeDistribution",
    "PriceAtom",
    "TransactionPriceDistribution",
    "evaluate",
    "evaluate_agents",
    "evaluate_market",
]


@dataclass(frozen=True)
class PriceAtom[N: (float, Fraction)]:
    """A transaction price and its weight in the transaction price distribution.

    Parameters
    ----------
    price
        The transaction price.
    weight
        Its probability among trades.
    """

    price: N
    weight: N


@dataclass(frozen=True)
class TransactionPriceDistribution[N: (float, Fraction)]:
    """Accepted offers, weighted by proposer probability and renormalized over trades.

    ``atoms`` are in increasing price, with equal prices merged; the weights sum to 1.
    ``mean`` and ``variance`` are the distribution's moments. With no trade there are no
    atoms, and the moments are ``None``.

    Parameters
    ----------
    atoms
        The prices and their weights.
    mean
        The mean price, or ``None`` with no trade.
    variance
        The price variance, or ``None`` with no trade.
    """

    atoms: tuple[PriceAtom[N], ...]
    mean: N | None
    variance: N | None


@dataclass(frozen=True)
class PeriodOutcomeDistribution[N: (float, Fraction)]:
    """How a period ends, exactly, and the transaction prices it produces (D-T4).

    ``offers`` gives each agent's offer as proposer, or ``None`` if she makes none. The
    trade, rejection and idle masses are the probabilities that a period ends in a
    trade, a rejected offer, or no offer; they sum to 1 (exactly, in exact mode).
    Numbers are floats, or fractions in exact mode.

    Parameters
    ----------
    offers
        Each agent's offer as proposer, by id.
    trade_mass
        The probability that the period ends in a trade.
    rejection_mass
        The probability that it ends in a rejected offer.
    idle_mass
        The probability that no offer is made.
    transaction_prices
        The distribution of transaction prices.
    """

    offers: Mapping[str, Offer[N] | None]
    trade_mass: N
    rejection_mass: N
    idle_mass: N
    transaction_prices: TransactionPriceDistribution[N]


def evaluate(
    run: RunConfig, run_seed: int
) -> PeriodOutcomeDistribution[float] | PeriodOutcomeDistribution[Fraction]:
    """Evaluate the run configured by ``run`` with seed ``run_seed``, in its arithmetic.

    Parameters
    ----------
    run
        The run configuration: market, population and arithmetic.
    run_seed
        The seed for the run's random draws (network, types, agents).

    Returns
    -------
    PeriodOutcomeDistribution
        The period's outcome, with floats or, in exact mode, fractions.

    Examples
    --------
    >>> from barnet import RunConfig, talamas_w
    >>> run = RunConfig.model_validate({
    ...     "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...     "population": {"kind": "local_talamas", "depth": 1},
    ... })
    >>> from barnet import evaluate
    >>> outcome = evaluate(run, run_seed=0)
    >>> round(outcome.trade_mass, 6), round(outcome.rejection_mass, 6)
    (0.8, 0.2)

    In exact arithmetic the masses are fractions:

    >>> evaluate(run.model_copy(update={"arithmetic": "exact"}), run_seed=0).trade_mass
    Fraction(4, 5)
    """
    market = run.market.build(run_seed)
    if run.arithmetic == "exact":
        return evaluate_market(market, run.population, arithmetic="exact")
    return evaluate_market(market, run.population)


@overload
def evaluate_market(
    market: BuyerSellerMarket, population: Population, arithmetic: Literal["float"] = "float"
) -> PeriodOutcomeDistribution[float]: ...
@overload
def evaluate_market(
    market: BuyerSellerMarket, population: Population, arithmetic: Literal["exact"]
) -> PeriodOutcomeDistribution[Fraction]: ...
def evaluate_market(
    market: BuyerSellerMarket, population: Population, arithmetic: Arithmetic = "float"
) -> PeriodOutcomeDistribution[float] | PeriodOutcomeDistribution[Fraction]:
    """Evaluate ``population`` playing in an already built ``market``.

    This is what :func:`evaluate` does after building the market; it also takes
    markets that configurations cannot yet describe, such as heterogeneous discount
    factors or proposer probabilities.

    Parameters
    ----------
    market
        The market, already built.
    population
        The agents' strategies.
    arithmetic
        ``"float"`` or ``"exact"`` (fractions).

    Returns
    -------
    PeriodOutcomeDistribution
        The period's outcome, in the chosen arithmetic.
    """
    if arithmetic == "exact":
        return _evaluate(market, population, EXACT)
    return _evaluate(market, population, FLOAT)


def _evaluate[N: (float, Fraction)](
    market: BuyerSellerMarket, population: Population, numbers: Numbers[N]
) -> PeriodOutcomeDistribution[N]:
    return evaluate_agents(market, population.build(market, numbers), numbers)


def evaluate_agents[N: (float, Fraction)](
    market: BuyerSellerMarket, agents: Mapping[str, Agent[N]], numbers: Numbers[N]
) -> PeriodOutcomeDistribution[N]:
    """Evaluate agents already built for ``market``, in the arithmetic of ``numbers``.

    This is what :func:`evaluate_market` does after building the population's agents;
    it lets a caller keep the agents (the agent table reads their cutoffs).

    Parameters
    ----------
    market
        The market, already built.
    agents
        Every agent of the market, by id, built in the arithmetic of ``numbers``.
    numbers
        ``FLOAT`` or ``EXACT`` (``barnet.arithmetic``).

    Returns
    -------
    PeriodOutcomeDistribution
        The period's outcome, in that arithmetic.
    """
    q = numbers.proposer_probabilities(market)
    offers: dict[str, Offer[N] | None] = {}
    trades: dict[N, list[N]] = {}
    rejected: list[N] = []
    idle: list[N] = []
    for draw in proposer_draws(market, agents, q):
        if draw.encounter is None:
            offers[draw.proposer] = None
            idle.append(draw.probability)
            continue
        offer = bargain(agents, draw.encounter)
        offers[draw.proposer] = offer
        if offer.accepted:
            trades.setdefault(offer.price, []).append(draw.probability)
        else:
            rejected.append(draw.probability)
    trade_mass = numbers.total(p for masses in trades.values() for p in masses)
    atoms = tuple(
        PriceAtom(price, numbers.total(masses) / trade_mass)
        for price, masses in sorted(trades.items())
    )
    return PeriodOutcomeDistribution(
        offers=offers,
        trade_mass=trade_mass,
        rejection_mass=numbers.total(rejected),
        idle_mass=numbers.total(idle),
        transaction_prices=_distribution(atoms, numbers),
    )


def _distribution[N: (float, Fraction)](
    atoms: tuple[PriceAtom[N], ...], numbers: Numbers[N]
) -> TransactionPriceDistribution[N]:
    if not atoms:
        return TransactionPriceDistribution(atoms, None, None)
    mean = numbers.total(atom.weight * atom.price for atom in atoms)
    variance = numbers.total(atom.weight * (atom.price - mean) ** 2 for atom in atoms)
    return TransactionPriceDistribution(atoms, mean, variance)
