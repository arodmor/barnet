"""Metrics of runs, computed alike from event logs and from exact evaluations.

Every metric reads an :class:`Outcome`: what each proposer did and how often (the exact
masses of an evaluation, or the frequencies of a simulated log), with the market it
happened in. A metric is a plain function of an outcome, so adding one is adding a
function. So is adding a **submarket partition**: a function from an outcome to groups
of agents.

Two partitions are built (decided 2026-11-28): the run's **trade network**, the
connected components of who traded with whom (emergent), and Talamàs's **limit
submarkets** of the true market (a fixed reference; ``barnet.talamas.solve_limit``).
With trade shares as weights the variance of transaction prices splits into a part
within submarkets and a part across them, Var = W + B (the law of total variance).
"""

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from barnet.clustering import estimated_k, optimal_segmentation
from barnet.evaluator import PeriodOutcomeDistribution, evaluate
from barnet.market import BuyerSellerMarket
from barnet.rounding import tie_tolerance
from barnet.run_config import RunConfig
from barnet.simulator import EventLog, PeriodEnd
from barnet.talamas import solve_limit

__all__ = [
    "DEFAULT_TAU",
    "Decomposition",
    "GapDecomposition",
    "Outcome",
    "PriceClustering",
    "PriceGroup",
    "Rates",
    "Record",
    "agent_surplus",
    "breakdown_cost",
    "decompose",
    "dispersion_gap",
    "estimated_cluster_count",
    "gap_decomposition",
    "limit_submarkets",
    "partition_named",
    "partition_names",
    "price_clustering",
    "price_clusters",
    "price_mean",
    "price_variance",
    "rates",
    "register_partition",
    "trade_network",
    "wasserstein_1",
    "welfare",
]


@dataclass(frozen=True)
class Record:
    """One kind of period: ``proposer`` offers ``price`` to ``receiver`` (or nothing).

    Parameters
    ----------
    proposer
        The agent proposing.
    receiver
        The agent receiving the offer, or ``None`` with no offer.
    price
        The price offered, or ``None`` with no offer.
    accepted
        Whether the offer was accepted.
    weight
        The share of periods this kind of period takes up.
    """

    proposer: str
    receiver: str | None
    price: float | None
    accepted: bool
    weight: float


@dataclass(frozen=True)
class Outcome:
    """What happens in the periods of a run, with weights summing to 1.

    Parameters
    ----------
    market
        The market the run played.
    records
        Each kind of period, with its weight.
    """

    market: BuyerSellerMarket
    records: tuple[Record, ...]

    @classmethod
    def of_evaluation(
        cls,
        market: BuyerSellerMarket,
        evaluation: PeriodOutcomeDistribution[float] | PeriodOutcomeDistribution[Fraction],
    ) -> "Outcome":
        """Return the exact outcome of an evaluation: each proposer with her probability.

        Parameters
        ----------
        market
            The market evaluated.
        evaluation
            Its exact evaluation.

        Returns
        -------
        Outcome
            Each proposer's period, weighted by her probability.
        """
        records: list[Record] = []
        for i in market.agents:
            offer = evaluation.offers[i]
            if offer is None:
                records.append(Record(i, None, None, False, market.q[i]))
            else:
                records.append(
                    Record(i, offer.receiver, float(offer.price), offer.accepted, market.q[i])
                )
        return cls(market, tuple(records))

    @classmethod
    def of_run(cls, run: RunConfig, run_seed: int) -> "Outcome":
        """Return the exact outcome of the run ``run`` with seed ``run_seed``.

        The run is evaluated by :func:`barnet.evaluator.evaluate`, in its arithmetic; an
        exact evaluation's numbers become floats.

        Parameters
        ----------
        run
            The run configuration.
        run_seed
            The seed for the run's random draws.

        Returns
        -------
        Outcome
            The exact outcome, in floats.
        """
        return cls.of_evaluation(run.market.build(run_seed), evaluate(run, run_seed))

    @classmethod
    def of_log(cls, market: BuyerSellerMarket, log: EventLog) -> "Outcome":
        """Return the empirical outcome of a simulated log: each kind of period by frequency.

        Parameters
        ----------
        market
            The market simulated.
        log
            The simulated events.

        Returns
        -------
        Outcome
            Each kind of period, weighted by its frequency in the log.

        Raises
        ------
        ValueError
            If the log records a different market's agents.
        """
        if log.agents != market.agents:
            raise ValueError("the event log records a different market's agents")
        # One row per period: proposer, receiver, how it ended, price (0 when idle, so
        # that idle periods of one proposer share a row; NaN would never match itself).
        idle = log.outcome == PeriodEnd.IDLE
        rows = np.column_stack(
            (log.proposer, log.receiver, log.outcome, np.where(idle, 0.0, log.price))
        )
        kinds, counts = np.unique(rows, axis=0, return_counts=True)
        records: list[Record] = []
        for (p, r, code, price), count in zip(kinds.tolist(), counts.tolist(), strict=True):
            ended = PeriodEnd(int(code))
            records.append(
                Record(
                    proposer=log.agents[int(p)],
                    receiver=None if ended == PeriodEnd.IDLE else log.agents[int(r)],
                    price=None if ended == PeriodEnd.IDLE else float(price),
                    accepted=ended == PeriodEnd.TRADED,
                    weight=int(count) / log.periods,
                )
            )
        return cls(market, tuple(records))

    @property
    def trades(self) -> tuple[Record, ...]:
        """The records of accepted offers."""
        return tuple(r for r in self.records if r.accepted)

    @property
    def rejections(self) -> tuple[Record, ...]:
        """The records of rejected offers."""
        return tuple(r for r in self.records if r.receiver is not None and not r.accepted)

    def pair(self, record: Record) -> tuple[str, str]:
        """Return a trade's (buyer, seller).

        Parameters
        ----------
        record
            A trade's record.

        Returns
        -------
        tuple of (str, str)
            The trade's buyer and seller.

        Raises
        ------
        ValueError
            If ``record`` is an idle period, which has no trading pair.
        """
        if record.receiver is None:
            raise ValueError("an idle period has no trading pair")
        return self.market.link(record.proposer, record.receiver)


@dataclass(frozen=True)
class Rates:
    """The shares of periods that end in a trade, a rejection, or no offer.

    Parameters
    ----------
    trade
        The share of periods that end in a trade.
    rejection
        The share that end in a rejected offer.
    idle
        The share with no offer.
    """

    trade: float
    rejection: float
    idle: float


def rates(outcome: Outcome) -> Rates:
    """Return the trade, rejection and idle rates per period.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    Rates
        The trade, rejection and idle rates.
    """
    trade = math.fsum(r.weight for r in outcome.records if r.accepted)
    idle = math.fsum(r.weight for r in outcome.records if r.receiver is None)
    rejection = math.fsum(
        r.weight for r in outcome.records if r.receiver is not None and not r.accepted
    )
    return Rates(trade, rejection, idle)


@dataclass(frozen=True)
class _Moments:
    weight: float
    mean: float
    variance: float


def _moments(trades: tuple[Record, ...]) -> _Moments | None:
    """Return the total weight, mean and variance of the trades' prices (None without)."""
    total = math.fsum(r.weight for r in trades)
    if total == 0:
        return None
    mean = math.fsum(r.weight * trade_price(r) for r in trades) / total
    variance = math.fsum(r.weight * (trade_price(r) - mean) ** 2 for r in trades) / total
    return _Moments(total, mean, variance)


def trade_price(record: Record) -> float:
    """Return a trade's price (a trade always has one)."""
    if record.price is None:  # pragma: no cover  reason: trades always have a price
        raise ValueError("a trade without a price")
    return record.price


def price_mean(outcome: Outcome) -> float | None:
    """Return the mean transaction price (D-T4), or None without trades.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    float or None
        The mean transaction price, or ``None`` without trades.
    """
    moments = _moments(outcome.trades)
    return None if moments is None else moments.mean


def price_variance(outcome: Outcome) -> float | None:
    """Return the variance of transaction prices (D-T4), or None without trades.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    float or None
        The variance of transaction prices, or ``None`` without trades.
    """
    moments = _moments(outcome.trades)
    return None if moments is None else moments.variance


def dispersion_gap(outcome: Outcome, benchmark: Outcome) -> float:
    """Return Delta = Var(outcome) - Var(benchmark), e.g. depth k against full rationality.

    Parameters
    ----------
    outcome
        The outcome of a run.
    benchmark
        The outcome to compare against, e.g. under full rationality.

    Returns
    -------
    float
        The gap Delta.

    Raises
    ------
    ValueError
        If either outcome has no trades (its price variance is undefined).

    Examples
    --------
    >>> from barnet import RunConfig, talamas_w
    >>> run = RunConfig.model_validate({
    ...     "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...     "population": {"kind": "local_talamas", "depth": 1},
    ... })
    >>> from barnet import FullyRational
    >>> from barnet.metrics import Outcome, dispersion_gap
    >>> depth_1 = Outcome.of_run(run, run_seed=0)
    >>> rational_run = run.model_copy(update={"population": FullyRational()})
    >>> rational = Outcome.of_run(rational_run, run_seed=0)
    >>> round(dispersion_gap(depth_1, rational), 4)
    0.3348
    """
    a, b = price_variance(outcome), price_variance(benchmark)
    if a is None or b is None:
        raise ValueError("the dispersion gap needs trades in both outcomes")
    return a - b


def wasserstein_1(outcome: Outcome, reference: Outcome) -> float | None:
    """Return W1 between the two transaction price distributions, or None without trades.

    Each distribution weights its trades' prices by their shares of trades (D-T4). For
    distributions on the real line W1 is the integral of the absolute difference of
    their CDFs F and G, the L1 distance between them (Vallender 1973, Theory Probab.
    Appl. 18, 784-786), computed on the merged atoms. The atoms come from the outcome,
    so a simulated log works as well as an evaluation.

    Parameters
    ----------
    outcome
        The outcome of a run.
    reference
        The outcome to compare against.

    Returns
    -------
    float or None
        The distance W1, or ``None`` if either outcome has no trades.
    """
    first, second = _atoms(outcome), _atoms(reference)
    if not first or not second:
        return None
    prices = sorted(set(first) | set(second))
    f = g = 0.0
    terms: list[float] = []
    for low, high in itertools.pairwise(prices):
        f += first.get(low, 0.0)
        g += second.get(low, 0.0)
        terms.append(abs(f - g) * (high - low))
    return math.fsum(terms)


def _atoms(outcome: Outcome) -> dict[float, float]:
    """Return the transaction price distribution: price -> share of trades."""
    trades = outcome.trades
    mass = math.fsum(r.weight for r in trades)
    atoms: dict[float, float] = {}
    for r in trades:
        atoms[trade_price(r)] = atoms.get(trade_price(r), 0.0) + r.weight / mass
    return atoms


def welfare(outcome: Outcome) -> float:
    """Return welfare per period: gains from trade net of the breakdown costs paid.

    The gains from trade are the mean of v_b - c_s over periods. Each rejected offer
    costs c^pro + c^app (the market's ``proposer_cost`` and ``approached_cost``), so
    welfare subtracts :func:`breakdown_cost`. Without costs that is 0.0, and the value is
    the gains from trade exactly.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    float
        Welfare per period.
    """
    gains = math.fsum(r.weight * outcome.market.surplus(*outcome.pair(r)) for r in outcome.trades)
    return gains - breakdown_cost(outcome)


def breakdown_cost(outcome: Outcome) -> float:
    """Return the breakdown costs paid per period: (c^pro + c^app) times the rejection mass.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    float
        The costs paid per period; 0 in a market without costs.
    """
    market = outcome.market
    if not _has_costs(market):
        return 0.0
    cost = market.proposer_cost + market.approached_cost
    return math.fsum(r.weight * cost for r in outcome.rejections)


def agent_surplus(outcome: Outcome) -> Mapping[str, float]:
    """Return each agent's surplus per period, net of the breakdown costs she paid.

    A trade gives v - p to its buyer and p - c to its seller. A rejected offer costs its
    proposer c^pro and its receiver c^app. The surpluses sum to :func:`welfare` up to
    floating-point rounding.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    Mapping of str to float
        Each agent's surplus per period, by id.
    """
    market = outcome.market
    gains = dict.fromkeys(market.agents, 0.0)
    for r in outcome.trades:
        buyer, seller = outcome.pair(r)
        price = trade_price(r)
        gains[buyer] += r.weight * (market.v[buyer] - price)
        gains[seller] += r.weight * (price - market.c[seller])
    if _has_costs(market):
        for r in outcome.rejections:
            buyer, seller = outcome.pair(r)
            receiver = seller if r.proposer == buyer else buyer
            gains[r.proposer] -= r.weight * market.proposer_cost
            gains[receiver] -= r.weight * market.approached_cost
    return gains


def _has_costs(market: BuyerSellerMarket) -> bool:
    return market.proposer_cost > 0 or market.approached_cost > 0


type Partition = Callable[[Outcome], tuple[frozenset[str], ...]]

_partitions: dict[str, Partition] = {}


def register_partition(name: str) -> Callable[[Partition], Partition]:
    """Register a submarket partition under ``name`` (function decorator).

    Parameters
    ----------
    name
        The partition's name, for configurations.

    Returns
    -------
    Callable
        The decorator, which returns the function unchanged.

    Raises
    ------
    ValueError
        If another partition is already registered under ``name``.
    """

    def register(partition: Partition) -> Partition:
        if name in _partitions:
            raise ValueError(f"partition {name!r} is already registered")
        _partitions[name] = partition
        return partition

    return register


def partition_names() -> tuple[str, ...]:
    """Return the names of the registered submarket partitions, sorted.

    Returns
    -------
    tuple of str
        The registered names.
    """
    return tuple(sorted(_partitions))


def partition_named(name: str) -> Partition:
    """Return the submarket partition registered under ``name``.

    Parameters
    ----------
    name
        A registered partition's name.

    Returns
    -------
    Partition
        The partition: a function from an outcome to groups of agents.

    Raises
    ------
    ValueError
        If no partition has that name; the message lists the known ones.
    """
    if name not in _partitions:
        raise ValueError(
            f"unknown partition {name!r}; known partitions: {list(partition_names())}"
        )
    return _partitions[name]


@register_partition("trade_network")
def trade_network(outcome: Outcome) -> tuple[frozenset[str], ...]:
    """Return the components of who trades with whom; agents who never trade stand alone.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    tuple of frozenset of str
        The partition's groups of agents.
    """
    root = {agent: agent for agent in outcome.market.agents}

    def find(i: str) -> str:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for r in outcome.trades:
        buyer, seller = outcome.pair(r)
        root[find(buyer)] = find(seller)
    groups: dict[str, set[str]] = {}
    for agent in outcome.market.agents:
        groups.setdefault(find(agent), set()).add(agent)
    return tuple(sorted((frozenset(g) for g in groups.values()), key=sorted))


@register_partition("limit_submarkets")
def limit_submarkets(outcome: Outcome) -> tuple[frozenset[str], ...]:
    """Return Talamàs's delta -> 1 submarkets of the true market; dummies stand alone.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    tuple of frozenset of str
        The partition's groups of agents.

    Raises
    ------
    ValueError
        If the market's discount factors or proposer probabilities differ across agents:
        the limit decomposition is defined only for a common delta and uniform q.
    """
    decomposition = solve_limit(outcome.market)
    groups = [frozenset(s.agents) for s in decomposition.submarkets]
    groups += [frozenset({agent}) for agent in decomposition.dummies]
    return tuple(sorted(groups, key=sorted))


#: The default ``tau``, the share of variance below which K clusters are accepted.
#:
#: The price-cluster partition and the recovery metric use it.
DEFAULT_TAU = 0.05


@dataclass(frozen=True)
class PriceClustering:
    """Trading agents' price clusters and the clusters' mean prices, by increasing price.

    Parameters
    ----------
    labels
        Each trading agent's cluster, by id; clusters are numbered from 0 by increasing
        price.
    means
        Each cluster's mean price.
    """

    labels: Mapping[str, int]
    means: tuple[float, ...]


def _sorted_atoms(outcome: Outcome) -> tuple[list[float], list[float]]:
    atoms = _atoms(outcome)
    prices = sorted(atoms)
    return prices, [atoms[p] for p in prices]


def price_clustering(outcome: Outcome, clusters: int) -> PriceClustering:
    """Return the outcome's price clusters, ``clusters`` of them (K in the notation).

    Prices are clustered by exact 1-D k-means (``barnet.clustering``) on the transaction
    price distribution; clusters are numbered by increasing price. An agent belongs to
    the cluster holding most of her trade weight (as buyer or seller); shares equal up to
    rounding (``barnet.rounding``) go to the lower-priced cluster.

    Parameters
    ----------
    outcome
        The outcome of a run.
    clusters
        The number of clusters K.

    Returns
    -------
    PriceClustering
        The agents' clusters and the clusters' mean prices.

    Raises
    ------
    ValueError
        If the outcome has no trades, or ``clusters`` is not between 1 and the number of
        distinct prices.
    """
    prices, weights = _sorted_atoms(outcome)
    if not prices:
        raise ValueError("price clusters need trades")
    segmentation = optimal_segmentation(prices, weights, clusters)
    cluster_of = {
        prices[i]: c
        for c, (start, stop) in enumerate(segmentation.groups)
        for i in range(start, stop)
    }
    weight: dict[str, dict[int, float]] = {}
    for r in outcome.trades:
        cluster = cluster_of[trade_price(r)]
        for agent in outcome.pair(r):
            weight.setdefault(agent, {}).setdefault(cluster, 0.0)
            weight[agent][cluster] += r.weight
    labels: dict[str, int] = {}
    for agent, shares in weight.items():
        top = max(shares.values())
        labels[agent] = min(c for c, w in shares.items() if w >= top - tie_tolerance(top))
    return PriceClustering(labels, segmentation.means)


def estimated_cluster_count(outcome: Outcome, tau: float = DEFAULT_TAU) -> int:
    """Return K-hat for the outcome's transaction prices (``barnet.clustering``).

    With one cluster the within variance is the whole variance, so K-hat is 1 only for a
    single distinct price.

    Parameters
    ----------
    outcome
        The outcome of a run.
    tau
        The threshold on the within-cluster share of the variance.

    Returns
    -------
    int
        The estimated number of clusters, K-hat.
    """
    prices, weights = _sorted_atoms(outcome)
    return estimated_k(prices, weights, tau)


@register_partition("price_clusters")
def price_clusters(outcome: Outcome) -> tuple[frozenset[str], ...]:
    """Return the price-cluster partition, every agent without trades alone.

    Trading agents are grouped by price cluster, with K-hat at the default tau.

    Parameters
    ----------
    outcome
        The outcome of a run.

    Returns
    -------
    tuple of frozenset of str
        The partition's groups of agents.
    """
    if not outcome.trades:
        return tuple(frozenset({agent}) for agent in outcome.market.agents)
    labels = price_clustering(outcome, estimated_cluster_count(outcome)).labels
    groups: dict[int, set[str]] = {}
    for agent, cluster in labels.items():
        groups.setdefault(cluster, set()).add(agent)
    blocks = [frozenset(g) for g in groups.values()]
    blocks += [frozenset({a}) for a in outcome.market.agents if a not in labels]
    return tuple(sorted(blocks, key=sorted))


@dataclass(frozen=True)
class PriceGroup:
    """One group of a partition: its share of trades and its prices' mean and variance.

    Parameters
    ----------
    agents
        The group's agents.
    share
        Its share of trades.
    mean
        The mean price of its trades.
    variance
        The variance of its trades' prices.
    """

    agents: frozenset[str]
    share: float
    mean: float
    variance: float


@dataclass(frozen=True)
class Decomposition:
    """Var = within + between, over the groups with trades (``groups``).

    Parameters
    ----------
    groups
        The partition's groups with trades.
    within
        The variance within groups.
    between
        The variance between groups.
    cross_share
        The share of trades whose buyer and seller lie in different groups (a trade
        belongs to its buyer's group); never under the trade network, possible under the
        limit partition, when bounded rationality creates trades across Talamàs's
        submarkets.
    """

    groups: tuple[PriceGroup, ...]
    within: float
    between: float
    cross_share: float

    @property
    def group_count(self) -> int:
        """The number of groups with trades (submarkets, under either partition)."""
        return len(self.groups)

    @property
    def price_range(self) -> float:
        """The spread of the groups' mean prices (0 with fewer than two groups)."""
        means = [g.mean for g in self.groups]
        return max(means) - min(means) if means else 0.0


def decompose(outcome: Outcome, partition: Partition) -> Decomposition:
    """Split the variance of transaction prices within and across ``partition``'s groups.

    Weights are shares of trades, so within + between is the variance of transaction
    prices (the law of total variance).

    Parameters
    ----------
    outcome
        The outcome of a run.
    partition
        The partition into groups.

    Returns
    -------
    Decomposition
        The within and between parts, and the groups.
    """
    group_of = {agent: group for group in partition(outcome) for agent in group}
    members: dict[frozenset[str], list[Record]] = {}
    across = 0.0
    for r in outcome.trades:
        buyer, seller = outcome.pair(r)
        members.setdefault(group_of[buyer], []).append(r)
        if group_of[buyer] != group_of[seller]:
            across += r.weight
    total = math.fsum(r.weight for r in outcome.trades)
    groups: list[PriceGroup] = []
    for agents, records in sorted(members.items(), key=lambda kv: sorted(kv[0])):
        moments = _moments(tuple(records))
        if moments is None:  # pragma: no cover  reason: groups here all have trades
            continue
        groups.append(PriceGroup(agents, moments.weight / total, moments.mean, moments.variance))
    if not groups:
        return Decomposition((), 0.0, 0.0, 0.0)
    overall = math.fsum(g.share * g.mean for g in groups)
    within = math.fsum(g.share * g.variance for g in groups)
    between = math.fsum(g.share * (g.mean - overall) ** 2 for g in groups)
    return Decomposition(tuple(groups), within, between, across / total)


@dataclass(frozen=True)
class GapDecomposition:
    """The dispersion gap split into within and across submarkets: Delta = within + between.

    Parameters
    ----------
    within
        The part of the gap within submarkets, Delta_W.
    between
        The part across submarkets, Delta_B.
    """

    within: float
    between: float


def gap_decomposition(
    outcome: Outcome, benchmark: Outcome, partition: Partition
) -> GapDecomposition:
    """Return Delta_W and Delta_B, each outcome decomposed by its own ``partition``.

    Parameters
    ----------
    outcome
        The outcome of a run.
    benchmark
        The outcome to compare against, e.g. under full rationality.
    partition
        The partition each outcome is decomposed by.

    Returns
    -------
    GapDecomposition
        Delta_W and Delta_B.

    Raises
    ------
    ValueError
        If either outcome has no trades, as for :func:`dispersion_gap`.
    """
    if not outcome.trades or not benchmark.trades:
        raise ValueError("the dispersion gap needs trades in both outcomes")
    a, b = decompose(outcome, partition), decompose(benchmark, partition)
    return GapDecomposition(a.within - b.within, a.between - b.between)
