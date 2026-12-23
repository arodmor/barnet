"""Metric components: the named columns that experiments record for each run.

A metric is a component (``barnet.components``) registered in :data:`metrics`. From a
run's outcome and its reference run's outcome (the benchmark of the gap metrics) it
computes a fixed set of named scalar columns. The computations are the plain functions of
``barnet.metrics``; this module only names them, so that experiment configurations can
select metrics by kind and parameters. A value that is undefined for a run (a price
moment without trades) is ``None``, stored as missing.

A metric also says which of its columns are **smooth**: functions of the run's period
frequencies that are differentiable at their value (rates, price moments, welfare, signed
gaps, a decomposition under a partition fixed by the market). A simulated run gives those
columns a batch-means interval (``barnet.experiments.simulation``). Other columns
(absolute values, distances between distributions, partitions or counts built from the
outcome itself) are estimated with an upward bias where their value is at a kink (a W1 of
0), and the spread of their batch values is not the standard error of their estimate, so
no interval is given for them (found by validating simulated runs against their exact twins).
"""

import hashlib
import itertools
import math
from abc import abstractmethod
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Annotated, Literal, Self, override

from pydantic import Field, model_validator

from barnet.clustering import adjusted_rand_index
from barnet.components import Component, Registry
from barnet.market import Network
from barnet.metrics import (
    DEFAULT_TAU,
    Outcome,
    PriceClustering,
    breakdown_cost,
    decompose,
    estimated_cluster_count,
    partition_named,
    price_clustering,
    price_mean,
    price_variance,
    rates,
    trade_network,
    trade_price,
    wasserstein_1,
    welfare,
)
from barnet.network_measures import (
    Clustering,
    Components,
    Degrees,
    Distances,
    MeasureValue,
    NetworkMeasure,
    Size,
    SpectralRadius,
    check_unique_columns,
    measure_network,
    network_measures,
)
from barnet.talamas import market_system, solve_limit

type Value = float | int | None


class Metric(Component):
    """Base of every metric: named scalar columns of a run against its reference run."""

    @abstractmethod
    def columns(self) -> tuple[str, ...]:
        """Return the names of the columns this metric computes, in order."""

    @abstractmethod
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        """Return the value of every column, in :meth:`columns` order.

        Parameters
        ----------
        outcome
            The run's outcome.
        reference
            The outcome of the run's reference run, on the same market.

        Returns
        -------
        Mapping of str to float, int or None
            Each column's value; ``None`` where undefined.
        """

    def smooth_columns(self) -> tuple[str, ...]:
        """Return the columns that are smooth (module docstring); none unless declared.

        Returns
        -------
        tuple of str
            The smooth columns, a subset of :meth:`columns`.
        """
        return ()


metrics: Registry[Metric] = Registry(Metric)


@metrics.register
class Rates(Metric):
    """The shares of periods that end in a trade, a rejection, or no offer.

    Parameters
    ----------
    kind
        The component's registered name, ``"rates"``.
    """

    kind: Literal["rates"] = "rates"

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        return ("trade_rate", "rejection_rate", "idle_rate")

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        shares = rates(outcome)
        return dict(
            zip(self.columns(), (shares.trade, shares.rejection, shares.idle), strict=True)
        )


@metrics.register
class PriceMoments(Metric):
    """The mean and variance of transaction prices (D-T4); missing without trades.

    Parameters
    ----------
    kind
        The component's registered name, ``"price_moments"``.
    """

    kind: Literal["price_moments"] = "price_moments"

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        return ("price_mean", "price_variance")

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        return {"price_mean": price_mean(outcome), "price_variance": price_variance(outcome)}


@metrics.register
class Welfare(Metric):
    """Welfare per period: the gains from trade net of breakdown costs.

    Parameters
    ----------
    kind
        The component's registered name, ``"welfare"``.
    """

    kind: Literal["welfare"] = "welfare"

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        return ("welfare",)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        return {"welfare": welfare(outcome)}


@metrics.register
class BreakdownCostMetric(Metric):
    """The breakdown costs paid per period: (c^pro + c^app) times the rejection mass.

    Welfare is net of them, so gross gains from trade are ``welfare + breakdown_cost``.
    Not in :func:`default_metrics`, so default metric lists and the run ids keyed by
    them are unchanged.

    Parameters
    ----------
    kind
        The component's registered name, ``"breakdown_cost"``.
    """

    kind: Literal["breakdown_cost"] = "breakdown_cost"

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        return ("breakdown_cost",)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        return {"breakdown_cost": breakdown_cost(outcome)}


def _difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


@metrics.register
class DispersionGap(Metric):
    """Delta = Var(run) - Var(reference); missing unless both have trades.

    Parameters
    ----------
    kind
        The component's registered name, ``"dispersion_gap"``.
    """

    kind: Literal["dispersion_gap"] = "dispersion_gap"

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        return ("dispersion_gap",)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        return {"dispersion_gap": _difference(price_variance(outcome), price_variance(reference))}


@metrics.register
class Distance(Metric):
    """How far a run's prices are from its reference run's: W1 and |Delta|.

    ``w1_to_reference`` is the Wasserstein-1 distance between the transaction price
    distributions (``barnet.metrics.wasserstein_1``); ``abs_dispersion_gap`` is |Delta|.
    Both are missing unless both runs have trades.

    Parameters
    ----------
    kind
        The component's registered name, ``"distance"``.
    """

    kind: Literal["distance"] = "distance"

    @override
    def columns(self) -> tuple[str, ...]:
        return ("w1_to_reference", "abs_dispersion_gap")

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        gap = _difference(price_variance(outcome), price_variance(reference))
        return {
            "w1_to_reference": wasserstein_1(outcome, reference),
            "abs_dispersion_gap": None if gap is None else abs(gap),
        }


@metrics.register
class Decomposition(Metric):
    """Dispersion within (W) and across (B) the groups of a submarket partition.

    Columns, prefixed ``decomposition.<partition>.``: ``within``, ``between``, their gaps
    against the reference (Delta_W, Delta_B; each outcome under its own partition),
    ``group_count``, ``price_range`` and ``cross_share`` (``barnet.metrics.decompose``).
    Without trades only ``group_count`` (0) is defined.

    Parameters
    ----------
    kind
        The component's registered name, ``"decomposition"``.
    partition
        The submarket partition's registered name: ``"trade_network"``,
        ``"limit_submarkets"``, ``"price_clusters"`` or a project's own
        (``barnet.metrics.register_partition``).
    """

    kind: Literal["decomposition"] = "decomposition"
    partition: str = "trade_network"

    @model_validator(mode="after")
    def _check_partition(self) -> Self:
        partition_named(self.partition)
        return self

    @override
    def columns(self) -> tuple[str, ...]:
        names = ("within", "between", "gap_within", "gap_between")
        names += ("group_count", "price_range", "cross_share")
        return tuple(f"decomposition.{self.partition}.{name}" for name in names)

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        # Only a partition fixed by the market keeps its groups from batch to batch; the
        # group count and price range are discrete or extremes either way.
        if self.partition != "limit_submarkets":
            return ()
        names = ("within", "between", "gap_within", "gap_between", "cross_share")
        return tuple(f"decomposition.{self.partition}.{name}" for name in names)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        partition = partition_named(self.partition)
        own = decompose(outcome, partition) if outcome.trades else None
        benchmark = decompose(reference, partition) if reference.trades else None
        within = None if own is None else own.within
        between = None if own is None else own.between
        values: tuple[Value, ...] = (
            within,
            between,
            _difference(within, None if benchmark is None else benchmark.within),
            _difference(between, None if benchmark is None else benchmark.between),
            0 if own is None else own.group_count,
            None if own is None else own.price_range,
            None if own is None else own.cross_share,
        )
        return dict(zip(self.columns(), values, strict=True))


#: Levels can be compared only with at least two submarkets (their range scales errors).
MIN_LEVELS = 2


@metrics.register
class Recovery(Metric):
    """How well price clusters recover Talamàs's limit submarkets.

    The true submarkets are the limit submarkets (``solve_limit``) with at least one
    trading agent: their number ``true_k`` and their limit prices. Prices are clustered
    by exact 1-D k-means with the oracle K (``true_k``, capped at the number of distinct
    prices) and with K-hat (``k_hat``: the smallest K leaving at most ``tau`` of the
    variance within clusters). Columns:

    - ``true_k``, ``k_hat``, ``k_correct``;
    - ``level_error``: with the oracle K, the mean |cluster mean - limit price|, both
      sorted by price, over the range of the limit prices;
    - ``ari_limit_oracle``, ``ari_limit_estimated``, ``ari_network_oracle``,
      ``ari_network_estimated``: the adjusted Rand index over trading agents of the
      price-cluster assignment against the limit submarkets and the trade network;
    - ``between_share``: B / (W + B) under the limit partition (missing without spread);
    - ``dummy_share``: the share of trading agents that are limit dummies (in no
      submarket at δ → 1, yet trading at finite δ); the ARIs against the limit
      submarkets are over the other trading agents, and the network ARIs over all;
    - ``ranges_overlap``: whether the price ranges of two trading submarkets overlap
      (each trade counted in its buyer's submarket). No clustering of prices on the line
      then puts every price with its own submarket, though agents may still be assigned
      correctly through their other trades.

    With a single true submarket there is nothing to recover: ``k_correct``,
    ``level_error`` and the limit ARIs are missing, so such markets are counted apart
    rather than scored 1 by convention (and K-hat is 1 only for a single price). The
    level error is also missing when there are fewer distinct prices than submarkets.
    Every column is missing without trades. A ``tau`` other than the default adds
    ``_tau<tau>`` to the prefix.

    Parameters
    ----------
    kind
        The component's registered name, ``"recovery"``.
    tau
        The largest share of the variance that K-hat leaves within clusters.
    """

    kind: Literal["recovery"] = "recovery"
    tau: float = Field(default=DEFAULT_TAU, gt=0, lt=1)

    def _prefix(self) -> str:
        return "recovery" if self.tau == DEFAULT_TAU else f"recovery_tau{self.tau:g}"

    @override
    def columns(self) -> tuple[str, ...]:
        names = (
            "true_k",
            "k_hat",
            "k_correct",
            "level_error",
            "ari_limit_oracle",
            "ari_limit_estimated",
            "ari_network_oracle",
            "ari_network_estimated",
            "between_share",
            "dummy_share",
            "ranges_overlap",
        )
        return tuple(f"{self._prefix()}.{name}" for name in names)

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return (f"{self._prefix()}.between_share",)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        if not outcome.trades:
            return dict.fromkeys(self.columns())
        traders = sorted({agent for r in outcome.trades for agent in outcome.pair(r)})
        decomposition = solve_limit(outcome.market)
        limit_of = {a: i for i, s in enumerate(decomposition.submarkets) for a in s.agents}
        # Limit dummies belong to no submarket but can trade at finite delta: they are
        # scored against no submarket, and their share is reported.
        members = [a for a in traders if a in limit_of]
        trading = [s for s in decomposition.submarkets if set(s.agents) & set(traders)]
        true_k = len(trading)
        distinct = len({trade_price(r) for r in outcome.trades})
        k_hat = estimated_cluster_count(outcome, self.tau)
        estimated = price_clustering(outcome, k_hat)
        oracle = price_clustering(outcome, min(true_k, distinct)) if true_k else None
        network_of = {a: i for i, block in enumerate(trade_network(outcome)) for a in block}
        # With one true submarket there is nothing to recover: the limit scores are
        # missing (counted apart, not scored 1 by convention), and K-hat cannot be 1.
        recoverable = true_k >= MIN_LEVELS

        def ari(
            clustering: PriceClustering | None, truth: Mapping[str, int], over: list[str]
        ) -> float | None:
            if clustering is None or not over:
                return None
            return adjusted_rand_index(
                [clustering.labels[a] for a in over], [truth[a] for a in over]
            )

        level_error: float | None = None
        if recoverable and oracle is not None and distinct >= true_k:
            levels = sorted(s.price for s in trading)
            gaps = [abs(m - level) for m, level in zip(oracle.means, levels, strict=True)]
            level_error = math.fsum(gaps) / len(gaps) / (levels[-1] - levels[0])
        split = decompose(outcome, partition_named("limit_submarkets"))
        spread = split.within + split.between
        values: tuple[Value, ...] = (
            true_k,
            k_hat,
            k_hat == true_k if recoverable else None,
            level_error,
            ari(oracle, limit_of, members) if recoverable else None,
            ari(estimated, limit_of, members) if recoverable else None,
            ari(oracle, network_of, traders),
            ari(estimated, network_of, traders),
            split.between / spread if spread > 0 else None,
            (len(traders) - len(members)) / len(traders),
            _ranges_overlap(outcome, limit_of),
        )
        return dict(zip(self.columns(), values, strict=True))


def _ranges_overlap(outcome: Outcome, limit_of: Mapping[str, int]) -> bool:
    """Whether two trading submarkets' price ranges overlap (touching counts)."""
    ranges: dict[int, tuple[float, float]] = {}
    for r in outcome.trades:
        buyer, _ = outcome.pair(r)
        if buyer not in limit_of:
            continue
        price = trade_price(r)
        low, high = ranges.get(limit_of[buyer], (price, price))
        ranges[limit_of[buyer]] = (min(low, price), max(high, price))
    intervals = sorted(ranges.values())
    return any(first[1] >= second[0] for first, second in itertools.pairwise(intervals))


def _common(values: Iterable[float]) -> float | None:
    distinct = set(values)
    return distinct.pop() if len(distinct) == 1 else None


@metrics.register
class MarketDescriptors(Metric):
    """The market's size and shape: numbers of agents and links, degrees, delta and chi.

    The columns are unprefixed (``n``, ``delta``, ...), so they never collide with an
    experiment's axis columns, which are field paths such as ``market.delta``.

    Degrees are over all agents, buyers and sellers together (population moments).
    ``delta`` and ``chi`` are their common values, missing if they differ across agents.

    Parameters
    ----------
    kind
        The component's registered name, ``"market"``.
    """

    kind: Literal["market"] = "market"

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        return ("n_b", "n_s", "n", "links", "mean_degree", "degree_variance", "delta", "chi")

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        market = outcome.market
        degrees = [len(market.neighbors(i)) for i in market.agents]
        mean = math.fsum(degrees) / market.n
        variance = math.fsum((d - mean) ** 2 for d in degrees) / market.n
        values: tuple[Value, ...] = (
            len(market.buyers),
            len(market.sellers),
            market.n,
            len(market.links),
            mean,
            variance,
            _common(market.delta.values()),
            _common(market_system(market).chi.values()),
        )
        return dict(zip(self.columns(), values, strict=True))


#: The network measures the ``network`` metric records unless told otherwise.
DEFAULT_NETWORK_MEASURES: tuple[NetworkMeasure, ...] = (
    Size(),
    Components(),
    Distances(),
    Degrees(),
    SpectralRadius(),
    Clustering(),
)
#: The prefix of the ``network`` metric's columns.
NETWORK_PREFIX = "network."
#: The ``network`` metric's own columns: the share of the built network's links the sides
#: rule dropped, and the share of the topology's drawn pairs it erased.
DROPPED_LINK_SHARE = "dropped_link_share"
ERASED_LINK_SHARE = "erased_link_share"
BUILD_COLUMNS = (DROPPED_LINK_SHARE, ERASED_LINK_SHARE)


#: Markets whose network measures the ``network`` metric keeps, most recent first.
MEASURED_MARKETS = 4096
_MEASURED: OrderedDict[tuple[str, tuple[NetworkMeasure, ...]], dict[str, MeasureValue]] = (
    OrderedDict()
)


def _digest(network: Network) -> str:
    data = repr((network.agents, network.links, sorted(network.groups.items())))
    return hashlib.sha256(data.encode()).hexdigest()


def _measured(network: Network, measures: tuple[NetworkMeasure, ...]) -> dict[str, MeasureValue]:
    """Return the measures' values on ``network``, computed once per network.

    The values are kept by the network's digest (not the network itself), for the
    :data:`MEASURED_MARKETS` most recently measured networks.
    """
    key = (_digest(network), measures)
    if key in _MEASURED:
        _MEASURED.move_to_end(key)
        return _MEASURED[key]
    values = measure_network(network, measures)
    _MEASURED[key] = values
    if len(_MEASURED) > MEASURED_MARKETS:
        _MEASURED.popitem(last=False)
    return values


@metrics.register
class NetworkMetric(Metric):
    """Network-level measures of the run's market network, as columns.

    Each measure's columns are recorded with the prefix ``network.`` (``network.diameter``,
    ``network.spectral_radius``, ...). The values depend only on the market's network, so
    they are computed once per network: the runs of a replication's arms and their
    reference run share them. The measures are those of ``barnet.networks``, or a
    project's own (``barnet.registries.network_measures``). The last two columns come
    from how the market was built, not from its network:

    - ``network.dropped_link_share``: the share of the links of the network a topology
      built that the sides rule dropped, because they joined two agents on the same side
      (0 under ``as_built``; missing if the built network had no links);
    - ``network.erased_link_share``: the share of the pairs the topology drew that it
      erased, as an erased configuration model drops self-pairs and repeats (0 for a
      topology that never erases; missing if nothing was drawn). Through a transform it
      is the base draw's share (``barnet.transforms``).

    Parameters
    ----------
    kind
        The component's registered name, ``"network"``.
    measures
        The network-level measures to record; by default size, components, distances,
        degrees, spectral radius and clustering.

    Raises
    ------
    ValueError
        If two measures give the same column.

    Examples
    --------
    >>> from barnet.registries import metrics
    >>> metric = metrics.validate({"kind": "network", "measures": [{"kind": "distances"}]})
    >>> metric.columns()[:3]
    ('network.diameter', 'network.radius', 'network.mean_distance')
    >>> metric.columns()[3:]
    ('network.dropped_link_share', 'network.erased_link_share')
    """

    kind: Literal["network"] = "network"
    measures: tuple[Annotated[NetworkMeasure, network_measures], ...] = DEFAULT_NETWORK_MEASURES

    @model_validator(mode="after")
    def _check_columns(self) -> Self:
        names = [*(c for m in self.measures for c in m.columns()), *BUILD_COLUMNS]
        check_unique_columns(names, "network metric")
        return self

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return self.columns()

    @override
    def columns(self) -> tuple[str, ...]:
        names = (*(c for m in self.measures for c in m.columns()), *BUILD_COLUMNS)
        return tuple(NETWORK_PREFIX + c for c in names)

    @override
    def values(self, outcome: Outcome, reference: Outcome) -> Mapping[str, Value]:
        market = outcome.market
        measured = _measured(market.network, self.measures)
        built = market.dropped_links + len(market.links)
        drawn = market.erased_links + built
        values = {NETWORK_PREFIX + column: value for column, value in measured.items()}
        return values | {
            NETWORK_PREFIX + DROPPED_LINK_SHARE: market.dropped_links / built if built else None,
            NETWORK_PREFIX + ERASED_LINK_SHARE: market.erased_links / drawn if drawn else None,
        }


def default_metrics() -> tuple[Metric, ...]:
    """Return every built-in metric but ``network`` and ``breakdown_cost``, with every partition.

    The decomposition is taken under each partition. ``network`` is opt-in: its measures
    (distances, spectra) cost time on large markets, and an experiment that does not ask
    about networks keeps its table (network lens, story 13). ``breakdown_cost`` is
    opt-in so that default metric lists, and the run ids keyed by them, are unchanged.
    """
    return (
        Rates(),
        PriceMoments(),
        Welfare(),
        DispersionGap(),
        Distance(),
        Decomposition(partition="trade_network"),
        Decomposition(partition="limit_submarkets"),
        Decomposition(partition="price_clusters"),
        Recovery(),
        MarketDescriptors(),
    )


def columns_of(selected: Iterable[Metric]) -> tuple[str, ...]:
    """Return the columns of ``selected`` metrics, in order."""
    return tuple(name for metric in selected for name in metric.columns())


def smooth_columns_of(selected: Iterable[Metric]) -> tuple[str, ...]:
    """Return the smooth columns of ``selected`` metrics, in order."""
    return tuple(name for metric in selected for name in metric.smooth_columns())
