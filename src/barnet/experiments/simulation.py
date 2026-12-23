"""Simulated runs in experiments: chains, warm-up, batch means, R-hat, precision targets.

An experiment with a ``simulation`` block simulates every run other than its reference
runs (which stay exact: the benchmark carries no simulation noise). A simulated run:

1. plays ``chains`` independent chains of the run on its market (``simulate`` with a
   chain index), for ``initial_periods`` periods each;
2. discards a common warm-up (MSER-5 on a per-period series, the largest over the
   chains, or a fixed number of periods);
3. estimates every metric on the post-warm-up periods of all chains pooled (one
   outcome), against the reference outcome;
4. cuts each chain's remaining periods into ``batches`` equal batches, computes every
   metric on every batch, and takes the 95% interval's half-width from the batch
   estimates (``barnet.estimators``), centered on the pooled estimate, and split-R-hat
   across chains from them;
5. stops when the target metric's half-width and R-hat meet the target, otherwise
   doubles the periods and starts again, up to ``max_periods`` (the run is then flagged).

Each stage re-simulates from period 0; proposer draws of a shorter run are a prefix of a
longer run's, so for stationary agents the history is the same as one long run.

The point estimate comes from the pooled periods, not from the mean of the batch
estimates, because a metric that is a nonlinear function of the periods (a variance of
prices) is biased in short batches: a batch of N trades estimates a variance with bias
of order 1/N, which can exceed the interval's half-width (found by the first
coverage check: about -3% with batches of some 30 trades). The pooled estimate's bias is
of order 1/(total trades); the batches give only its standard error (Law 2015, §9.5).

With an agent table (``barnet.agent_table``), the same pooled periods and batches give
every agent's outcomes: the agent table holds the pooled estimates, and each smooth agent
column gets a per-agent interval, standard error and split-R-hat
(:attr:`SimulatedRun.agent_intervals`). Columns that come from the agents' strategies,
not from play (the cutoffs of stationary agents), are the same in every batch, so their
intervals have zero width. The precision target stays on the metric. An agent whose
pooled value is missing (no trade, for a mean price) gets no interval row. If there are
too few periods for one batch, the run's metrics are missing, as without an agent
table, but its agent rows keep their pooled estimates (the cutoffs are exact), without
intervals.

Only smooth columns (``barnet.metric_columns``) get an interval. For a distance or an
absolute value the batch values are biased upward near a kink and folded around it, so
their spread is not the standard error of the pooled estimate: in the first
validation, W1 intervals covered a true 0 in about 63% of runs, and |Delta| intervals
were narrower than Delta's on Market W even where Delta was far from 0. Such columns
keep their pooled estimate, R-hat and effective batches, without an interval, and cannot
be a precision target.
"""

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from barnet.agent_table import AgentTableConfig, AgentValue, PlayedRun
from barnet.arithmetic import FLOAT
from barnet.components import Component
from barnet.estimators import (
    MIN_SPLIT_BATCHES,
    BatchEstimate,
    batch_estimate,
    mser5,
    split_rhat,
)
from barnet.market import BuyerSellerMarket
from barnet.metric_columns import Metric, Value, columns_of, smooth_columns_of
from barnet.metrics import Outcome
from barnet.run_config import RunConfig
from barnet.simulator import EventLog, PeriodEnd, simulate

#: The default time-path columns besides the target.
DEFAULT_PATH_METRICS = ("trade_rate", "rejection_rate", "idle_rate")


class MserWarmup(Component):
    """Warm-up by MSER-5 on a per-period indicator series (``barnet.estimators.mser5``).

    Parameters
    ----------
    rule
        ``"mser5"``.
    series
        The indicator series MSER-5 is applied to: ``"trade"``, ``"rejection"`` or
        ``"idle"``.
    """

    rule: Literal["mser5"] = "mser5"
    series: Literal["trade", "rejection", "idle"] = "trade"


class FixedWarmup(Component):
    """Warm-up of a fixed number of periods per chain (at most half the initial periods).

    Parameters
    ----------
    rule
        ``"fixed"``.
    periods
        The warm-up periods per chain.
    """

    rule: Literal["fixed"] = "fixed"
    periods: int = Field(ge=0)


class PrecisionTarget(Component):
    """When a simulated run is precise enough.

    The target ``metric`` (a smooth column of the experiment's metrics) must have a batch-means
    95% half-width of at most ``half_width`` (times the absolute estimate if ``relative``) and
    split-R-hat of at most ``rhat``. R-hat is computed over the chains' batch estimates,
    whose number (chains x batches) does not grow with the run, so its sampling noise
    does not shrink either: with 4 chains of 20 batches it fluctuates by several
    hundredths around 1 for a stationary run. The default threshold is therefore 1.1
    (Gelman and Rubin 1992), not the 1.01 of Vehtari et al. (2021), which assumes
    hundreds of draws per chain.

    Parameters
    ----------
    metric
        The target column, a smooth column of the experiment's metrics.
    half_width
        The largest 95% half-width accepted.
    relative
        Whether ``half_width`` is relative to the absolute estimate.
    rhat
        The largest split-R-hat accepted.
    """

    metric: str
    half_width: float = Field(gt=0)
    relative: bool = False
    rhat: float = Field(default=1.1, gt=1)


class SimulationSettings(Component):
    """How an experiment simulates its runs.

    Parameters
    ----------
    chains
        The number of independent chains, at least 2.
    initial_periods
        The periods per chain in the first stage.
    max_periods
        The most periods per chain; a run that reaches it unmet is flagged.
    batches
        The number of batches per chain, at least 10.
    warmup
        The warm-up rule.
    target
        When a run is precise enough.
    path_metrics
        The columns whose time paths are stored besides the target; by default the three
        rates.
    """

    chains: int = Field(default=4, ge=2)
    initial_periods: int = Field(default=2_000, ge=1)
    max_periods: int = Field(default=64_000, ge=1)
    batches: int = Field(default=20, ge=10)
    warmup: Annotated[MserWarmup | FixedWarmup, Field(discriminator="rule")] = MserWarmup()
    target: PrecisionTarget
    path_metrics: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _check_periods(self) -> Self:
        if self.max_periods < self.initial_periods:
            raise ValueError("max_periods must be at least initial_periods")
        if isinstance(self.warmup, FixedWarmup) and 2 * self.warmup.periods > self.initial_periods:
            raise ValueError("a fixed warm-up can be at most half the initial periods")
        return self

    def tracked(self, available: Collection[str]) -> tuple[str, ...]:
        """Return the columns whose time paths are stored: the target and the path metrics.

        Parameters
        ----------
        available
            The experiment's columns.

        Returns
        -------
        tuple of str
            The target, then the path metrics; without ``path_metrics``, the rates among
            ``available``.
        """
        extra = (
            tuple(c for c in DEFAULT_PATH_METRICS if c in available)
            if self.path_metrics is None
            else self.path_metrics
        )
        return tuple(dict.fromkeys((self.target.metric, *extra)))


@dataclass(frozen=True)
class AgentInterval:
    """One agent's estimate of one smooth agent-outcome column in a simulated run.

    The fields are ``barnet.experiments.store.AGENT_INTERVAL_COLUMNS`` without
    ``run_id``.

    Attributes
    ----------
    agent
        The agent.
    column
        The agent-outcome column.
    estimate
        The pooled estimate.
    low, high, half_width, standard_error
        The 95% batch-means interval, its half-width and the standard error; ``None``
        without one.
    batches
        The batches of all chains.
    effective_batches
        The effective number of batches.
    rhat
        The split-R-hat, or ``None`` if undefined.
    """

    agent: str
    column: str
    estimate: float
    low: float | None
    high: float | None
    half_width: float | None
    standard_error: float | None
    batches: int
    effective_batches: float
    rhat: float | None


@dataclass(frozen=True)
class SimulatedRun:
    """A simulated run's metric estimates, intervals, time paths and diagnostics.

    Parameters
    ----------
    values
        Each metric column's estimate.
    intervals
        Each smooth column's batch-means interval, as table rows.
    paths
        The tracked columns' time paths, as table rows.
    periods
        The periods simulated per chain.
    warmup
        The warm-up periods per chain.
    rhat
        The target's split-R-hat, or ``None`` if undefined.
    half_width
        The target's half-width (infinite if undefined).
    target_met
        Whether the precision target was met.
    played
        The run as played over the pooled periods, for the agent table; ``None``
        without one.
    agent_intervals
        Each agent's smooth agent-outcome columns' intervals; empty without an agent
        table.
    """

    values: dict[str, Value]
    intervals: list[dict[str, Any]]
    paths: list[dict[str, Any]]
    periods: int
    warmup: int
    rhat: float | None
    half_width: float
    target_met: bool
    played: PlayedRun | None = None
    agent_intervals: list[AgentInterval] = field(default_factory=lambda: [])


_SERIES = {"trade": PeriodEnd.TRADED, "rejection": PeriodEnd.REJECTED, "idle": PeriodEnd.IDLE}


def _slice(log: EventLog, start: int, stop: int) -> EventLog:
    return EventLog(
        agents=log.agents,
        buyers=log.buyers,
        proposer=log.proposer[start:stop],
        receiver=log.receiver[start:stop],
        price=log.price[start:stop],
        outcome=log.outcome[start:stop],
    )


def _warmup(logs: list[EventLog], settings: SimulationSettings) -> int:
    rule = settings.warmup
    if isinstance(rule, FixedWarmup):
        return rule.periods
    code = _SERIES[rule.series]
    return max(mser5((log.outcome == code).astype(np.float64)) for log in logs)


@dataclass(frozen=True)
class _Stage:
    """One stage of a simulated run: warm-up, pooled and batch outcomes and metric values."""

    market: BuyerSellerMarket
    warmup: int
    pooled_outcome: Outcome
    batch_outcomes: list[list[Outcome]]
    pooled: dict[str, Value]
    chains: list[list[dict[str, Value]]]


def _values(outcome: Outcome, metrics: tuple[Metric, ...], reference: Outcome) -> dict[str, Value]:
    values: dict[str, Value] = {}
    for metric in metrics:
        values |= metric.values(outcome, reference)
    return values


def _stage(
    run: RunConfig,
    seed: int,
    periods: int,
    settings: SimulationSettings,
    metrics: tuple[Metric, ...],
    reference: Outcome,
) -> _Stage:
    """Simulate every chain; return the warm-up, pooled values and batch values."""
    market = run.market.build(seed)
    logs = [simulate(run, seed, periods, chain=j) for j in range(settings.chains)]
    warmup = _warmup(logs, settings)
    kept = [_slice(log, warmup, periods) for log in logs]
    pooled_log = EventLog(
        agents=logs[0].agents,
        buyers=logs[0].buyers,
        proposer=np.concatenate([log.proposer for log in kept]),
        receiver=np.concatenate([log.receiver for log in kept]),
        price=np.concatenate([log.price for log in kept]),
        outcome=np.concatenate([log.outcome for log in kept]),
    )
    pooled_outcome = Outcome.of_log(market, pooled_log)
    pooled = _values(pooled_outcome, metrics, reference)
    length = (periods - warmup) // settings.batches
    if length < 1:
        return _Stage(
            market, warmup, pooled_outcome, [[] for _ in logs], pooled, [[] for _ in logs]
        )
    outcomes = [
        [
            Outcome.of_log(market, _slice(log, start, start + length))
            for start in (warmup + b * length for b in range(settings.batches))
        ]
        for log in logs
    ]
    chains = [[_values(outcome, metrics, reference) for outcome in chain] for chain in outcomes]
    return _Stage(market, warmup, pooled_outcome, outcomes, pooled, chains)


def _number(value: Value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _column_estimates(
    stage: _Stage, column: str, smooth: bool = True
) -> tuple[BatchEstimate | None, float | None]:
    """One metric column's estimate and split-R-hat (:func:`_estimate`)."""
    return _estimate(
        stage.pooled[column], [[b[column] for b in chain] for chain in stage.chains], smooth
    )


def _estimate(
    pooled: Value, chains: list[list[Value]], smooth: bool = True
) -> tuple[BatchEstimate | None, float | None]:
    """Return an estimate (pooled, with the batches' interval width) and split-R-hat.

    Missing batch values are left out of their chain's series; a column that is not
    ``smooth`` gets no interval (module docstring).
    """
    point = _number(pooled)
    series = [[x for b in chain if (x := _number(b)) is not None] for chain in chains]
    if point is None or not any(series):
        return None, None
    batches = batch_estimate(series)
    half = batches.half_width if smooth else math.inf
    estimate = BatchEstimate(
        point,
        None if math.isinf(half) else point - half,
        None if math.isinf(half) else point + half,
        batches.batches,
        batches.effective_batches,
    )
    complete = all(len(s) == len(chains[0]) for s in series)
    rhat = split_rhat(series) if complete and len(series[0]) >= MIN_SPLIT_BATCHES else None
    return estimate, rhat


def _meets(target: PrecisionTarget, estimate: BatchEstimate | None, rhat: float | None) -> bool:
    if estimate is None or rhat is None:
        return False
    limit = target.half_width * (abs(estimate.estimate) if target.relative else 1.0)
    return estimate.half_width <= limit and rhat <= target.rhat


def simulate_run(
    run: RunConfig,
    seed: int,
    settings: SimulationSettings,
    metrics: tuple[Metric, ...],
    reference: Outcome,
    agents: AgentTableConfig | None = None,
    reference_run: PlayedRun | None = None,
) -> SimulatedRun:
    """Simulate ``run`` in stages until the precision target is met (module docstring).

    Parameters
    ----------
    run
        The run configuration.
    seed
        The run seed.
    settings
        The simulation settings.
    metrics
        The metrics to estimate.
    reference
        The reference run's outcome, for the gap metrics.
    agents
        The agent table's settings, if the agents' outcomes are estimated too.
    reference_run
        The reference run as played, needed with ``agents`` (the cutoff error is
        measured against it).

    Returns
    -------
    SimulatedRun
        The estimates, intervals, time paths and diagnostics.

    Raises
    ------
    ValueError
        If ``agents`` is given without ``reference_run``.
    """
    if agents is not None and reference_run is None:
        raise ValueError("estimating the agents' outcomes needs the reference run as played")
    float_run = run.model_copy(update={"arithmetic": "float"})
    periods = settings.initial_periods
    while True:
        stage = _stage(float_run, seed, periods, settings, metrics, reference)
        warmup, chains = stage.warmup, stage.chains
        target, target_rhat = (
            _column_estimates(stage, settings.target.metric) if chains[0] else (None, None)
        )
        met = _meets(settings.target, target, target_rhat)
        if met or periods >= settings.max_periods:
            break
        periods = min(2 * periods, settings.max_periods)
    columns = columns_of(metrics)
    smooth = set(smooth_columns_of(metrics))
    values: dict[str, Value] = {}
    intervals: list[dict[str, Any]] = []
    for column in columns:
        estimate, rhat = (
            _column_estimates(stage, column, column in smooth) if chains[0] else (None, None)
        )
        values[column] = None if estimate is None else estimate.estimate
        if estimate is not None:
            intervals.append(
                {
                    "metric": column,
                    "estimate": estimate.estimate,
                    "low": estimate.low,
                    "high": estimate.high,
                    "half_width": None if estimate.low is None else estimate.half_width,
                    "batches": estimate.batches,
                    "effective_batches": estimate.effective_batches,
                    "rhat": rhat,
                }
            )
    length = (periods - warmup) // settings.batches
    paths = [
        {
            "chain": j,
            "batch": b,
            "first_period": warmup + b * length,
            "last_period": warmup + (b + 1) * length - 1,
        }
        | {column: _number(batch[column]) for column in settings.tracked(columns)}
        for j, chain in enumerate(chains)
        for b, batch in enumerate(chain)
    ]
    played, agent_intervals = (
        (None, [])
        if agents is None or reference_run is None
        else _agent_estimates(float_run, stage, agents, reference_run)
    )
    return SimulatedRun(
        values,
        intervals,
        paths,
        periods,
        warmup,
        target_rhat,
        math.inf if target is None else target.half_width,
        met,
        played,
        agent_intervals,
    )


def _agent_values(
    agents: AgentTableConfig, run: PlayedRun, reference: PlayedRun
) -> dict[str, Mapping[str, AgentValue]]:
    """Return every agent outcome column of a played run: column, then agent, to value."""
    values: dict[str, Mapping[str, AgentValue]] = {}
    for outcome in agents.outcomes:
        values |= outcome.values(run, reference)
    return values


def _agent_estimates(
    run: RunConfig, stage: _Stage, agents: AgentTableConfig, reference: PlayedRun
) -> tuple[PlayedRun, list[AgentInterval]]:
    """Return the pooled run as played, and every agent's smooth columns' intervals."""
    market = stage.market
    built = run.population.build(market, FLOAT)
    pooled = PlayedRun(market, run.population, built, stage.pooled_outcome)
    point = _agent_values(agents, pooled, reference)
    batches = [
        [
            _agent_values(agents, PlayedRun(market, run.population, built, outcome), reference)
            for outcome in chain
        ]
        for chain in stage.batch_outcomes
    ]
    rows: list[AgentInterval] = []
    if not batches[0]:
        return pooled, rows
    smooth = [c for outcome in agents.outcomes for c in outcome.smooth_columns()]
    for agent in market.agents:
        for column in smooth:
            estimate, rhat = _estimate(
                point[column][agent], [[b[column][agent] for b in chain] for chain in batches]
            )
            if estimate is None:
                continue
            interval = estimate.low is not None
            rows.append(
                AgentInterval(
                    agent,
                    column,
                    estimate.estimate,
                    estimate.low,
                    estimate.high,
                    estimate.half_width if interval else None,
                    estimate.standard_error if interval else None,
                    estimate.batches,
                    estimate.effective_batches,
                    rhat,
                )
            )
    return pooled, rows
