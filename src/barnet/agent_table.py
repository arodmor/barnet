"""The agent table: one row per run and agent, with her measures and her outcomes.

An experiment with an ``agents`` block (:class:`AgentTableConfig`) records, for every
run and every agent of its market, her group (side), her type (value or cost), her
depth, the agent-level measures of her place in the network
(``barnet.network_measures``) and her **agent outcomes**.

Agent outcomes are an extension point (``design/05 §3.1``): a component registered in
:data:`agent_outcomes` computes named per-agent columns from a :class:`PlayedRun` (the
run's market, population, agents and exact outcome) and its reference run. Built-ins:

- ``cutoffs``: her own cutoff, the true cutoff (her fully rational reference agent's;
  missing when the reference population is not fully rational) and the cutoff error,
  own minus true;
- ``activity``: whether she proposes, her offer's acceptance probability, and her trade
  probability per period as proposer and in total;
- ``prices``: her mean transaction price given a trade (missing without trades);
- ``surplus``: her gain from trade per period net of the breakdown costs she paid
  (``barnet.metrics.agent_surplus``).
"""

import math
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Literal, Self, override

from pydantic import model_validator

from barnet.agents import Agent, FullyRational, Population
from barnet.arithmetic import EXACT, FLOAT
from barnet.components import Component, Registry
from barnet.evaluator import evaluate_agents
from barnet.market import BuyerSellerMarket
from barnet.metrics import Outcome, agent_surplus, trade_price
from barnet.network_measures import (
    AgentMeasure,
    MeasureValue,
    agent_measures,
    check_unique_columns,
    measure_agents,
)
from barnet.run_config import RunConfig

__all__ = [
    "AGENT_COLUMNS",
    "Activity",
    "AgentOutcome",
    "AgentTableConfig",
    "AgentValue",
    "Cutoffs",
    "PlayedRun",
    "Prices",
    "Surplus",
    "agent_outcomes",
    "default_agent_outcomes",
    "play",
]

#: The columns every agent table starts with: the run, its reference flag, and who the
#: agent is.
AGENT_COLUMNS = ("run_id", "reference", "agent", "group", "type", "depth")

#: A cell of the agent table: a number, a flag, or missing.
type AgentValue = float | int | bool | None


@dataclass(frozen=True)
class PlayedRun:
    """A run as played: its market, its population, the agents built and the outcome.

    Parameters
    ----------
    market
        The market built for the run.
    population
        The population that played it.
    agents
        Each agent as built, by id, in the run's arithmetic.
    outcome
        The run's exact outcome.
    """

    market: BuyerSellerMarket
    population: Population
    agents: Mapping[str, Agent[float]] | Mapping[str, Agent[Fraction]]
    outcome: Outcome

    def cutoffs(self) -> dict[str, float]:
        """Return every agent's own cutoff, as a float.

        Returns
        -------
        dict of str to float
            Each agent's cutoff as receiver, by id.
        """
        return {agent: float(self.agents[agent].cutoff) for agent in self.market.agents}

    def depths(self) -> dict[str, int | None]:
        """Return every agent's depth (``None`` for k = infinity or no depth).

        Returns
        -------
        dict of str to int or None
            Each agent's depth, by id.
        """
        return dict(self.population.depths(self.market))


def play(run: RunConfig, run_seed: int) -> PlayedRun:
    """Play the run ``run`` with seed ``run_seed``: build its market and agents, evaluate.

    The outcome equals :meth:`barnet.metrics.Outcome.of_run`; the agents are kept.

    Parameters
    ----------
    run
        The run configuration.
    run_seed
        The seed for the run's random draws.

    Returns
    -------
    PlayedRun
        The run's market, population, agents and outcome.

    Examples
    --------
    >>> from barnet import RunConfig, talamas_w
    >>> from barnet.agent_table import play
    >>> run = RunConfig.model_validate({
    ...     "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...     "population": {"kind": "local_talamas", "depth": 1},
    ... })
    >>> from barnet.metrics import Outcome
    >>> played = play(run, 0)
    >>> played.outcome == Outcome.of_run(run, 0)
    True
    """
    market = run.market.build(run_seed)
    if run.arithmetic == "exact":
        exact = run.population.build(market, EXACT)
        evaluation = evaluate_agents(market, exact, EXACT)
        return PlayedRun(market, run.population, exact, Outcome.of_evaluation(market, evaluation))
    agents = run.population.build(market, FLOAT)
    evaluation = evaluate_agents(market, agents, FLOAT)
    return PlayedRun(market, run.population, agents, Outcome.of_evaluation(market, evaluation))


class AgentOutcome(Component):
    """Base of every agent outcome: named per-agent columns from a played run."""

    @abstractmethod
    def columns(self) -> tuple[str, ...]:
        """Return the names of the outcome's columns."""

    def smooth_columns(self) -> tuple[str, ...]:
        """Return the columns that get an interval when a run is simulated.

        A column is smooth when its batch estimates spread like the pooled estimate's
        error; a yes-or-no column is not (``barnet.metric_columns``). By default every
        column is smooth.

        Returns
        -------
        tuple of str
            The smooth columns, a subset of :meth:`columns`.
        """
        return self.columns()

    @abstractmethod
    def values(
        self, run: PlayedRun, reference: PlayedRun
    ) -> Mapping[str, Mapping[str, AgentValue]]:
        """Return every agent's values: column, then agent, to value.

        Parameters
        ----------
        run
            The run as played.
        reference
            Its reference run, on the same market.

        Returns
        -------
        Mapping of str to Mapping of str to AgentValue
            Each column, mapped to every agent's value (``None`` where undefined).
        """


agent_outcomes: Registry[AgentOutcome] = Registry(AgentOutcome)

CUTOFF = "cutoff"
TRUE_CUTOFF = "true_cutoff"
CUTOFF_ERROR = "cutoff_error"
PROPOSES = "proposes"
ACCEPTANCE = "acceptance_probability"
PROPOSER_TRADES = "proposer_trade_probability"
TRADES = "trade_probability"
MEAN_PRICE = "mean_price"
SURPLUS = "surplus"


@agent_outcomes.register
class Cutoffs(AgentOutcome):
    """Her own cutoff, the true cutoff, and the cutoff error (own minus true).

    The true cutoff is her reference agent's cutoff when the reference population is
    fully rational (:class:`~barnet.agents.FullyRational`); otherwise it and the error
    are missing.

    Parameters
    ----------
    kind
        The component's registered name, ``"cutoffs"``.
    """

    kind: Literal["cutoffs"] = "cutoffs"

    @override
    def columns(self) -> tuple[str, ...]:
        return (CUTOFF, TRUE_CUTOFF, CUTOFF_ERROR)

    @override
    def values(
        self, run: PlayedRun, reference: PlayedRun
    ) -> Mapping[str, Mapping[str, AgentValue]]:
        own = run.cutoffs()
        if not isinstance(reference.population, FullyRational):
            missing: dict[str, AgentValue] = dict.fromkeys(own)
            return {CUTOFF: dict(own), TRUE_CUTOFF: missing, CUTOFF_ERROR: missing}
        true = reference.cutoffs()
        return {
            CUTOFF: dict(own),
            TRUE_CUTOFF: dict(true),
            CUTOFF_ERROR: {agent: own[agent] - true[agent] for agent in own},
        }


@agent_outcomes.register
class Activity(AgentOutcome):
    """Whether she proposes, her offer's acceptance, and her trade probabilities.

    ``proposes``: whether she makes an offer as proposer. ``acceptance_probability``:
    the probability her offer is accepted, missing without an offer.
    ``proposer_trade_probability``: the share of periods in which she proposes and
    trades; ``trade_probability``: the share in which she trades in either role. Every
    trade has two parties, so the trade probabilities of all agents sum to twice the
    trade rate.
    ``proposes`` is a yes or no, so a simulated run gives it no interval.

    Parameters
    ----------
    kind
        The component's registered name, ``"activity"``.
    """

    kind: Literal["activity"] = "activity"

    @override
    def columns(self) -> tuple[str, ...]:
        return (PROPOSES, ACCEPTANCE, PROPOSER_TRADES, TRADES)

    @override
    def smooth_columns(self) -> tuple[str, ...]:
        return (ACCEPTANCE, PROPOSER_TRADES, TRADES)

    @override
    def values(
        self, run: PlayedRun, reference: PlayedRun
    ) -> Mapping[str, Mapping[str, AgentValue]]:
        outcome = run.outcome
        agents = outcome.market.agents
        offered = dict.fromkeys(agents, 0.0)
        accepted = dict.fromkeys(agents, 0.0)
        traded: dict[str, list[float]] = {agent: [] for agent in agents}
        for record in outcome.records:
            if record.receiver is None or record.weight <= 0:
                continue
            offered[record.proposer] += record.weight
            if record.accepted:
                accepted[record.proposer] += record.weight
                traded[record.proposer].append(record.weight)
                traded[record.receiver].append(record.weight)
        return {
            PROPOSES: {agent: offered[agent] > 0 for agent in agents},
            ACCEPTANCE: {
                agent: accepted[agent] / offered[agent] if offered[agent] > 0 else None
                for agent in agents
            },
            PROPOSER_TRADES: dict(accepted),
            TRADES: {agent: math.fsum(traded[agent]) for agent in agents},
        }


@agent_outcomes.register
class Prices(AgentOutcome):
    """Her mean transaction price given a trade, in either role; missing without trades.

    Parameters
    ----------
    kind
        The component's registered name, ``"prices"``.
    """

    kind: Literal["prices"] = "prices"

    @override
    def columns(self) -> tuple[str, ...]:
        return (MEAN_PRICE,)

    @override
    def values(
        self, run: PlayedRun, reference: PlayedRun
    ) -> Mapping[str, Mapping[str, AgentValue]]:
        outcome = run.outcome
        mass: dict[str, list[float]] = {agent: [] for agent in outcome.market.agents}
        paid: dict[str, list[float]] = {agent: [] for agent in outcome.market.agents}
        for record in outcome.trades:
            for agent in outcome.pair(record):
                mass[agent].append(record.weight)
                paid[agent].append(record.weight * trade_price(record))
        means: dict[str, AgentValue] = {
            agent: math.fsum(paid[agent]) / math.fsum(mass[agent])
            if math.fsum(mass[agent]) > 0
            else None
            for agent in outcome.market.agents
        }
        return {MEAN_PRICE: means}


@agent_outcomes.register
class Surplus(AgentOutcome):
    """Her gain from trade per period, net of the breakdown costs she paid.

    A trade gives v - p to its buyer and p - c to its seller; a rejected offer costs its
    proposer c^pro and its receiver c^app. The agents' surpluses sum to the run's welfare.

    Parameters
    ----------
    kind
        The component's registered name, ``"surplus"``.
    """

    kind: Literal["surplus"] = "surplus"

    @override
    def columns(self) -> tuple[str, ...]:
        return (SURPLUS,)

    @override
    def values(
        self, run: PlayedRun, reference: PlayedRun
    ) -> Mapping[str, Mapping[str, AgentValue]]:
        return {SURPLUS: dict(agent_surplus(run.outcome))}


def default_agent_outcomes() -> tuple[AgentOutcome, ...]:
    """Return every built-in agent outcome, the default of :class:`AgentTableConfig`.

    Returns
    -------
    tuple of AgentOutcome
        ``cutoffs``, ``activity``, ``prices`` and ``surplus``.
    """
    return (Cutoffs(), Activity(), Prices(), Surplus())


class AgentTableConfig(Component):
    """What the agent table records: agent-level measures and agent outcomes.

    Parameters
    ----------
    measures
        The agent-level measures of each agent's place in the network.
    outcomes
        The agent outcomes; by default every built-in one.

    Raises
    ------
    ValueError
        If a column would repeat, among the fixed columns (:data:`AGENT_COLUMNS`), the
        measures' and the outcomes'.

    Examples
    --------
    >>> from barnet.agent_table import AgentTableConfig
    >>> table = AgentTableConfig.model_validate({"measures": [{"kind": "degree"}]})
    >>> table.columns()[:8]
    ('run_id', 'reference', 'agent', 'group', 'type', 'depth', 'degree', 'cutoff')
    """

    measures: tuple[Annotated[AgentMeasure, agent_measures], ...] = ()
    outcomes: tuple[Annotated[AgentOutcome, agent_outcomes], ...] = default_agent_outcomes()

    @model_validator(mode="after")
    def _check_columns(self) -> Self:
        check_unique_columns(self.columns(), "the agent table")
        return self

    def columns(self) -> tuple[str, ...]:
        """Return the table's columns: fixed, then the measures', then the outcomes'.

        Returns
        -------
        tuple of str
            The column names, in order.
        """
        measured = tuple(measure.column() for measure in self.measures)
        outcomes = tuple(column for outcome in self.outcomes for column in outcome.columns())
        return (*AGENT_COLUMNS, *measured, *outcomes)

    def rows(
        self,
        run: PlayedRun,
        reference: PlayedRun,
        measured: Mapping[str, Mapping[str, MeasureValue]] | None = None,
    ) -> list[dict[str, AgentValue | str]]:
        """Return one row per agent of the run's market, without ``run_id`` and ``reference``.

        Parameters
        ----------
        run
            The run as played.
        reference
            Its reference run.
        measured
            The measures' values on the run's market, if already computed (the runner
            measures each market once); by default they are computed here.

        Returns
        -------
        list of dict
            One row per agent, in the market's order.
        """
        market = run.market
        if measured is None:
            measured = measure_agents(market, self.measures)
        outcomes = [outcome.values(run, reference) for outcome in self.outcomes]
        depths = run.depths()
        rows: list[dict[str, AgentValue | str]] = []
        for agent in market.agents:
            side = market.side(agent)
            row: dict[str, AgentValue | str] = {
                "agent": agent,
                "group": side,
                "type": market.v[agent] if side == "buyer" else market.c[agent],
                "depth": depths[agent],
            }
            for measure in self.measures:
                row[measure.column()] = measured[measure.column()][agent]
            for outcome, values in zip(self.outcomes, outcomes, strict=True):
                for column in outcome.columns():
                    row[column] = values[column][agent]
            rows.append(row)
        return rows
