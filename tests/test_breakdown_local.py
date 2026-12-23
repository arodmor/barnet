"""Depth-k agents anticipate breakdown costs.

Local models carry the market's approached cost and its true q and delta, and are solved
by the same selection as the benchmark.
Only truncation is allowed with costs.
"""

import math
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, override

import pytest

from barnet import RunConfig
from barnet.agents import (
    Agent,
    FullyRational,
    FullyRationalAgent,
    LocalTalamas,
    StationaryAgent,
)
from barnet.arithmetic import EXACT
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.local_models import (
    InducedSubgraph,
    LocalCutoffs,
    LocalModel,
    LocalNetwork,
    Pessimistic,
    Prior,
    TreeUnravelling,
    Truncation,
    local_cutoffs,
    local_cutoffs_in,
    local_networks,
    unbounded_cutoffs,
)
from barnet.metrics import Outcome, breakdown_cost, welfare
from barnet.talamas import CutoffSystem, market_system
from barnet.testing import check_local_network
from tests.approx import assert_close
from tests.breakdown_survey import FIXTURE, survey_entry, survey_market

F = Fraction

# --- Local networks carry the cost, q and delta -------------------------------------------


@pytest.mark.parametrize(
    "network", [InducedSubgraph(), TreeUnravelling()], ids=["induced", "tree"]
)
@pytest.mark.parametrize("depth", [1, 2, None])
def test_local_models_carry_the_markets_cost_and_true_q_and_delta(
    network: LocalNetwork, depth: int | None
):
    system = market_system(survey_market(survey_entry("survey-0"), "1/20"), "exact")
    for agent in system.agents:
        model = network.build(system, agent, depth)
        assert model.system.approached_cost == F(1, 20)
        # The market's true values, not renormalized over the nodes the agent sees.
        assert {n: model.system.q[n] for n in model.agent_of} == {
            n: system.q[i] for n, i in model.agent_of.items()
        }
        assert {n: model.system.delta[n] for n in model.agent_of} == {
            n: system.delta[i] for n, i in model.agent_of.items()
        }


@local_networks.register
class _Dropping(LocalNetwork):
    """The induced model, losing one of the inputs the costs need."""

    kind: Literal["test_dropping"] = "test_dropping"
    drop: Literal["cost", "q", "inputs"] = "cost"

    @override
    def build[N: (float, Fraction)](
        self, system: CutoffSystem[N], agent: str, depth: int | None
    ) -> LocalModel[N]:
        model = InducedSubgraph().build(system, agent, depth)
        local = model.system
        if self.drop == "cost":
            return replace(model, system=replace(local, approached_cost=local.zero))
        if self.drop == "inputs":
            # Keeps the cost but loses q and delta: the system itself refuses it.
            return replace(model, system=replace(local, q={}, delta={}))
        # Renormalize q over the nodes seen, keeping chi consistent: a wrong q.
        total = sum(local.q.values(), local.zero)
        q = {n: p / total for n, p in local.q.items()}
        chi = {n: local.delta[n] * q[n] / (1 - local.delta[n] + local.delta[n] * q[n]) for n in q}
        omega = {n: 1 - x for n, x in chi.items()}
        return replace(model, system=replace(local, q=q, chi=chi, omega=omega))


@pytest.mark.parametrize("drop", ["cost", "q"])
def test_a_local_model_that_loses_the_cost_or_q_raises(drop: Literal["cost", "q"]):
    system = market_system(survey_market(survey_entry("survey-0"), "1/20"), "exact")
    with pytest.raises(ValueError, match="does not carry"):
        local_cutoffs_in(system, system.agents[0], 1, _Dropping(drop=drop), Truncation())


@pytest.mark.parametrize("drop", ["cost", "q"])
def test_an_unbounded_local_model_that_loses_the_cost_or_q_raises(drop: Literal["cost", "q"]):
    system = market_system(survey_market(survey_entry("survey-0"), "1/20"), "exact")
    with pytest.raises(ValueError, match="does not carry"):
        unbounded_cutoffs(system, system.agents, _Dropping(drop=drop), Truncation())


def test_the_local_network_contract_check_verifies_the_carried_cost():
    # The built-in local networks pass it (tests/test_contracts.py).
    with pytest.raises(AssertionError, match="carry"):
        check_local_network(_Dropping(drop="cost"))


def test_the_contract_check_reports_a_local_network_that_fails_to_build_with_costs():
    with pytest.raises(AssertionError, match=r"carry: .*needs every agent's q and delta"):
        check_local_network(_Dropping(drop="inputs"))


def test_the_contract_check_keeps_a_markets_own_approached_cost():
    market = survey_market(survey_entry("survey-0"), "1/20")
    check_local_network(InducedSubgraph(), market)
    with pytest.raises(AssertionError, match="carry"):
        check_local_network(_Dropping(drop="q"), market)


# --- Refusals ----------------------------------------------------------------------------


@pytest.mark.parametrize("boundary", [Pessimistic(), Prior()], ids=["pessimistic", "prior"])
def test_local_talamas_refuses_other_boundary_rules_with_an_approached_cost(boundary: Any):
    market = survey_market(survey_entry("survey-0"), "1/20")
    population = LocalTalamas(depth=1, boundary=boundary)
    with pytest.raises(ValueError, match=r"its bias with costs is an open question"):
        population.build(market, EXACT)


@pytest.mark.parametrize("boundary", ["pessimistic", "prior"])
def test_a_run_configuration_refuses_other_boundary_rules_with_an_approached_cost(boundary: str):
    entry = survey_entry("survey-0")
    with pytest.raises(ValueError, match=r"its bias with costs is an open question"):
        RunConfig.model_validate(
            {
                "market": _market_config(entry, 0.05),
                "population": {
                    "kind": "local_talamas",
                    "depth": 1,
                    "boundary": {"kind": boundary},
                },
                "arithmetic": "exact",
            }
        )


def test_a_pessimistic_local_solve_with_an_approached_cost_is_refused_by_the_solver():
    market = survey_market(survey_entry("survey-0"), "1/20")
    with pytest.raises(ValueError, match="pinned agents"):
        local_cutoffs(market, market.agents[0], 1, InducedSubgraph(), Pessimistic(), EXACT)


def test_a_prior_local_solve_with_an_approached_cost_is_refused():
    # A stand-in stands for no agent, so it has no true q or delta to carry.
    market = survey_market(survey_entry("survey-0"), "1/20")
    with pytest.raises(ValueError, match="needs every agent's q and delta"):
        local_cutoffs(market, market.agents[0], 1, InducedSubgraph(), Prior(), EXACT)


# --- Rounds -------------------------------------------------------------------------------


def test_local_cutoffs_report_their_models_rounds():
    # ties-first-0 at c^app = 1/5 takes one round of best responses (the fixture); at
    # unbounded depth every agent's model is that market.
    entry = survey_entry("ties-first-0")
    market = survey_market(entry, "1/5")
    cutoffs = local_cutoffs(market, market.agents[0], None, InducedSubgraph(), Truncation(), EXACT)
    assert cutoffs.rounds == entry["selections"]["1/5"]["rounds"] == 1


# --- Unbounded depth is the benchmark -------------------------------------------------------


def _play(agents: Mapping[str, Agent[F]]) -> dict[str, tuple[object, ...]]:
    """Each agent's receiver, offer and cutoff: everything she does in a period."""
    played: dict[str, tuple[object, ...]] = {}
    for i, agent in agents.items():
        receiver = agent.choose_receiver()
        offer = None if receiver is None else agent.offer(receiver)
        assert isinstance(agent, FullyRationalAgent | StationaryAgent)
        played[i] = (receiver, offer, agent.cutoff)
    return played


UNBOUNDED_CASES = [
    (e, cost)
    for e in (*FIXTURE["markets"][:20], *FIXTURE["tie_markets"], *FIXTURE["cycle_markets"])
    for cost in e["selections"]
]


@pytest.mark.parametrize(
    ("entry", "cost"), UNBOUNDED_CASES, ids=[f"{e['name']}@{c}" for e, c in UNBOUNDED_CASES]
)
def test_unbounded_local_talamas_plays_as_fully_rational(entry: dict[str, Any], cost: str):
    market = survey_market(entry, cost)
    local = _play(LocalTalamas(depth=None).build(market, EXACT))
    rational = _play(FullyRational().build(market, EXACT))
    assert local == rational
    assert len(local) == len(market.agents)


# --- Tree unravelling and the induced subgraph coincide on a tree ---------------------------


def _by_agent(cutoffs: LocalCutoffs[F]) -> tuple[object, ...]:
    """The local cutoffs with node ids replaced by the agents they stand for."""
    agent_of = cutoffs.agent_of
    ties = {
        agent_of[t.agent]: tuple(None if o is None else agent_of[o] for o in t.options)
        for t in cutoffs.ties
    }
    nodes = {agent_of[node]: rho for node, rho in cutoffs.nodes.items()}
    return (cutoffs.own, dict(cutoffs.neighbors), cutoffs.receiver, cutoffs.rounds, ties, nodes)


@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5, None])
def test_tree_unravelling_and_the_induced_subgraph_agree_on_a_tree_market(depth: int | None):
    # survey-78 is a forest; at c^app = 1/5 some local selections take a round, so the
    # models' selections, not only Algorithm A, are compared.
    market = survey_market(survey_entry("survey-78"), "1/5")
    for agent in market.agents:
        induced = local_cutoffs(market, agent, depth, InducedSubgraph(), Truncation(), EXACT)
        tree = local_cutoffs(market, agent, depth, TreeUnravelling(), Truncation(), EXACT)
        assert _by_agent(tree) == _by_agent(induced)


def test_some_local_selection_on_the_tree_market_takes_a_round():
    market = survey_market(survey_entry("survey-78"), "1/5")
    rounds = [
        local_cutoffs(market, agent, depth, TreeUnravelling(), Truncation(), EXACT).rounds
        for agent in market.agents
        for depth in (1, 2, 3)
    ]
    assert max(rounds) == 1


# --- An experiment over depths -----------------------------------------------------------


def _market_config(entry: dict[str, Any], approached: float) -> dict[str, Any]:
    return {
        "topology": {
            "kind": "explicit",
            "buyers": list(entry["values"]),
            "sellers": list(entry["costs"]),
            "links": entry["links"],
        },
        "types": {
            "kind": "explicit",
            "v": {b: float(F(x)) for b, x in entry["values"].items()},
            "c": {s: float(F(x)) for s, x in entry["costs"].items()},
        },
        "delta": float(F(entry["delta"])),
        "breakdown_cost": {"proposer": 0.01, "approached": approached},
    }


def test_an_exact_experiment_over_depths_records_rejections_costs_and_net_welfare(
    tmp_path: Path,
):
    # survey-21 at c^app = 1/20: depth-1, -2 and -3 agents make offers that are rejected.
    config = ExperimentConfig.model_validate(
        {
            "name": "depths-with-costs",
            "base": {
                "market": _market_config(survey_entry("survey-21"), 0.05),
                "population": {"kind": "local_talamas", "depth": 1},
                "arithmetic": "exact",
            },
            "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
            "seed": 1,
            "metrics": [
                {"kind": "rates"},
                {"kind": "welfare"},
                {"kind": "breakdown_cost"},
                {"kind": "dispersion_gap"},
            ],
        }
    )
    experiment = run_experiment(config, tmp_path, fingerprint="fp")
    rows = experiment.table.to_dict("records")
    reference = next(r for r in rows if r["reference"])
    by_depth = {r["population.depth"]: r for r in rows if not r["reference"]}
    depths = [by_depth[k] for k in (1, 2, 3)]
    assert all(r["rejection_rate"] > 0 for r in depths)
    for row in (*depths, by_depth[None]):
        # c^pro + c^app = 0.06 per rejected offer; a product and a sum of floats.
        assert_close(row["breakdown_cost"], 0.06 * row["rejection_rate"], 1e-15)
    # Unbounded depth is the benchmark: no rejections, the same net welfare, no gap.
    unbounded = by_depth[None]
    assert (unbounded["rejection_rate"], unbounded["breakdown_cost"]) == (0.0, 0.0)
    assert unbounded["welfare"] == reference["welfare"]
    assert unbounded["dispersion_gap"] == 0.0


def test_welfare_with_rejected_offers_is_net_of_the_breakdown_costs():
    run = RunConfig.model_validate(
        {
            "market": _market_config(survey_entry("survey-21"), 0.05),
            "population": {"kind": "local_talamas", "depth": 1},
            "arithmetic": "exact",
        }
    )
    outcome = Outcome.of_run(run, 0)
    gains = math.fsum(r.weight * outcome.market.surplus(*outcome.pair(r)) for r in outcome.trades)
    assert breakdown_cost(outcome) > 0
    # One subtraction of two sums of at most a few dozen float terms.
    assert_close(welfare(outcome), gains - breakdown_cost(outcome), 1e-15)
