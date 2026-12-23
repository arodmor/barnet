"""Breakdown costs on the market, in payoffs and metrics.

A rejected offer costs its proposer c^pro and the approached agent c^app (``design/01``
§8). Zero-cost configurations
keep every key and result; runs this version cannot compute are refused when the
configuration is validated.
"""

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from barnet import (
    BipartiteNetwork,
    BuyerSellerMarket,
    MarketConfig,
    RunConfig,
    talamas_m_double_prime,
    talamas_m_prime,
    talamas_w,
)
from barnet.evaluator import evaluate
from barnet.experiments import ExperimentConfig, run_experiment, run_id, run_seed
from barnet.metric_columns import BreakdownCostMetric, NetworkMetric, default_metrics
from barnet.metrics import Outcome, agent_surplus, breakdown_cost, welfare
from barnet.talamas import CutoffSystem, market_system, solve
from tests.approx import assert_all_close, assert_close
from tests.experiment_support import RANDOM_3X3

W: dict[str, Any] = talamas_w(delta=0.95).model_dump(mode="json")


def _with_costs(market: dict[str, Any], proposer: float, approached: float) -> dict[str, Any]:
    return market | {"breakdown_cost": {"proposer": proposer, "approached": approached}}


def _without_field(market: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in market.items() if key != "breakdown_cost"}


# --- The configuration ---------------------------------------------------------------


def test_breakdown_cost_defaults_to_zero_and_is_always_in_the_dump():
    config = MarketConfig.model_validate(_without_field(W))
    assert config.breakdown_cost.proposer == 0.0
    assert config.breakdown_cost.approached == 0.0
    assert config.model_dump(mode="json")["breakdown_cost"] == {
        "proposer": 0.0,
        "approached": 0.0,
    }


@pytest.mark.parametrize(
    ("proposer", "approached", "message"),
    [
        (-0.1, 0.0, "greater than or equal to 0"),
        (0.1, -0.1, "greater than or equal to 0"),
        (math.inf, 0.0, "finite"),
        (0.1, math.nan, "finite"),
        (0.0, 0.1, "proposer cost must be positive"),
    ],
)
def test_configuration_refuses_invalid_costs(proposer: float, approached: float, message: str):
    with pytest.raises(ValidationError, match=message):
        MarketConfig.model_validate(_with_costs(W, proposer, approached))


def test_built_market_carries_both_costs():
    config = MarketConfig.model_validate(_with_costs(W, 0.1, 0.05))
    market = config.build(run_seed=0)
    assert (market.proposer_cost, market.approached_cost) == (0.1, 0.05)


def test_axes_on_both_costs_find_their_paths_from_a_zero_cost_base():
    config = ExperimentConfig.model_validate(
        {
            "name": "costs",
            "base": {"market": W, "population": {"kind": "fully_rational"}, "arithmetic": "exact"},
            "axes": [
                {
                    "zip": [
                        {"path": "market.breakdown_cost.proposer", "values": [0.1, 0.1]},
                        {"path": "market.breakdown_cost.approached", "values": [0.0, 0.05]},
                    ]
                }
            ],
            "seed": 1,
            "metrics": [{"kind": "rates"}],
        }
    )
    costs = [point.run.market.breakdown_cost for point in config.grid()]
    assert [(c.proposer, c.approached) for c in costs] == [(0.1, 0.0), (0.1, 0.05)]


# --- The market ------------------------------------------------------------------------

NETWORK = BipartiteNetwork(buyers=("b",), sellers=("s",), links=(("b", "s"),))


def _market(
    delta: dict[str, float] | None = None, proposer_cost: float = 0.0, approached_cost: float = 0.0
) -> BuyerSellerMarket:
    return BuyerSellerMarket(
        NETWORK,
        {"b": 1.0},
        {"s": 0.0},
        delta or {"b": 0.9, "s": 0.9},
        proposer_cost=proposer_cost,
        approached_cost=approached_cost,
    )


def test_market_costs_default_to_zero():
    market = _market()
    assert (market.proposer_cost, market.approached_cost) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("proposer", "approached", "message"),
    [
        (-0.1, 0.0, "proposer_cost must be finite and at least 0"),
        (math.nan, 0.0, "proposer_cost must be finite and at least 0"),
        (0.1, math.inf, "approached_cost must be finite"),
        (0.0, 0.1, "proposer_cost must be positive"),
    ],
)
def test_market_refuses_invalid_costs(proposer: float, approached: float, message: str):
    with pytest.raises(ValueError, match=message):
        _market(proposer_cost=proposer, approached_cost=approached)


def test_market_refuses_heterogeneous_discount_factors_with_an_approached_cost():
    with pytest.raises(ValueError, match="common discount factor"):
        _market({"b": 0.9, "s": 0.8}, proposer_cost=0.1, approached_cost=0.05)


def test_market_allows_heterogeneous_discount_factors_with_a_proposer_cost_alone():
    market = _market({"b": 0.9, "s": 0.8}, proposer_cost=0.1)
    assert market.proposer_cost == 0.1


# --- Keyed identity --------------------------------------------------------------------

# Captured from barnet before breakdown costs existed (commit 8041644), with the code
# fingerprint replaced by "fp": every key of a zero-cost configuration must stay these.
TODAY_SEEDS = (6079993437995087298, 2292516008273514735, 3998555514373019809, 9204841030728755375)
TODAY_RUN_IDS = (
    "d5a8901813410b3eb5bb69697340f2441218fa31781006340d3cae2c255bfbfa",
    "bc946c676546f8cc8efdd2f88c686fe3d87560ffbade8420ad304f2bdacb8cd1",
    "d8bcb599246bb89791a12788eb12abc578ae4a34c1b1daa71af597a7d005c604",
    "e8234dea200ef3d0886855484d25367cca1efffc671fe3b8f8597498c65164b6",
)
TODAY_REFERENCE_RUN_IDS = (
    "398cd34fc31d06caefb28736b5ebab44a700446d16c111f2582912e49b52e4b8",
    "72a54655bc753c70d250b09469042d9055031a2737636bb2f0b07664fc341093",
    "6a3ab100cf813464cea06a7badacbd8ffffe0b4a9a16ecc52ea719e6cd981fc5",
    "deaa16ea512270dee136c335b6e533e45089f7aa31bca18eca63d09fa6b8268c",
)
TODAY_CHECKED = {*TODAY_RUN_IDS[2:], *TODAY_REFERENCE_RUN_IDS[:3]}


def _keyed_experiment(market: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "keys",
            "base": {"market": market, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, None]}],
            "replications": 2,
            "seed": 7,
            "pairing": "independent",
            "metrics": [{"kind": "rates"}],
            "cross_check": {"fraction": 0.5, "periods": 50},
        }
    )


@pytest.mark.parametrize(
    "market", [_without_field(W), _with_costs(W, 0.0, 0.0)], ids=["absent", "explicit zeros"]
)
def test_zero_cost_keys_are_those_of_a_configuration_without_costs(
    market: dict[str, Any], tmp_path: Path
):
    result = run_experiment(_keyed_experiment(market), tmp_path, fingerprint="fp")
    table = result.table
    arms, references = table[~table["reference"]], table[table["reference"]]
    assert tuple(arms["run_seed"]) == TODAY_SEEDS
    assert tuple(arms["run_id"]) == TODAY_RUN_IDS
    assert tuple(references["run_seed"]) == TODAY_SEEDS
    assert tuple(references["run_id"]) == TODAY_REFERENCE_RUN_IDS
    assert set(result.cross_checks["run_id"]) == TODAY_CHECKED


def test_a_positive_cost_is_keyed():
    def run(proposer: float) -> RunConfig:
        return RunConfig.model_validate(
            {
                "market": _with_costs(W, proposer, 0.0),
                "population": {"kind": "fully_rational"},
                "arithmetic": "exact",
            }
        )

    config = ExperimentConfig.model_validate(
        {"name": "k", "base": run(0.0).model_dump(mode="json"), "seed": 7}
    )
    free, costly = run(0.0), run(0.1)
    assert run_seed(7, 0, free) != run_seed(7, 0, costly)
    assert run_id(config, free, 1, "fp") != run_id(config, costly, 1, "fp")


# --- Refusals at validation ------------------------------------------------------------


@pytest.mark.parametrize(("proposer", "approached"), [(0.1, 0.0), (0.1, 0.05)])
def test_float_runs_with_a_positive_cost_are_refused(proposer: float, approached: float):
    with pytest.raises(ValidationError, match="exact"):
        RunConfig.model_validate(
            {
                "market": _with_costs(W, proposer, approached),
                "population": {"kind": "fully_rational"},
            }
        )


def _costly_experiment(**fields: Any) -> dict[str, Any]:
    return {
        "name": "costly",
        "base": {"market": W, "population": {"kind": "fully_rational"}, "arithmetic": "exact"},
        "axes": [{"path": "market.breakdown_cost.proposer", "values": [0.0, 0.1]}],
        "seed": 1,
        "metrics": [{"kind": "rates"}],
    } | fields


SIMULATION: dict[str, Any] = {
    "chains": 2,
    "initial_periods": 400,
    "max_periods": 1_600,
    "batches": 10,
    "target": {"metric": "trade_rate", "half_width": 0.05},
}


@pytest.mark.parametrize(
    "block",
    [{"simulation": SIMULATION}, {"cross_check": {"fraction": 0.5, "periods": 10}}],
    ids=["simulation", "cross_check"],
)
def test_experiments_that_simulate_a_positive_cost_are_refused(block: dict[str, Any]):
    name = next(iter(block))
    with pytest.raises(ValidationError, match=rf"grid point 1.*{name}.*exact"):
        ExperimentConfig.model_validate(_costly_experiment(**block))


def test_a_sampled_positive_cost_with_a_cross_check_is_refused():
    sample = {
        "method": "saltelli",
        "size": 2,
        "parameters": [{"path": "market.breakdown_cost.proposer", "low": 0.01, "high": 0.1}],
    }
    with pytest.raises(ValidationError, match=r"sample point 0.*cross_check"):
        ExperimentConfig.model_validate(
            _costly_experiment(
                axes=[], sample=sample, cross_check={"fraction": 0.5, "periods": 10}
            )
        )


def test_zero_cost_experiments_still_simulate():
    base = {"market": W, "population": {"kind": "fully_rational"}}
    block = {"cross_check": {"fraction": 0.5, "periods": 10}}
    config = ExperimentConfig.model_validate(_costly_experiment(axes=[], base=base, **block))
    assert config.cross_check is not None


# --- Realized payoffs ------------------------------------------------------------------

PAYOFF_MARKET: dict[str, Any] = {
    "topology": {
        "kind": "explicit",
        "buyers": ["b0", "b1", "b2"],
        "sellers": ["s0", "s1"],
        "links": [["b0", "s0"], ["b1", "s0"], ["b1", "s1"], ["b2", "s1"]],
    },
    "types": {
        "kind": "explicit",
        "v": {"b0": 1.0, "b1": 0.8, "b2": 0.3},
        "c": {"s0": 0.0, "s1": 0.2},
    },
    "delta": 0.9,
    "breakdown_cost": {"proposer": 0.125, "approached": 0.0625},
}
# Each agent proposes with probability 1/5:
# - b0 offers s0 0.5 >= 0.4: trade, b0 gains 0.5 and s0 0.5;
# - b1 offers s0 0.3 < 0.4: rejected, b1 pays c^pro and s0 pays c^app;
# - b2 makes no offer;
# - s0 offers b0 0.6 <= 0.6: trade, b0 gains 0.4 and s0 0.6;
# - s1 offers b2 0.5 > 0.3: rejected, s1 pays c^pro and b2 pays c^app.
PAYOFF_STRATEGIES: dict[str, Any] = {
    "b0": {"receiver": "s0", "offer": 0.5, "cutoff": 0.6},
    "b1": {"receiver": "s0", "offer": 0.3, "cutoff": 0.7},
    "b2": {"cutoff": 0.3},
    "s0": {"receiver": "b0", "offer": 0.6, "cutoff": 0.4},
    "s1": {"receiver": "b2", "offer": 0.5, "cutoff": 0.1},
}
# The sums have at most five terms of size at most 0.22, each carrying at most three
# roundings (the weight 1/5, a product, a difference) of unit roundoff 2**-53, and the
# expected decimals carry one more: far below 1e-15.
PAYOFF_TOL = 1e-15


def _payoff_outcome() -> Outcome:
    run = RunConfig.model_validate(
        {
            "market": PAYOFF_MARKET,
            "population": {"kind": "explicit_strategy", "strategies": PAYOFF_STRATEGIES},
            "arithmetic": "exact",
        }
    )
    return Outcome.of_run(run, run_seed=0)


def test_welfare_is_gains_from_trade_net_of_breakdown_costs():
    # Gains 2/5 (two trades of surplus 1); rejection mass 2/5 at 0.125 + 0.0625 each.
    assert_close(welfare(_payoff_outcome()), 0.4 - 0.4 * 0.1875, PAYOFF_TOL)


def test_breakdown_cost_is_the_costs_paid_per_period():
    assert_close(breakdown_cost(_payoff_outcome()), 0.075, PAYOFF_TOL)


def test_agent_surplus_charges_proposers_and_approached_agents_their_own_costs():
    surplus = agent_surplus(_payoff_outcome())
    expected = {
        "b0": (0.5 + 0.4) / 5,
        "b1": -0.125 / 5,
        "b2": -0.0625 / 5,
        "s0": (0.5 + 0.6) / 5 - 0.0625 / 5,
        "s1": -0.125 / 5,
    }
    assert_all_close(surplus, expected, PAYOFF_TOL)
    assert_close(math.fsum(surplus.values()), welfare(_payoff_outcome()), PAYOFF_TOL)


def test_breakdown_cost_metric_records_its_column_and_is_not_a_default():
    outcome = _payoff_outcome()
    metric = BreakdownCostMetric()
    assert metric.columns() == ("breakdown_cost",)
    assert metric.smooth_columns() == ("breakdown_cost",)
    value = metric.values(outcome, outcome)["breakdown_cost"]
    assert isinstance(value, float)
    assert_close(value, 0.075, PAYOFF_TOL)
    assert "breakdown_cost" not in {name for m in default_metrics() for name in m.columns()}


def test_breakdown_cost_is_zero_without_costs():
    run = RunConfig.model_validate(
        {"market": W, "population": {"kind": "local_talamas", "depth": 1}}
    )
    assert breakdown_cost(Outcome.of_run(run, run_seed=0)) == 0.0


# --- The solver ------------------------------------------------------------------------


def test_the_exact_market_system_carries_the_approached_cost_as_a_fraction():
    market = MarketConfig.model_validate(_with_costs(W, 0.1, 0.05)).build(run_seed=0)
    assert market_system(market, "exact").approached_cost == Fraction(1, 20)
    assert market_system(MarketConfig.model_validate(W).build(0), "exact").approached_cost == 0


@pytest.mark.parametrize("cost", [-0.1, math.inf])
def test_a_cutoff_system_refuses_an_invalid_approached_cost(cost: float):
    with pytest.raises(ValueError, match="approached cost must be finite and at least 0"):
        CutoffSystem(
            {"b": "buyer", "s": "seller"},
            {"b": 1.0, "s": 0.0},
            (("b", "s"),),
            {"b": 0.5, "s": 0.5},
            {"b": 0.5, "s": 0.5},
            approached_cost=cost,
        )


def test_fully_rational_agents_with_an_approached_cost_make_no_rejected_offer():
    # In an equilibrium every offer is made at the receiver's acceptance cutoff (the
    # note, Prop. 1.1), so the benchmark has no rejections and pays no breakdown cost.
    run = RunConfig.model_validate(
        {
            "market": _with_costs(W, 0.1, 0.05),
            "population": {"kind": "fully_rational"},
            "arithmetic": "exact",
        }
    )
    assert evaluate(run, 0).rejection_mass == 0
    assert breakdown_cost(Outcome.of_run(run, 0)) == 0.0


def test_unbounded_local_agents_with_an_approached_cost_evaluate_as_fully_rational():
    # Local models carry the costs, q and delta, so at unbounded depth each
    # agent's model is the market and its selection the benchmark's.
    def run(population: dict[str, Any]) -> RunConfig:
        return RunConfig.model_validate(
            {"market": _with_costs(W, 0.1, 0.05), "population": population, "arithmetic": "exact"}
        )

    local = evaluate(run({"kind": "local_talamas", "depth": None}), 0)
    assert local == evaluate(run({"kind": "fully_rational"}), 0)
    assert local.rejection_mass == 0


def test_a_proposer_cost_alone_keeps_talamas_equilibrium():
    free = MarketConfig.model_validate(W).build(run_seed=0)
    costly = MarketConfig.model_validate(_with_costs(W, 0.1, 0.0)).build(run_seed=0)
    assert solve(costly, arithmetic="exact") == solve(free, arithmetic="exact")


# --- Zero cost changes nothing -----------------------------------------------------------


EXAMPLES = {
    "W": talamas_w(delta=0.95).model_dump(mode="json"),
    "M'": talamas_m_prime(delta=0.95).model_dump(mode="json"),
    "M''": talamas_m_double_prime(delta=0.95).model_dump(mode="json"),
}
EVERY_METRIC = (*default_metrics(), NetworkMetric(), BreakdownCostMetric())


@pytest.mark.parametrize(
    ("market", "run_seed"),
    [*((market, 0) for market in EXAMPLES.values()), *((RANDOM_3X3, seed) for seed in range(4))],
    ids=[*EXAMPLES, *(f"random-3x3-seed-{seed}" for seed in range(4))],
)
@pytest.mark.parametrize("arithmetic", ["float", "exact"])
@pytest.mark.parametrize(
    "population", [{"kind": "fully_rational"}, {"kind": "local_talamas", "depth": 1}]
)
def test_zero_costs_change_no_evaluation_or_metric(
    market: dict[str, Any], run_seed: int, arithmetic: str, population: dict[str, Any]
):
    def run(market: dict[str, Any]) -> RunConfig:
        return RunConfig.model_validate(
            {"market": market, "population": population, "arithmetic": arithmetic}
        )

    absent, zeros = run(_without_field(market)), run(_with_costs(market, 0.0, 0.0))
    assert evaluate(absent, run_seed) == evaluate(zeros, run_seed)
    a, z = Outcome.of_run(absent, run_seed), Outcome.of_run(zeros, run_seed)
    for metric in EVERY_METRIC:
        assert metric.values(a, a) == metric.values(z, z)
