"""The exact evaluator: period outcome distributions of stationary populations (design/05 §1.2)."""

import json

import pytest
from hypothesis import given, settings
from pydantic import ValidationError

from barnet.agents import FullyRational, populations
from barnet.evaluator import Offer, evaluate, evaluate_market
from barnet.examples import talamas_w
from barnet.market import BuyerSellerMarket
from barnet.market_config import MarketConfig
from barnet.run_config import RunConfig
from barnet.talamas import solve
from barnet.topologies import ExplicitTopology
from barnet.type_assignments import ExplicitTypes
from tests.approx import assert_all_close, assert_close
from tests.markets import random_markets

WEIGHT_TOL = 1e-14


def test_fully_rational_agents_in_market_w_trade_at_figure_3_prices():
    # Figure 3 prints the cutoffs rounded to integers (52, 48, 41, 39), so they are good
    # to 0.5. Each of the five agents proposes with probability 1/5, and every proposal
    # is to her preferred partner at that partner's cutoff.
    outcome = evaluate(RunConfig(market=talamas_w(delta=0.98), population=FullyRational()), 0)
    receivers = {i: offer.receiver for i, offer in outcome.offers.items() if offer is not None}
    assert receivers == {"b1": "s1", "s1": "b1", "b2": "s2", "s2": "b2", "b3": "s2"}
    prices = {i: offer.price for i, offer in outcome.offers.items() if offer is not None}
    assert_all_close(prices, {"b1": 48.0, "s1": 52.0, "b2": 39.0, "s2": 41.0, "b3": 39.0}, 0.5)
    assert all(isinstance(o, Offer) and o.accepted for o in outcome.offers.values())
    assert (outcome.trade_mass, outcome.rejection_mass, outcome.idle_mass) == (1.0, 0.0, 0.0)
    # b2 and b3 both pay s2's cutoff: one atom of mass 2/5.
    atoms = outcome.transaction_prices.atoms
    assert [round(atom.price) for atom in atoms] == [39, 41, 48, 52]
    # Weights are sums of fifths over their total of 1, each correct to an ulp (1.1e-16).
    weights = {i: atom.weight for i, atom in enumerate(atoms)}
    assert_all_close(weights, {0: 0.4, 1: 0.2, 2: 0.2, 3: 0.2}, 1e-15)


def _fully_rational_run(market: MarketConfig) -> RunConfig:
    return RunConfig(market=market, population=FullyRational())


def _benchmark(market: BuyerSellerMarket) -> dict[float, float]:
    """P(G, infinity; delta) from the solver by design/04 §2.7: each non-dummy proposer
    trades at her preferred partner's cutoff, weighted by q over the non-dummies."""
    equilibrium = solve(market)
    traders = [i for i in market.agents if equilibrium.pp[i] is not None]
    total = sum(market.q[i] for i in traders)
    weights: dict[float, float] = {}
    for i in traders:
        partner = equilibrium.pp[i]
        assert partner is not None
        price = equilibrium.rho[partner]
        weights[price] = weights.get(price, 0.0) + market.q[i] / total
    return weights


@settings(max_examples=150, deadline=None)
@given(market=random_markets(7))
def test_fully_rational_agents_reproduce_the_benchmark_distribution(market: BuyerSellerMarket):
    # The solver is this test's trusted input (validated by the tests/test_talamas_*
    # files); what is under test is that the agents play it and the evaluator weighs it
    # as design/04 §2.7 says.
    outcome = evaluate_market(market, FullyRational())
    dummies = set(solve(market).dummies)
    # Prices are the solver's own numbers, copied, so they match bitwise. Weights are
    # quotients of sums of at most 14 proposer probabilities (each below 1), summed in a
    # different order here: each differs by at most about 14 ulps of 1, 3e-15.
    expected = _benchmark(market)
    atoms = {atom.price: atom.weight for atom in outcome.transaction_prices.atoms}
    assert set(atoms) == set(expected)
    assert_all_close(atoms, expected, WEIGHT_TOL)
    assert outcome.rejection_mass == 0.0
    assert_close(outcome.idle_mass, sum(market.q[i] for i in dummies), WEIGHT_TOL)
    assert {i for i, offer in outcome.offers.items() if offer is None} == dummies
    assert_close(outcome.trade_mass + outcome.rejection_mass + outcome.idle_mass, 1.0, WEIGHT_TOL)


def test_moments_of_a_single_pair_match_the_hand_calculation():
    # n = 2, delta = 0.9: the buyer pays the seller's cutoff 9/20 and the seller receives
    # the buyer's cutoff 11/20, each with weight 1/2 (design/04 §2.4). Mean 1/2, variance
    # (1/20)**2 = 1/400. Value iteration-free: Algorithm A is exact to a few ulps.
    market = MarketConfig(
        topology=ExplicitTopology(buyers=("b0",), sellers=("s0",), links=(("b0", "s0"),)),
        types=ExplicitTypes(v={"b0": 1.0}, c={"s0": 0.0}),
        delta=0.9,
    )
    prices = evaluate(_fully_rational_run(market), 0).transaction_prices
    assert prices.mean is not None
    assert prices.variance is not None
    assert_close(prices.mean, 1 / 2, 1e-15)
    assert_close(prices.variance, 1 / 400, 1e-15)


def test_a_market_where_nobody_trades_has_no_transaction_prices():
    # b0's value is below s0's cost: both are dummies, every period is idle.
    market = MarketConfig(
        topology=ExplicitTopology(buyers=("b0",), sellers=("s0",), links=(("b0", "s0"),)),
        types=ExplicitTypes(v={"b0": 0.25}, c={"s0": 0.5}),
        delta=0.9,
    )
    outcome = evaluate(_fully_rational_run(market), 0)
    assert (outcome.trade_mass, outcome.rejection_mass, outcome.idle_mass) == (0.0, 0.0, 1.0)
    assert outcome.offers == {"b0": None, "s0": None}
    assert outcome.transaction_prices.atoms == ()
    assert outcome.transaction_prices.mean is None
    assert outcome.transaction_prices.variance is None


def _random_run() -> RunConfig:
    return RunConfig.model_validate(
        {
            "market": {
                "topology": {
                    "kind": "random_bipartite",
                    "n_b": 6,
                    "n_s": 5,
                    "link_probability": 0.5,
                },
                "types": {"kind": "uniform"},
                "delta": 0.95,
            },
            "population": {"kind": "fully_rational"},
        }
    )


def test_same_configuration_and_seed_give_the_same_evaluation():
    assert evaluate(_random_run(), 7) == evaluate(_random_run(), 7)
    assert evaluate(_random_run(), 7) != evaluate(_random_run(), 8)


def test_run_configuration_round_trips_through_json():
    run = _random_run()
    assert RunConfig.model_validate_json(run.model_dump_json()) == run
    assert run.model_dump()["schema_version"] == 1


def test_run_configuration_schema_lists_the_population_kinds():
    schema = json.dumps(RunConfig.model_json_schema())
    for kind in populations.kinds():
        assert f'"{kind}"' in schema


def test_unknown_population_kind_is_rejected_with_the_known_kinds():
    data = _random_run().model_dump()
    data["population"] = {"kind": "telepathic"}
    with pytest.raises(ValidationError, match="fully_rational"):
        RunConfig.model_validate(data)
