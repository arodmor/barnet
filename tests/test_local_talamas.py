"""Depth-k local Talamas agents (L1, design/03 §1.4): local cutoffs and evaluations."""

from typing import Any

import pytest
from hypothesis import given, settings
from pydantic import ValidationError

from barnet.agents import FullyRational, LocalTalamas
from barnet.arithmetic import FLOAT
from barnet.evaluator import Offer, evaluate, evaluate_market
from barnet.examples import talamas_w
from barnet.local_models import (
    InducedSubgraph,
    Pessimistic,
    Prior,
    TreeUnravelling,
    Truncation,
    local_cutoffs,
)
from barnet.market import BuyerSellerMarket
from barnet.run_config import RunConfig
from tests.approx import assert_all_close, assert_close
from tests.markets import random_markets

# design/05 §1.2 and design/03 §1.4 print prices to two decimals and one decimal.
TWO_DECIMALS = 0.005
ONE_DECIMAL = 0.05
# Masses and weights are sums of fifths (each q = 0.2 rounded to an ulp of 1, 1.1e-16)
# and their quotients: a few ulps, well under 1e-15.
MASS_TOL = 1e-15


def _w_run(population: dict[str, Any], arithmetic: str = "float") -> RunConfig:
    return RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.98).model_dump(),
            "population": population,
            "arithmetic": arithmetic,
        }
    )


def test_market_w_at_depth_1_matches_the_worked_example():
    # design/05 §1.2: four trades at 39.03, 40.97, 47.57 and 52.43 (mass 1/5 each) and
    # b3's offer to s1, which s1 rejects (mass 1/5).
    outcome = evaluate(_w_run({"kind": "local_talamas", "depth": 1}), 0)
    assert_close(outcome.trade_mass, 0.8, MASS_TOL)
    assert_close(outcome.rejection_mass, 0.2, MASS_TOL)
    offer = outcome.offers["b3"]
    assert isinstance(offer, Offer)
    assert (offer.receiver, offer.accepted) == ("s1", False)
    prices = {i: atom.price for i, atom in enumerate(outcome.transaction_prices.atoms)}
    assert_all_close(prices, {0: 39.03, 1: 40.97, 2: 47.57, 3: 52.43}, TWO_DECIMALS)
    weights = {i: atom.weight for i, atom in enumerate(outcome.transaction_prices.atoms)}
    assert_all_close(weights, dict.fromkeys(range(4), 0.25), MASS_TOL)


def test_market_w_at_depth_2_has_no_rejections():
    # design/05 §1.2: no rejections, and 39.03 with mass 0.4.
    outcome = evaluate(_w_run({"kind": "local_talamas", "depth": 2}), 0)
    assert outcome.rejection_mass == 0
    lowest = outcome.transaction_prices.atoms[0]
    assert_close(lowest.price, 39.03, TWO_DECIMALS)
    assert_close(lowest.weight, 0.4, MASS_TOL)


def test_b3_local_cutoffs_under_truncation_match_the_worked_example():
    # design/03 §1.4: at depth 1, b3 sees s1 and s2 but not their other buyers, and
    # estimates their cutoffs as 23.8 and 25.6.
    market = talamas_w(delta=0.98).build(run_seed=0)
    cutoffs = local_cutoffs(market, "b3", 1, InducedSubgraph(), Truncation(), FLOAT)
    assert_all_close(cutoffs.neighbors, {"s1": 23.8, "s2": 25.6}, ONE_DECIMAL)
    assert cutoffs.receiver == "s1"


NETWORKS = (InducedSubgraph(), TreeUnravelling())
RULES = (Truncation(), Pessimistic(), Prior())


@settings(max_examples=30, deadline=None)
@given(market=random_markets(5))
def test_unbounded_depth_is_full_rationality_exactly(market: BuyerSellerMarket):
    rational = evaluate_market(market, FullyRational(), arithmetic="exact")
    for network in NETWORKS:
        for rule in RULES:
            population = LocalTalamas(depth=None, local_network=network, boundary=rule)
            assert evaluate_market(market, population, arithmetic="exact") == rational


@settings(max_examples=25, deadline=None)
@given(market=random_markets(5))
def test_exact_and_float_depth_k_evaluations_agree(market: BuyerSellerMarket):
    # Each local model is solved like a market (see test_evaluator_exact for the 1e-12
    # bound); local systems are subsystems of the market's, with the same chi.
    populations = [
        LocalTalamas(depth=depth, local_network=network, boundary=rule)
        for depth in (1, 2)
        for network in NETWORKS
        for rule in RULES
    ]
    for population in populations:
        exact = evaluate_market(market, population, arithmetic="exact")
        floating = evaluate_market(market, population)
        exact_prices = {i: float(a.price) for i, a in enumerate(exact.transaction_prices.atoms)}
        float_prices = {i: a.price for i, a in enumerate(floating.transaction_prices.atoms)}
        assert_all_close(exact_prices, float_prices, 1e-12)
        assert_close(exact.rejection_mass, floating.rejection_mass, 1e-12)


@pytest.mark.parametrize(
    ("population", "message"),
    [
        ({"kind": "local_talamas", "depth": 0}, "greater than or equal to 1"),
        ({"kind": "local_talamas", "depth": 1.0}, "valid integer"),
        ({"kind": "local_talamas", "depth": "2"}, "valid integer"),
        ({"kind": "local_talamas", "depth": True}, "valid integer"),
        ({"kind": "local_talamas", "depth": 1, "local_network": {"kind": "x"}}, "induced"),
        ({"kind": "local_talamas", "depth": 1, "boundary": {"kind": "x"}}, "truncation"),
    ],
)
def test_invalid_local_talamas_configurations_are_rejected(
    population: dict[str, Any], message: str
):
    with pytest.raises(ValidationError, match=message):
        _w_run(population)
