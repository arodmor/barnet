"""Symbolic mode for depth-k agents: local models solved as closed forms."""

from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.agents import FullyRational, LocalTalamas
from barnet.evaluator import evaluate_market
from barnet.examples import talamas_w
from barnet.local_models import InducedSubgraph, Pessimistic, Prior, TreeUnravelling, Truncation
from barnet.market import BuyerSellerMarket
from barnet.symbolic import (
    ALPHA,
    DELTA,
    SymbolicEvaluation,
    solve_symbolically,
    symbolic_evaluate_market,
    type_symbol,
)
from barnet.talamas import CutoffSystem
from tests.markets import hand_market, random_market
from tests.symbolic_support import agrees_at, box_points, same

POPULATIONS = [
    LocalTalamas(depth=depth, local_network=network, boundary=rule)
    for depth in (1, 2)
    for network in (InducedSubgraph(), TreeUnravelling())
    for rule in (Truncation(), Pessimistic(), Prior())
]


def test_b3s_depth_1_offer_in_market_w_is_the_pair_cutoff_and_is_rejected():
    # b3 sees s1 and s2 only; b3-s1 is her model's mutual pair, so she offers s1's pair
    # cutoff (c_s1 + alpha v_b3) / (1 + alpha), which s1 rejects (her own cutoff, from her
    # pair with b1, is higher): the rejection is a strict condition of the region.
    market = talamas_w(delta=0.98).build(run_seed=0)
    result = symbolic_evaluate_market(market, LocalTalamas(depth=1))
    offer = result.offers["b3"]
    assert offer is not None
    v_b3, c_s1 = type_symbol("b3", "buyer"), type_symbol("s1", "seller")
    assert offer.receiver == "s1"
    assert same(offer.price, (c_s1 + ALPHA * v_b3) / (1 + ALPHA))
    assert not offer.accepted
    assert any(c.strict and c.reason == "s1 rejects b3's offer" for c in result.region)


def _check_at_point(market: BuyerSellerMarket, population: LocalTalamas) -> SymbolicEvaluation:
    result = symbolic_evaluate_market(market, population)
    exact = evaluate_market(market, population, arithmetic="exact")
    for agent, offer in exact.offers.items():
        symbolic = result.offers[agent]
        if offer is None:
            assert symbolic is None
            continue
        assert symbolic is not None
        assert (symbolic.receiver, result.at(symbolic.price), symbolic.accepted) == (
            offer.receiver,
            offer.price,
            offer.accepted,
        )
    assert (result.trade_mass, result.rejection_mass) == (exact.trade_mass, exact.rejection_mass)
    return result


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10**6), n_b=st.integers(1, 3), n_s=st.integers(1, 3))
def test_at_the_configured_point_symbolic_equals_exact_for_depth_k(seed: int, n_b: int, n_s: int):
    market = random_market(seed, n_b, n_s, delta=0.9)
    for population in POPULATIONS:
        _check_at_point(market, population)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10**6), n_b=st.integers(1, 3), n_s=st.integers(1, 3))
def test_inside_the_region_depth_k_formulas_are_the_exact_evaluation(
    seed: int, n_b: int, n_s: int
):
    # As for fully rational agents: points from the whole type box, compared on offers,
    # masses and moments wherever the region contains them.
    market = random_market(seed, n_b, n_s, delta=0.9)
    for population in POPULATIONS:
        result = symbolic_evaluate_market(market, population)
        for types in box_points(market, seed, 10):
            assert agrees_at(result, market, population, types) is not False


def test_unbounded_depth_gives_the_fully_rational_expressions():
    market = talamas_w(delta=0.98).build(run_seed=0)
    local = symbolic_evaluate_market(market, LocalTalamas(depth=None))
    rational = symbolic_evaluate_market(market, FullyRational())
    for agent in market.agents:
        assert same(local.cutoffs[agent], rational.cutoffs[agent])
        a, b = local.offers[agent], rational.offers[agent]
        assert a is not None
        assert b is not None
        assert a.receiver == b.receiver
        assert same(a.price, b.price)


def test_an_expression_with_unassigned_symbols_has_no_value():
    market = hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),))
    result = symbolic_evaluate_market(market, FullyRational())
    with pytest.raises(ValueError, match="not a number"):
        result.at(result.cutoffs["b0"] * DELTA)


def test_a_system_with_different_weights_has_no_single_alpha():
    system = CutoffSystem(
        sides={"b0": "buyer", "s0": "seller"},
        types={"b0": Fraction(1), "s0": Fraction(0)},
        links=(("b0", "s0"),),
        chi={"b0": Fraction(1, 2), "s0": Fraction(1, 3)},
        omega={"b0": Fraction(1, 2), "s0": Fraction(2, 3)},
    )
    symbols = {"b0": type_symbol("b0", "buyer"), "s0": type_symbol("s0", "seller")}
    with pytest.raises(ValueError, match="one chi for every agent"):
        solve_symbolically(system, symbols)
