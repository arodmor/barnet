"""Boundary rules of local models (D-S2): truncation and pessimistic."""

from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given, settings
from pydantic import ValidationError

from barnet.arithmetic import EXACT, FLOAT
from barnet.evaluator import Offer, evaluate
from barnet.examples import talamas_w
from barnet.local_models import (
    InducedSubgraph,
    Pessimistic,
    Prior,
    TreeUnravelling,
    Truncation,
    boundary_rules,
    local_cutoffs,
)
from barnet.market import BuyerSellerMarket
from barnet.run_config import RunConfig
from barnet.talamas import market_system, solve
from tests.markets import hand_market, random_markets
from tests.registry_support import built_in_kinds

BOUNDARY_EXAMPLES: dict[str, dict[str, Any]] = {
    "truncation": {"kind": "truncation"},
    "pessimistic": {"kind": "pessimistic"},
    "prior": {"kind": "prior", "value_range": [40.0, 100.0], "cost_range": [0.0, 20.0]},
}


def test_b3_local_cutoffs_under_the_pessimistic_rule_match_the_worked_example():
    # design/03 §1.4: edge agents gain nothing, so b3 takes s1 and s2 at their costs.
    market = talamas_w(delta=0.98).build(run_seed=0)
    cutoffs = local_cutoffs(market, "b3", 1, InducedSubgraph(), Pessimistic(), FLOAT)
    assert dict(cutoffs.neighbors) == {"s1": 0.0, "s2": 20.0}
    assert cutoffs.receiver == "s1"


def test_pessimistic_agents_at_depth_1_offer_types_and_every_offer_is_rejected():
    # At depth 1 every neighbor is an edge agent, pinned at her own type: each proposer
    # offers her preferred neighbor exactly that neighbor's type (b1, b3 offer s1 its
    # cost 0; b2 offers s2 20; s1 offers b1 100; s2 offers b2 60). Every receiver has a
    # profitable neighbor, so her own local surplus is positive and she rejects an
    # offer that leaves her none.
    run = RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.98).model_dump(),
            "population": {
                "kind": "local_talamas",
                "depth": 1,
                "boundary": {"kind": "pessimistic"},
            },
        }
    )
    outcome = evaluate(run, 0)
    assert outcome.offers == {
        "b1": Offer("s1", 0.0, accepted=False),
        "b2": Offer("s2", 20.0, accepted=False),
        "b3": Offer("s1", 0.0, accepted=False),
        "s1": Offer("b1", 100.0, accepted=False),
        "s2": Offer("b2", 60.0, accepted=False),
    }
    assert outcome.rejection_mass == 1
    assert outcome.transaction_prices.atoms == ()


def test_a_pinned_edge_agent_two_links_away_changes_a_neighbors_estimate():
    # s1 in Market W at depth 2 sees b1, b3 and s2 (two links away, an edge agent).
    # chi = 49/54; a free pair shares its surplus at 49/103 each. b1-s1 is mutual, so
    # z_s1 = 49/103 * 100 and rho_b1 = 100 - 4900/103 = 5400/103 under both rules.
    # - Pessimistic: s2 is pinned at her cost 20, so b3's best option is s2 at gain 30,
    #   z_b3 = (49/54) 30 = 245/9 and rho_b3 = 50 - 245/9 = 205/9.
    # - Truncation: s2's only visible buyer is b3, and b3-s2 is a mutual pair (s1 prefers
    #   b1): z_b3 = 49/103 * 30 = 1470/103 and rho_b3 = 3680/103.
    market = talamas_w(delta=0.98).build(run_seed=0)
    pessimistic = local_cutoffs(market, "s1", 2, InducedSubgraph(), Pessimistic(), EXACT)
    truncated = local_cutoffs(market, "s1", 2, InducedSubgraph(), Truncation(), EXACT)
    assert dict(pessimistic.neighbors) == {"b1": Fraction(5400, 103), "b3": Fraction(205, 9)}
    assert dict(truncated.neighbors) == {"b1": Fraction(5400, 103), "b3": Fraction(3680, 103)}
    assert pessimistic.receiver == truncated.receiver == "b1"


@settings(max_examples=30, deadline=None)
@given(market=random_markets(5))
def test_without_edge_agents_both_rules_give_the_fully_rational_cutoffs(
    market: BuyerSellerMarket,
):
    # No agent is n links away in a market of n agents, so depth n leaves no edge agents.
    rho = solve(market, arithmetic="exact").rho
    for rule in (Truncation(), Pessimistic(), Prior()):
        for i in market.agents:
            cutoffs = local_cutoffs(market, i, market.n, InducedSubgraph(), rule, EXACT)
            assert cutoffs.own == rho[i]
            assert dict(cutoffs.neighbors) == {j: rho[j] for j in market.neighbors(i)}


def test_every_registered_boundary_rule_has_an_example():
    assert built_in_kinds(boundary_rules) == set(BOUNDARY_EXAMPLES)


@pytest.mark.parametrize("kind", sorted(BOUNDARY_EXAMPLES))
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize(
    "network", [InducedSubgraph(), TreeUnravelling()], ids=["induced", "tree"]
)
def test_a_boundary_rule_changes_only_edge_agents(
    kind: str, depth: int, network: InducedSubgraph | TreeUnravelling
):
    # Real nodes keep their side, type, weights and links; any pins are on edge nodes;
    # any new node is a stand-in linked only to an edge node.
    rule = boundary_rules.validate(BOUNDARY_EXAMPLES[kind])
    system = market_system(talamas_w(delta=0.98).build(run_seed=0))
    for agent in system.agents:
        model = network.build(system, agent, depth)
        treated = rule.apply(model)
        before, after = model.system, treated.system
        for node in model.agent_of:
            assert (after.sides[node], after.types[node], after.chi[node]) == (
                before.sides[node],
                before.types[node],
                before.chi[node],
            )
        assert set(before.links) <= set(after.links)
        for buyer, seller in set(after.links) - set(before.links):
            new, old = (buyer, seller) if buyer in treated.stand_ins else (seller, buyer)
            assert new in treated.stand_ins
            assert old in treated.edge
            assert len(after.neighbors[new]) == 1
        assert set(after.agents) == set(model.agent_of) | treated.stand_ins
        assert not treated.stand_ins & set(treated.agent_of)
        assert set(after.pinned) <= treated.edge
        assert (treated.root, treated.agent_of, treated.unseen) == (
            model.root,
            model.agent_of,
            model.unseen,
        )


@pytest.mark.parametrize("field", ["value_range", "cost_range"])
@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ([1.0, 0.0], "lower <= upper"),
        ([0.0, float("inf")], "finite"),
        ([float("nan"), 1.0], "finite"),
    ],
)
def test_invalid_prior_bounds_are_rejected(field: str, bounds: list[float], message: str):
    with pytest.raises(ValidationError, match=message):
        boundary_rules.validate({"kind": "prior", field: bounds})


def test_a_market_agent_named_like_a_stand_in_is_reported():
    # A buyer called "prior:s0" at depth 1 sees s0 as an edge agent with one unseen link
    # (to b0), whose stand-in id would be her own.
    market = hand_market(
        {"b0": 1.0, "prior:s0": 0.5}, {"s0": 0.0}, (("b0", "s0"), ("prior:s0", "s0"))
    )
    with pytest.raises(ValueError, match="stand-in id 'prior:s0' is already a node"):
        local_cutoffs(market, "prior:s0", 1, InducedSubgraph(), Prior(), EXACT)


def test_the_prior_rule_round_trips_through_json():
    rule = boundary_rules.validate(BOUNDARY_EXAMPLES["prior"])
    assert boundary_rules.validate(rule.model_dump(mode="json")) == rule


def test_b3_local_cutoffs_under_the_prior_rule():
    # Market W, b3 at depth 1, values on [40, 100]: s1 and s2 each have one unseen buyer,
    # whose stand-in has value 40 + 60 * 1/2 = 70. chi = 49/54 and a free pair shares its
    # surplus at 49/103. Each stand-in beats b3 for its seller (70 > 50 with s1; 50 > 30
    # with s2), so the pairs are mutual: z_s1 = 49/103 * 70 and z_s2 = 49/103 * 50.
    # b3's estimates: rho_s1 = 3430/103 and rho_s2 = 20 + 2450/103 = 4510/103, and she
    # proposes to s1 (gain 50 - 3430/103 > 30 - 2450/103).
    market = talamas_w(delta=0.98).build(run_seed=0)
    prior = Prior(value_range=(40.0, 100.0), cost_range=(0.0, 20.0))
    cutoffs = local_cutoffs(market, "b3", 1, InducedSubgraph(), prior, EXACT)
    assert dict(cutoffs.neighbors) == {"s1": Fraction(3430, 103), "s2": Fraction(4510, 103)}
    assert cutoffs.receiver == "s1"


def test_two_unseen_links_give_the_expected_best_of_two_draws():
    # b0 (value 0.5) sees s0 (cost 0) at depth 1, but not s0's other buyers b1 and b2. On
    # the default prior [0, 1] the stand-in's value is 2/3, the expected best of two
    # uniform draws, above b0's 0.5, so s0 pairs with it. n = 4, delta = 0.9: chi = 9/13,
    # free-pair share 9/22, so z_s0 = (9/22)(2/3) = 3/11.
    market = hand_market(
        {"b0": 0.5, "b1": 0.3, "b2": 0.4},
        {"s0": 0.0},
        (("b0", "s0"), ("b1", "s0"), ("b2", "s0")),
    )
    cutoffs = local_cutoffs(market, "b0", 1, InducedSubgraph(), Prior(), EXACT)
    assert cutoffs.neighbors["s0"] == Fraction(3, 11)


def test_an_edge_agent_with_every_link_in_view_gets_no_stand_in():
    # At depth 2, b3's edge agents b1 and b2 have one link each, in view: the prior rule
    # adds nothing and agrees with truncation.
    market = talamas_w(delta=0.98).build(run_seed=0)
    prior = local_cutoffs(market, "b3", 2, InducedSubgraph(), Prior(), EXACT)
    truncated = local_cutoffs(market, "b3", 2, InducedSubgraph(), Truncation(), EXACT)
    assert prior == truncated
