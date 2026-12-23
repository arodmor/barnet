"""BuyerSellerMarket: invariants on construction, queries and immutability."""

import dataclasses

import pytest

from barnet.examples import talamas_w
from barnet.market import BipartiteNetwork, BuyerSellerMarket

LINKS = (("b0", "s0"), ("b1", "s0"))


def _network() -> BipartiteNetwork:
    return BipartiteNetwork(buyers=("b0", "b1"), sellers=("s0",), links=LINKS)


def _market(**overrides: object) -> BuyerSellerMarket:
    args: dict[str, object] = {
        "network": _network(),
        "v": {"b0": 1.0, "b1": 0.75},
        "c": {"s0": 0.25},
        "delta": {"b0": 0.9, "b1": 0.9, "s0": 0.9},
    }
    args.update(overrides)
    return BuyerSellerMarket(**args)  # type: ignore[arg-type]  reason: test builds kwargs dynamically


def test_agents_are_the_buyers_then_the_sellers():
    market = _market()
    assert market.agents == ("b0", "b1", "s0")
    assert market.n == 3


def test_neighbors_are_the_linked_agents_on_the_other_side():
    market = _market()
    assert market.neighbors("s0") == ("b0", "b1")
    assert market.neighbors("b1") == ("s0",)


def test_side_names_the_role_of_each_agent():
    market = _market()
    assert market.side("b0") == "buyer"
    assert market.side("s0") == "seller"


def test_link_orders_a_pair_as_buyer_then_seller():
    market = talamas_w(delta=0.9).build(run_seed=0)
    assert market.link("b1", "s1") == market.link("s1", "b1") == ("b1", "s1")
    with pytest.raises(ValueError, match="one buyer and one seller"):
        market.link("b1", "b2")


def test_type_of_is_a_buyers_value_or_a_sellers_cost():
    market = talamas_w(delta=0.9).build(run_seed=0)
    assert market.type_of("b1") == market.v["b1"]
    assert market.type_of("s2") == market.c["s2"]
    with pytest.raises(KeyError):
        market.type_of("x")


def test_surplus_of_a_pair_is_value_minus_cost_in_either_order():
    market = _market()
    assert market.surplus("b1", "s0") == 0.5
    assert market.surplus("s0", "b1") == 0.5


def test_surplus_of_two_buyers_is_rejected():
    with pytest.raises(ValueError, match="one buyer and one seller"):
        _market().surplus("b0", "b1")


def test_proposer_probabilities_default_to_uniform():
    assert dict(_market().q) == {"b0": 1 / 3, "b1": 1 / 3, "s0": 1 / 3}


def test_links_are_stored_in_a_canonical_order():
    shuffled = BipartiteNetwork(
        buyers=("b0", "b1"), sellers=("s0",), links=(("b1", "s0"), ("b0", "s0"))
    )
    assert shuffled.links == LINKS
    assert shuffled == _network()


def test_link_between_two_buyers_is_rejected():
    with pytest.raises(ValueError, match=r"link \('b0', 'b1'\) must join a buyer and a seller"):
        BipartiteNetwork(buyers=("b0", "b1"), sellers=("s0",), links=(("b0", "b1"),))


def test_link_to_an_unknown_agent_is_rejected():
    with pytest.raises(ValueError, match=r"link \('b0', 's9'\) must join a buyer and a seller"):
        BipartiteNetwork(buyers=("b0",), sellers=("s0",), links=(("b0", "s9"),))


def test_duplicate_link_is_rejected():
    with pytest.raises(ValueError, match="duplicate link"):
        BipartiteNetwork(buyers=("b0",), sellers=("s0",), links=(("b0", "s0"), ("b0", "s0")))


def test_agent_on_both_sides_is_rejected():
    with pytest.raises(ValueError, match="'x' is both a buyer and a seller"):
        BipartiteNetwork(buyers=("x",), sellers=("x",), links=())


def test_buyer_without_a_value_is_rejected():
    with pytest.raises(ValueError, match="buyer 'b1' has no value"):
        _market(v={"b0": 1.0})


def test_value_for_an_unknown_agent_is_rejected():
    with pytest.raises(ValueError, match="value given for 'zz', which is not a buyer"):
        _market(v={"b0": 1.0, "b1": 0.75, "zz": 0.5})


def test_discount_factor_outside_the_unit_interval_is_rejected():
    with pytest.raises(ValueError, match=r"discount factor of 'b0' must be in \(0, 1\), got 1.0"):
        _market(delta={"b0": 1.0, "b1": 0.9, "s0": 0.9})


def test_proposer_probabilities_must_sum_to_one():
    with pytest.raises(ValueError, match="proposer probabilities must sum to 1"):
        _market(q={"b0": 0.5, "b1": 0.5, "s0": 0.5})


def test_market_cannot_be_modified():
    market = _market()
    with pytest.raises(dataclasses.FrozenInstanceError):
        market.v = {}  # type: ignore[misc]  reason: asserting immutability
    with pytest.raises(TypeError):
        market.v["b0"] = 0.0  # type: ignore[index]  reason: asserting immutability


def test_non_finite_type_is_rejected():
    with pytest.raises(ValueError, match="type of 'b0' must be finite, got inf"):
        _market(v={"b0": float("inf"), "b1": 0.75})


def test_non_positive_proposer_probability_is_rejected():
    with pytest.raises(ValueError, match="proposer probabilities must be positive"):
        _market(q={"b0": 0.0, "b1": 0.5, "s0": 0.5})


def test_dropped_links_default_to_zero_and_must_not_be_negative():
    assert _market().dropped_links == 0
    assert _market(dropped_links=3).dropped_links == 3
    with pytest.raises(ValueError, match="dropped_links must not be negative, got -1"):
        _market(dropped_links=-1)


def test_side_of_an_unknown_agent_is_an_error():
    with pytest.raises(KeyError):
        _market().side("zz")


def test_duplicate_agent_names_within_a_side_are_rejected():
    with pytest.raises(ValueError, match="'b0' appears more than once"):
        BipartiteNetwork(buyers=("b0", "b0"), sellers=("s0",), links=())
