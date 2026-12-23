"""The role-free network and the buyer-seller network built on it."""

import pytest

from barnet import BipartiteNetwork, Network


def test_links_are_oriented_by_agent_order_and_sorted():
    network = Network(("c", "a", "b"), (("a", "c"), ("b", "a"), ("b", "c")))
    assert network.links == (("a", "b"), ("c", "a"), ("c", "b"))
    assert network.n == 3


def test_neighbors_are_sorted():
    network = Network(("x", "b", "a"), (("x", "b"), ("a", "x")))
    assert network.neighbors("x") == ("a", "b")
    assert network.neighbors("a") == ("x",)


def test_groups_are_kept_in_agent_order():
    network = Network(("a", "b", "c"), (), {"odd": ("c", "a"), "all": ("b", "a", "c")})
    assert dict(network.groups) == {"odd": ("a", "c"), "all": ("a", "b", "c")}


@pytest.mark.parametrize(
    ("agents", "links", "groups", "message"),
    [
        (("a", "a"), (), None, "appears more than once"),
        (("a", "b"), (("a", "a"),), None, "herself"),
        (("a", "b"), (("a", "z"),), None, "two agents of the network"),
        (("a", "b"), (("a", "b"), ("b", "a")), None, "duplicate link"),
        (("a", "b"), (), {"g": ("z",)}, "not an agent"),
        (("a", "b"), (), {"g": ("a", "a")}, "repeats an agent"),
    ],
)
def test_an_invalid_network_is_refused(
    agents: tuple[str, ...],
    links: tuple[tuple[str, str], ...],
    groups: dict[str, tuple[str, ...]] | None,
    message: str,
):
    with pytest.raises(ValueError, match=message):
        Network(agents, links, groups)


def test_networks_compare_and_hash_by_content():
    first = Network(("a", "b"), (("b", "a"),), {"g": ("a",)})
    second = Network(("a", "b"), (("a", "b"),), {"g": ("a",)})
    assert first == second
    assert hash(first) == hash(second)
    assert first != Network(("a", "b"), ())


def test_a_bipartite_network_is_a_network_with_buyer_and_seller_groups():
    network = BipartiteNetwork(("b0", "b1"), ("s0",), (("b1", "s0"), ("b0", "s0")))
    assert isinstance(network, Network)
    assert network.agents == ("b0", "b1", "s0")
    assert dict(network.groups) == {"buyer": ("b0", "b1"), "seller": ("s0",)}
    assert network.links == (("b0", "s0"), ("b1", "s0"))
    assert network.neighbors("s0") == ("b0", "b1")


def test_a_bipartite_network_keeps_its_repr():
    network = BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))
    assert (
        repr(network) == "BipartiteNetwork(buyers=('b0',), sellers=('s0',), links=(('b0', 's0'),))"
    )


def test_a_bipartite_network_keeps_further_groups_but_not_side_names():
    network = BipartiteNetwork(("b0",), ("s0",), (), {"block": ("s0", "b0")})
    assert network.groups["block"] == ("b0", "s0")
    with pytest.raises(ValueError, match="set by the sides"):
        BipartiteNetwork(("b0",), ("s0",), (), {"buyer": ("b0",)})


def test_a_bipartite_network_differs_from_the_same_plain_network():
    two_sided = BipartiteNetwork(("b0",), ("s0",), (("b0", "s0"),))
    plain = Network(("b0", "s0"), (("b0", "s0"),), {"buyer": ("b0",), "seller": ("s0",)})
    assert two_sided != plain
