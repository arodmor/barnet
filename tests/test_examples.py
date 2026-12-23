"""Talamàs (2019) example markets, against the values transcribed from the paper.

Market W: Example 1.1 and Figure 1. Markets M' and M'': Figures 4 and 5 (design/04 §2.9).
"""

from barnet.examples import talamas_m_double_prime, talamas_m_prime, talamas_w

M_PRIME_LINKS = {
    ("b0", "s0"),
    ("b1", "s0"),
    ("b1", "s1"),
    ("b1", "s2"),
    ("b2", "s2"),
    ("b2", "s3"),
}
M_PRIME_VALUES = {"b0": 130.0, "b1": 100.0, "b2": 72.0}
M_PRIME_COSTS = {"s0": 0.0, "s1": 10.0, "s2": 20.0, "s3": 40.0}


def test_market_w_matches_example_1_1():
    market = talamas_w(delta=0.98).build(run_seed=0)
    assert set(market.links) == {("b1", "s1"), ("b3", "s1"), ("b3", "s2"), ("b2", "s2")}
    assert dict(market.v) == {"b1": 100.0, "b2": 60.0, "b3": 50.0}
    assert dict(market.c) == {"s1": 0.0, "s2": 20.0}
    assert set(market.delta.values()) == {0.98}
    assert market.n == 5


def test_market_m_prime_matches_figure_4():
    market = talamas_m_prime(delta=0.9).build(run_seed=0)
    assert set(market.links) == M_PRIME_LINKS
    assert dict(market.v) == M_PRIME_VALUES
    assert dict(market.c) == M_PRIME_COSTS


def test_market_m_double_prime_adds_the_link_b0_s1():
    market = talamas_m_double_prime(delta=0.9).build(run_seed=0)
    assert set(market.links) == M_PRIME_LINKS | {("b0", "s1")}
    assert dict(market.v) == M_PRIME_VALUES
    assert dict(market.c) == M_PRIME_COSTS
