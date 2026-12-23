"""Genericity report: ties that break Talamàs's Assumption 1.1, and isolated agents."""

from barnet.examples import talamas_m_double_prime, talamas_m_prime, talamas_w
from barnet.genericity import GenericityReport, Tie, genericity_report
from barnet.market import BipartiteNetwork, BuyerSellerMarket, Link
from barnet.market_config import MarketConfig


def _market(
    v: dict[str, float], c: dict[str, float], links: tuple[Link, ...] | None = None
) -> BuyerSellerMarket:
    buyers, sellers = tuple(v), tuple(c)
    if links is None:
        links = tuple((b, s) for b in buyers for s in sellers)
    delta = dict.fromkeys((*buyers, *sellers), 0.9)
    return BuyerSellerMarket(BipartiteNetwork(buyers, sellers, links), v, c, delta)


def test_equal_values_are_reported():
    report = genericity_report(_market({"b0": 0.5, "b1": 0.5}, {"s0": 0.0}))
    assert Tie("equal-values", ("b0", "b1")) in report.ties


def test_equal_costs_are_reported():
    report = genericity_report(_market({"b0": 1.0}, {"s0": 0.25, "s1": 0.25}))
    assert Tie("equal-costs", ("s0", "s1")) in report.ties


def test_equal_nash_prices_of_different_pairs_are_reported():
    # (1 + 0.125) / 2 = (0.75 + 0.375) / 2 = 0.5625, with distinct values and costs.
    report = genericity_report(_market({"b0": 1.0, "b1": 0.75}, {"s0": 0.125, "s1": 0.375}))
    assert report.ties == (Tie("equal-nash-prices", ("b0", "s0", "b1", "s1")),)


def test_nash_price_equal_to_a_type_is_reported():
    # (1 + 0) / 2 = 0.5, the value of b1.
    report = genericity_report(_market({"b0": 1.0, "b1": 0.5}, {"s0": 0.0}))
    assert Tie("nash-price-equals-type", ("b0", "s0", "b1")) in report.ties


def test_isolated_agents_are_reported():
    market = _market({"b0": 1.0}, {"s0": 0.0, "s1": 0.375}, links=(("b0", "s0"),))
    assert genericity_report(market) == GenericityReport(ties=(), isolated=("s1",))


def test_ties_within_the_tolerance_are_reported_and_ties_beyond_it_are_not():
    near = _market({"b0": 0.5, "b1": 0.5 + 0.5e-9}, {"s0": 0.0})
    far = _market({"b0": 0.5, "b1": 0.5 + 2e-9}, {"s0": 0.0})
    assert Tie("equal-values", ("b0", "b1")) in genericity_report(near, atol=1e-9).ties
    assert Tie("equal-values", ("b0", "b1")) not in genericity_report(far, atol=1e-9).ties


def test_continuous_random_types_give_an_empty_report():
    config = MarketConfig.model_validate(
        {
            "topology": {"kind": "complete_bipartite", "n_b": 30, "n_s": 30},
            "types": {"kind": "uniform"},
            "delta": 0.9,
        }
    )
    assert genericity_report(config.build(run_seed=1)).is_generic


def test_market_w_ties_two_nash_prices_to_buyers_values():
    # Talamàs (2019) Example 1.1 uses round numbers: (100 + 0) / 2 = 50 = v_b3 and
    # (100 + 20) / 2 = 60 = v_b2.
    assert set(genericity_report(talamas_w(delta=0.98).build(run_seed=0)).ties) == {
        Tie("nash-price-equals-type", ("b1", "s1", "b3")),
        Tie("nash-price-equals-type", ("b1", "s2", "b2")),
    }


def test_markets_m_prime_and_m_double_prime_tie_two_nash_prices():
    # (130 + 10) / 2 = (100 + 40) / 2 = 70; the report covers all pairs, linked or not.
    expected = (Tie("equal-nash-prices", ("b0", "s1", "b1", "s3")),)
    assert genericity_report(talamas_m_prime(delta=0.9).build(run_seed=0)).ties == expected
    assert genericity_report(talamas_m_double_prime(delta=0.9).build(run_seed=0)).ties == expected
