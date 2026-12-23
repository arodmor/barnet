"""Cutoff systems: the solver's core, with pinned agents."""

from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.market import BuyerSellerMarket
from barnet.rng import stream
from barnet.talamas import CutoffSystem, market_system, solve_system
from tests.approx import assert_all_close
from tests.markets import hand_market, random_markets


def _pair(pinned: dict[str, Fraction]) -> CutoffSystem[Fraction]:
    return CutoffSystem(
        sides={"b0": "buyer", "s0": "seller"},
        types={"b0": Fraction(1), "s0": Fraction(0)},
        links=(("b0", "s0"),),
        chi={"b0": Fraction(9, 11), "s0": Fraction(9, 11)},
        omega={"b0": Fraction(2, 11), "s0": Fraction(2, 11)},
        pinned=pinned,
    )


def test_a_pinned_agent_keeps_her_surplus_and_chooses_no_partner():
    # s0's surplus is pinned at 1/5, so her cutoff is 0 + 1/5. b0 gains 1 - 1/5 from her:
    # z_b0 = (9/11)(4/5) = 36/55 and rho_b0 = 1 - 36/55 = 19/55.
    equilibrium = solve_system(_pair({"s0": Fraction(1, 5)}))
    assert dict(equilibrium.z) == {"b0": Fraction(36, 55), "s0": Fraction(1, 5)}
    assert dict(equilibrium.rho) == {"b0": Fraction(19, 55), "s0": Fraction(1, 5)}
    assert dict(equilibrium.pp) == {"b0": "s0", "s0": None}
    assert equilibrium.mutual_pairs == ()


def test_an_unpinned_pair_matches_corollary_2_1():
    # chi = 9/11: rho_b = (v + chi c) / (1 + chi) = 11/20 (design/04 §2.4).
    equilibrium = solve_system(_pair({}))
    assert dict(equilibrium.rho) == {"b0": Fraction(11, 20), "s0": Fraction(9, 20)}


def test_the_market_system_carries_the_markets_numbers():
    # delta = 0.9, q = 1/2: chi = 0.45 / (0.1 + 0.45) = 9/11 and 1 - chi = 2/11. Each is
    # one division of rounded inputs, correct to a few ulps of 1 (under 1e-15).
    system = market_system(hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),)))
    assert dict(system.sides) == {"b0": "buyer", "s0": "seller"}
    assert dict(system.types) == {"b0": 1.0, "s0": 0.0}
    assert system.links == (("b0", "s0"),)
    assert_all_close(system.chi, {"b0": 9 / 11, "s0": 9 / 11}, 1e-15)
    assert_all_close(system.omega, {"b0": 2 / 11, "s0": 2 / 11}, 1e-15)
    exact = market_system(hand_market({"b0": 1.0}, {"s0": 0.0}, (("b0", "s0"),)), "exact")
    assert dict(exact.chi) == {"b0": Fraction(9, 11), "s0": Fraction(9, 11)}


def _pin_some(market: BuyerSellerMarket, seed: int) -> CutoffSystem[float]:
    """The market's system with about a third of its agents pinned at surpluses in [0, 0.5]."""
    rng = stream(seed, "pinned")
    system = market_system(market)
    pinned = {a: float(rng.uniform(0, 0.5)) for a in market.agents if rng.random() < 1 / 3}
    return CutoffSystem(
        sides=system.sides,
        types=system.types,
        links=system.links,
        chi=system.chi,
        omega=system.omega,
        pinned=pinned,
    )


@settings(max_examples=60, deadline=None)
@given(market=random_markets(5, link_probability=0.6), seed=st.integers(0, 10**6))
def test_algorithm_a_solves_pinned_systems_exactly(market: BuyerSellerMarket, seed: int):
    # Talamas proves Algorithm A for systems without pinned agents (Props 2.3.2-2.3.3),
    # not with them. The cutoff map is a contraction, so its fixed point is unique: a
    # solution that satisfies every free agent's equation exactly is the solution. This
    # checks each instance exactly, with no tolerance and no second method.
    floating = _pin_some(market, seed)
    exact = market_system(market, "exact")
    pinned = {a: Fraction(z).limit_denominator(1000) for a, z in floating.pinned.items()}
    system = CutoffSystem(exact.sides, exact.types, exact.links, exact.chi, exact.omega, pinned)
    z = solve_system(system).z
    for i in system.agents:
        if i in pinned:
            assert z[i] == pinned[i]
            continue
        gains = [system.surplus(i, j) - z[j] for j in system.neighbors[i]]
        assert z[i] == system.chi[i] * max([Fraction(0), *gains])


@settings(max_examples=150, deadline=None)
@given(market=random_markets(7, link_probability=0.6), seed=st.integers(0, 10**6))
def test_algorithm_a_agrees_with_value_iteration_with_pinned_agents(
    market: BuyerSellerMarket, seed: int
):
    # A cross-check of the float paths. Value iteration's error bound is 1e-12 at type
    # scale 1, doubled for its rounding (as in tests/test_talamas_equilibrium.py).
    system = _pin_some(market, seed)
    exact, iterated = solve_system(system), solve_system(system, method="value_iteration")
    assert_all_close(exact.z, iterated.z, 2e-12)
    assert exact.pp == iterated.pp


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"links": (("b0", "b0"),)}, "buyer and a seller"),
        ({"links": (("b0", "s0"), ("b0", "s0"))}, "is repeated"),
        ({"pinned": {"x": Fraction(0)}}, "pinned surplus for an unknown agent: 'x'"),
        ({"pinned": {"b0": float("nan")}}, "pinned surplus of 'b0' must be finite"),
        ({"chi": {"b0": Fraction(9, 11)}}, "no chi for 's0'"),
        ({"chi": {"b0": Fraction(1), "s0": Fraction(1, 2)}}, "chi of 'b0' must be in"),
        ({"omega": {"b0": Fraction(2, 11)}}, "no omega for 's0'"),
        ({"omega": {"b0": Fraction(2, 11), "s0": Fraction(1, 11)}}, "omega of 's0' must be"),
        ({"types": {"b0": Fraction(1)}}, "no type for 's0'"),
        ({"sides": {}, "types": {}, "chi": {}, "omega": {}, "links": ()}, "at least one agent"),
    ],
)
def test_invalid_systems_are_rejected(change: dict[str, object], message: str):
    arguments: dict[str, object] = {
        "sides": {"b0": "buyer", "s0": "seller"},
        "types": {"b0": Fraction(1), "s0": Fraction(0)},
        "links": (("b0", "s0"),),
        "chi": {"b0": Fraction(9, 11), "s0": Fraction(9, 11)},
        "omega": {"b0": Fraction(2, 11), "s0": Fraction(2, 11)},
    }
    with pytest.raises(ValueError, match=message):
        CutoffSystem(**{**arguments, **change})  # type: ignore[arg-type]  reason: invalid input on purpose


def test_value_iteration_has_no_exact_mode_on_systems():
    with pytest.raises(ValueError, match="value iteration has no exact mode"):
        solve_system(_pair({}), method="value_iteration")
