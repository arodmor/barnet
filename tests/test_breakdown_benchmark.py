"""The k = ∞ benchmark with breakdown costs.

With a positive approached cost c^app, ``solve`` returns the equilibrium chosen by the
decided selection (``docs/explanation/model.md``): prices bounded to
[c_s, v_b], best responses from Algorithm A's profile. Expected values are independent of
barnet: the exact examples of the benchmark's working note, and the fixture that its reference
implementation generated (``tests/data/breakdown-selection-survey.json``).
"""

from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from barnet import BuyerSellerMarket, RunConfig
from barnet.experiments import ExperimentConfig, run_experiment
from barnet.symbolic import symbolic_evaluate, symbolic_evaluate_market
from barnet.talamas import CutoffSystem, Equilibrium, market_system, solve, solve_system
from tests.approx import assert_close
from tests.breakdown_survey import FIXTURE, exact_market, survey_entry, survey_market

F = Fraction


def _bilateral(approached: F, q: dict[str, F] | None = None) -> BuyerSellerMarket:
    return exact_market({"b": F(1, 2)}, {"s": F(1, 10)}, [("b", "s")], F(9, 10), approached, q)


# --- The note's exact values -----------------------------------------------------------


@pytest.mark.parametrize("approached", [F(1, 20), F(1, 2)])
def test_bilateral_market_with_equal_q_keeps_talamas_surpluses(approached: F):
    # Prop. 5.1: z^T = delta q Sigma / (1 - delta + 2 delta q) = 9/50 at q = 1/2.
    equilibrium = solve(_bilateral(approached), arithmetic="exact")
    assert equilibrium.z == {"b": F(9, 50), "s": F(9, 50)}
    assert equilibrium.pp == {"b": "s", "s": "b"}
    assert equilibrium.rounds == 0


def test_bilateral_prices_move_by_the_cost_toward_the_proposer():
    # Prop. 5.1 under bounded prices: each price moves min(c^app, z^T) = 1/20.
    equilibrium = solve(_bilateral(F(1, 20)), arithmetic="exact")
    assert equilibrium.rho == {
        "b": F(1, 2) - F(9, 50) + F(1, 20),
        "s": F(1, 10) + F(9, 50) - F(1, 20),
    }
    assert equilibrium.proposals["b"].price == equilibrium.rho["s"]
    assert equilibrium.proposals["s"].price == equilibrium.rho["b"]


UNEQUAL_Q = {"b": F(1, 4), "s": F(3, 4)}


def test_bilateral_market_with_unequal_q_moves_surplus_to_the_frequent_proposer():
    equilibrium = solve(_bilateral(F(1, 20), UNEQUAL_Q), arithmetic="exact")
    assert equilibrium.z == {"b": F(81, 3100), "s": F(207, 620)}


@pytest.mark.parametrize("approached", [F(27, 100), F(1, 2)])
def test_bilateral_surpluses_return_to_talamas_once_both_cutoff_surpluses_are_zero(
    approached: F,
):
    equilibrium = solve(_bilateral(approached, UNEQUAL_Q), arithmetic="exact")
    assert equilibrium.z == {"b": F(9, 100), "s": F(27, 100)}
    # Both cutoff surpluses are 0: each acceptance cutoff is the agent's own type.
    assert equilibrium.rho == {"b": F(1, 2), "s": F(1, 10)}


def test_example_4_1_selects_the_equilibrium_talamas_profile_starts_in():
    # Three equilibria at c^app = 1/20; Talamàs's profile has b target the cheaper s0,
    # and it is already an equilibrium at the cost (round 0).
    market = exact_market(
        {"b": F(1, 2)},
        {"s0": F(1, 10), "s1": F(11, 100)},
        [("b", "s0"), ("b", "s1")],
        F(9, 10),
        F(1, 20),
    )
    equilibrium = solve(market, arithmetic="exact")
    assert equilibrium.pp == {"b": "s0", "s0": "b", "s1": "b"}
    assert equilibrium.z == {"b": F(3, 35), "s0": F(33, 140), "s1": F(93, 350)}
    assert equilibrium.rounds == 0


def test_trap_pair_does_not_trade_under_bounded_prices():
    # Sec. 7: Sigma = -3/20 < 0. With prices bounded no offer is available.
    market = exact_market({"b": F(1, 2)}, {"s": F(13, 20)}, [("b", "s")], F(9, 10), F(1, 20))
    equilibrium = solve(market, arithmetic="exact")
    assert equilibrium.z == {"b": 0, "s": 0}
    assert equilibrium.pp == {"b": None, "s": None}
    assert equilibrium.proposals == {}


# --- The reference's selection on the fixture's markets ---------------------------------


def _fixture_cases() -> list[Any]:
    groups = (FIXTURE["markets"], FIXTURE["tie_markets"], FIXTURE["cycle_markets"])
    return [
        pytest.param(entry, cost, id=f"{entry['name']}@{cost}")
        for group in groups
        for entry in group
        for cost in entry["selections"]
    ]


def _solve_fixture(name: str, cost: str) -> tuple[Equilibrium[F], dict[str, Any]]:
    entry = survey_entry(name)
    return solve(survey_market(entry, cost), arithmetic="exact"), entry["selections"][cost]


@pytest.mark.parametrize(("entry", "cost"), _fixture_cases())
def test_selection_matches_the_reference_on_every_fixture_market(entry: dict[str, Any], cost: str):
    expected = entry["selections"][cost]
    equilibrium = solve(survey_market(entry, cost), arithmetic="exact")
    assert dict(equilibrium.pp) == expected["target"]
    assert dict(equilibrium.z) == {a: F(x) for a, x in expected["z"].items()}
    assert equilibrium.rounds == expected["rounds"]
    assert {t.agent: list(t.options) for t in equilibrium.ties} == expected["tied"]


@pytest.mark.parametrize(("name", "cost"), [("survey-2", "1/100"), ("survey-45", "1/20")])
def test_a_tie_keeps_the_current_target(name: str, cost: str):
    equilibrium, expected = _solve_fixture(name, cost)
    kept = [t["agent"] for t in expected["ties"] if t["rule"] == "kept"]
    assert kept
    assert all(equilibrium.pp[agent] == expected["start_target"][agent] for agent in kept)
    assert dict(equilibrium.pp) == expected["target"]


@pytest.mark.parametrize("name", ["ties-first-0", "ties-first-1", "ties-first-2"])
def test_a_tie_without_the_current_target_goes_to_the_first_neighbor_in_id_order(name: str):
    equilibrium, expected = _solve_fixture(name, "1/5")
    assert any(t["rule"] == "first" for t in expected["ties"])
    assert dict(equilibrium.pp) == expected["target"]
    assert equilibrium.rounds == expected["rounds"] == 1


def test_rounds_are_the_largest_over_components():
    # survey-78 has two components with links (3 and 8 agents); at c^app = 1/5 one of
    # them takes a round of best responses.
    equilibrium, expected = _solve_fixture("survey-78", "1/5")
    assert equilibrium.rounds == expected["rounds"] == 1
    assert dict(equilibrium.z) == {a: F(x) for a, x in expected["z"].items()}


@pytest.mark.parametrize("name", [e["name"] for e in FIXTURE["cycle_markets"]])
def test_markets_where_the_reference_start_cycled_converge_from_algorithm_a(name: str):
    equilibrium, expected = _solve_fixture(name, "1/2")
    assert dict(equilibrium.pp) == expected["target"]


# --- Zero approached cost ----------------------------------------------------------------


ZERO_COST_MARKETS = [*FIXTURE["markets"], *FIXTURE["tie_markets"]]


@pytest.mark.parametrize("entry", ZERO_COST_MARKETS, ids=[e["name"] for e in ZERO_COST_MARKETS])
def test_zero_approached_cost_is_the_fixture_start_exactly(entry: dict[str, Any]):
    # The reference computed Talamàs's profile and surpluses itself (start_target,
    # start_z; the same at every cost). barnet's zero-cost solve must equal them, which
    # also makes the fixture's start barnet's start, so its rounds are barnet's.
    cost, start = next(iter(entry["selections"].items()))
    costly = survey_market(entry, cost)
    free = BuyerSellerMarket(costly.network, costly.v, costly.c, costly.delta, proposer_cost=0.01)
    equilibrium = solve(free, arithmetic="exact")
    assert equilibrium.rounds == 0
    assert dict(equilibrium.pp) == start["start_target"]
    assert dict(equilibrium.z) == {a: F(x) for a, x in start["start_z"].items()}


# --- The cutoff system and refusals ----------------------------------------------------


def test_the_exact_market_system_carries_q_and_delta_as_fractions():
    system = market_system(_bilateral(F(1, 20), UNEQUAL_Q), "exact")
    assert system.q == {"b": F(1, 4), "s": F(3, 4)}
    assert system.delta == {"b": F(9, 10), "s": F(9, 10)}


HALF = {"b": F(1, 2), "s": F(1, 2)}
NINE_TENTHS = {"b": F(9, 10), "s": F(9, 10)}


def _system(**fields: Any) -> CutoffSystem[F]:
    return CutoffSystem(
        {"b": "buyer", "s": "seller"},
        {"b": F(1), "s": F(0)},
        (("b", "s"),),
        {"b": F(9, 11), "s": F(9, 11)},  # delta 9/10, q 1/2: 0.45 / (0.1 + 0.45)
        {"b": F(2, 11), "s": F(2, 11)},
        **fields,
    )


def test_a_system_with_a_positive_approached_cost_needs_q_and_delta():
    with pytest.raises(ValueError, match="needs every agent's q and delta"):
        _system(approached_cost=F(1, 20))


def test_a_system_refuses_q_and_delta_that_do_not_give_its_chi():
    with pytest.raises(ValueError, match="chi of 'b' is not delta q"):
        _system(
            approached_cost=F(1, 20),
            q={"b": F(1, 3), "s": F(1, 2)},
            delta={"b": F(9, 10), "s": F(9, 10)},
        )


def test_a_float_system_with_a_positive_approached_cost_is_refused():
    with pytest.raises(ValueError, match="exact arithmetic"):
        solve(_bilateral(F(1, 20)))


def test_pinned_agents_with_a_positive_approached_cost_are_refused():
    system = _system(approached_cost=F(1, 20), q=HALF, delta=NINE_TENTHS, pinned={"s": F(0)})
    with pytest.raises(ValueError, match="pinned agents"):
        solve_system(system)


# --- Runs with costs -------------------------------------------------------------------

EXAMPLE_MARKET: dict[str, Any] = {
    "topology": {
        "kind": "explicit",
        "buyers": ["b"],
        "sellers": ["s0", "s1"],
        "links": [["b", "s0"], ["b", "s1"]],
    },
    "types": {"kind": "explicit", "v": {"b": 0.5}, "c": {"s0": 0.1, "s1": 0.11}},
    "delta": 0.9,
}


def test_an_exact_experiment_sweeping_the_approached_cost_plays_the_benchmark(tmp_path: Path):
    config = ExperimentConfig.model_validate(
        {
            "name": "costs",
            "base": {
                "market": EXAMPLE_MARKET | {"breakdown_cost": {"proposer": 0.01}},
                "population": {"kind": "fully_rational"},
                "arithmetic": "exact",
            },
            "axes": [{"path": "market.breakdown_cost.approached", "values": [0.0, 0.05]}],
            "seed": 1,
            "metrics": [
                {"kind": "rates"},
                {"kind": "price_moments"},
                {"kind": "welfare"},
                {"kind": "dispersion_gap"},
                {"kind": "distance"},
            ],
        }
    )
    table = run_experiment(config, tmp_path, fingerprint="fp").table
    rows = table[~table["reference"]].to_dict("records")
    free, costly = (
        next(r for r in rows if r["market.breakdown_cost.approached"] == cost)
        for cost in (0.0, 0.05)
    )
    # Every agent proposes (Example 4.1's selected profile) and every offer is accepted.
    assert (free["trade_rate"], costly["trade_rate"]) == (1.0, 1.0)
    # Floats of three terms near 0.4: a few ulps, far below 1e-15.
    assert_close(costly["welfare"], (0.4 + 0.4 + 0.39) / 3, 1e-15)
    # Prices at c^app = 1/20: b pays s0's cutoff c + r = 1/10 + 33/140 - 1/20; each
    # seller asks b's cutoff v - r = 1/2 - (3/35 - 1/20).
    to_seller, to_buyer = 0.1 + 33 / 140 - 0.05, 0.5 - (3 / 35 - 0.05)
    assert_close(costly["price_mean"], (to_seller + 2 * to_buyer) / 3, 1e-15)
    assert costly["dispersion_gap"] == 0.0
    # The reference is the same benchmark, so the distances to it are exactly 0.
    assert (costly["w1_to_reference"], costly["abs_dispersion_gap"]) == (0.0, 0.0)


def test_symbolic_evaluation_refuses_breakdown_costs():
    run = RunConfig.model_validate(
        {
            "market": EXAMPLE_MARKET | {"breakdown_cost": {"proposer": 0.01}},
            "population": {"kind": "fully_rational"},
            "arithmetic": "exact",
        }
    )
    with pytest.raises(ValueError, match="breakdown costs"):
        symbolic_evaluate(run, 0)
    with pytest.raises(ValueError, match="breakdown costs"):
        symbolic_evaluate_market(run.market.build(0), run.population)


def test_value_iteration_with_a_positive_approached_cost_is_refused():
    system = _system(approached_cost=F(1, 20), q=HALF, delta=NINE_TENTHS)
    with pytest.raises(ValueError, match="value iteration has no breakdown-cost mode"):
        solve_system(system, "value_iteration")


def test_a_system_refuses_q_for_an_unknown_agent():
    with pytest.raises(ValueError, match="q for an unknown agent: 'x'"):
        _system(q=HALF | {"x": F(1, 2)}, delta=NINE_TENTHS)


@pytest.mark.parametrize(
    ("q", "delta"), [({"b": F(0), "s": F(1, 2)}, NINE_TENTHS), (HALF, {"b": F(1), "s": F(9, 10)})]
)
def test_a_system_refuses_q_and_delta_out_of_range(q: dict[str, F], delta: dict[str, F]):
    with pytest.raises(ValueError, match="q and delta of 'b' must be in"):
        _system(q=q, delta=delta)
