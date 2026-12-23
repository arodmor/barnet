"""The simulator agrees with the exact evaluator on stationary populations.

Under stationary agents every period is i.i.d. (design/05 §1.2), so the evaluator's
masses and transaction distribution are the exact law of each simulated period:
- each outcome count (trade, rejection, idle) is Binomial(T, p), so its frequency is
  within z sqrt(p (1 - p) / T) of p, except with probability about 1e-6 (z = 4.892,
  tests/stats.py); with p = 0 or 1 it equals p;
- given the trades, prices are i.i.d. draws from the exact transaction distribution, so
  their mean is within z sqrt(Var / N) of its mean.
Seeds are fixed, so the outcome is deterministic. The suite makes about 120 such
comparisons, so the chance that any fails spuriously for a fresh seed is about 1.2e-4.
At T = 10,000 a mass is checked to within at most 4.892 * 0.005 = 0.024, so a simulator
that got a mass wrong by 0.05 or more would fail. The power test shows the checks do
fail: each simulated log is checked against the exact law of a *different* population,
whose masses or prices differ.

The evaluator and the simulator share the agents and the protocols, so these tests
check the simulator's sampling and its log, not the agents themselves (those are
checked against the solver and by hand elsewhere).
"""

import math
from typing import Any

import pytest

from barnet.evaluator import evaluate
from barnet.examples import talamas_w
from barnet.metrics import Outcome, price_mean, rates
from barnet.run_config import RunConfig
from barnet.simulator import simulate
from tests.stats import Z_FALSE_FAILURE_1E6 as Z
from tests.test_explicit_strategies import MARKET as EXPLICIT_MARKET
from tests.test_explicit_strategies import STRATEGIES

PERIODS = 10_000


# A 3 x 3 random market; it is built from the run seed (11) like any run.
RANDOM: dict[str, Any] = {
    "topology": {"kind": "random_bipartite", "n_b": 3, "n_s": 3, "link_probability": 0.6},
    "types": {"kind": "uniform"},
    "delta": 0.9,
}
RANDOM_4_BY_3: dict[str, Any] = {
    "topology": {"kind": "random_bipartite", "n_b": 4, "n_s": 3, "link_probability": 0.5},
    "types": {"kind": "uniform"},
    "delta": 0.95,
}
MARKETS = [talamas_w(delta=0.98).model_dump(), RANDOM, RANDOM_4_BY_3]
DEPTH_K = [
    {"kind": "local_talamas", "depth": depth, "local_network": {"kind": network}, "boundary": rule}
    for depth in (1, 2)
    for network in ("induced", "tree")
    for rule in ({"kind": "truncation"}, {"kind": "pessimistic"}, {"kind": "prior"})
]
CASES = [
    *[(market, {"kind": "fully_rational"}) for market in MARKETS],
    *[(market, population) for market in MARKETS for population in DEPTH_K],
    (EXPLICIT_MARKET, {"kind": "explicit_strategy", "strategies": STRATEGIES}),
]


def _agree(observed: float, expected: float, threshold: float) -> bool:
    # A degenerate statistic (p = 0 or 1, or a single price) has no sampling error.
    return observed == expected if threshold == 0 else abs(observed - expected) <= threshold


def _agreements(simulated_run: RunConfig, exact_run: RunConfig, seed: int) -> list[bool]:
    """Whether each statistic of ``simulated_run``'s log is within its threshold of
    ``exact_run``'s exact value (the same run, unless a power test swaps them)."""
    exact = evaluate(exact_run, seed)
    market = simulated_run.market.build(seed)
    simulated = Outcome.of_log(market, simulate(simulated_run, seed, PERIODS))
    observed = rates(simulated)
    checks: list[bool] = []
    for p, frequency in (
        (float(exact.trade_mass), observed.trade),
        (float(exact.rejection_mass), observed.rejection),
        (float(exact.idle_mass), observed.idle),
    ):
        checks.append(_agree(frequency, p, Z * math.sqrt(p * (1 - p) / PERIODS)))
    prices = exact.transaction_prices
    mean = price_mean(simulated)
    if prices.mean is not None and prices.variance is not None and mean is not None:
        trades = round(observed.trade * PERIODS)
        threshold = Z * math.sqrt(float(prices.variance) / trades)
        checks.append(_agree(mean, float(prices.mean), threshold))
    return checks


def _id(case: tuple[dict[str, Any], dict[str, Any]]) -> str:
    market, population = case
    names = {0: "W", 1: "random3x3", 2: "random4x3"}
    name = next((names[i] for i, m in enumerate(MARKETS) if m == market), "explicit")
    extras = [
        str(population.get("depth", "")),
        population.get("local_network", {}).get("kind", ""),
        population.get("boundary", {}).get("kind", ""),
    ]
    return "-".join([name, population["kind"], *[e for e in extras if e]])


@pytest.mark.parametrize("case", CASES, ids=[_id(c) for c in CASES])
def test_the_simulator_agrees_with_the_evaluator(case: tuple[dict[str, Any], dict[str, Any]]):
    market, population = case
    run = RunConfig.model_validate({"market": market, "population": population})
    assert all(_agreements(run, run, seed=11))


W_MARKET = talamas_w(delta=0.98).model_dump()
MISMATCHES = [
    # Fully rational agents never have an offer rejected; at depth 1, b3's is (mass 1/5).
    ({"kind": "fully_rational"}, {"kind": "local_talamas", "depth": 1}),
    # Under the pessimistic rule at depth 1 every offer is rejected; under truncation,
    # four of five are accepted.
    (
        {"kind": "local_talamas", "depth": 1, "boundary": {"kind": "pessimistic"}},
        {"kind": "local_talamas", "depth": 1},
    ),
    # At depth 2 b3 trades at s2's cutoff instead of being rejected: the masses and the
    # mean price both move.
    ({"kind": "local_talamas", "depth": 2}, {"kind": "local_talamas", "depth": 1}),
]


@pytest.mark.parametrize(("simulated", "expected"), MISMATCHES)
def test_the_checks_detect_a_simulator_that_samples_the_wrong_law(
    simulated: dict[str, Any], expected: dict[str, Any]
):
    simulated_run = RunConfig.model_validate({"market": W_MARKET, "population": simulated})
    exact_run = RunConfig.model_validate({"market": W_MARKET, "population": expected})
    assert not all(_agreements(simulated_run, exact_run, seed=11))
