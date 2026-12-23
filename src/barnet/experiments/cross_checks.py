"""Cross-checks: a run's evaluation against a simulation of it, in floating point.

Every period of a stationary run is i.i.d. (``design/05 §1.2``), so the evaluated
masses and transaction distribution are the law of each simulated period. Each statistic
is compared within a **Bernstein bound**, which holds for any sample size (no normal
approximation): for n i.i.d. draws with variance s2 and |X - mean| <= m,

    P(|sample mean - mean| >= t) <= 2 exp(-n t^2 / (2 s2 + 2 m t / 3)),

so with L = ln(2 / FALSE_FAILURE) the bound t = (L m / 3 + sqrt((L m / 3)^2 + 2 n L s2)) / n
is exceeded with probability at most FALSE_FAILURE (1e-6).
- Each outcome frequency (trade, rejection, idle) over the simulated periods is a mean
  of indicators: s2 = p (1 - p), m = max(p, 1 - p).
- Given its N trades, the mean price is a mean of N i.i.d. prices: s2 is the variance of
  transaction prices and m the largest distance of a price from their mean; the bound
  holds given N, so it holds unconditionally.

A statistic with no sampling variation (p = 0 or 1, a single price) has bound 0 and
cannot fail by chance. Every comparison also allows for rounding (``ROUNDING``): the
evaluation and the metrics sum floats, a few ulps per term. A failed comparison is
therefore a disagreement between the evaluator and the simulator, unless a
one-in-a-million draw.
"""

import math
from dataclasses import dataclass

from barnet.experiments.config import CrossCheck
from barnet.metrics import Outcome, price_mean, price_variance, rates
from barnet.run_config import RunConfig
from barnet.simulator import simulate

#: The probability that one comparison with a positive bound fails by chance, at most.
FALSE_FAILURE = 1e-6
#: Relative allowance for float rounding: the metrics sum at most a few hundred terms,
#: each correct to about 1e-16 relative, far below 1e-12.
ROUNDING = 1e-12

__all__ = [
    "FALSE_FAILURE",
    "ROUNDING",
    "Comparison",
    "CrossCheck",
    "CrossCheckResult",
    "bernstein_bound",
    "check_against_simulation",
    "compare",
]


@dataclass(frozen=True)
class Comparison:
    """One statistic of a cross-check: evaluated and simulated values, bound, verdict.

    ``threshold`` is the Bernstein bound (0 for a statistic without sampling variation);
    the values agree if they differ by at most the threshold plus the rounding allowance.
    """

    statistic: str
    exact: float
    simulated: float
    threshold: float
    agrees: bool


@dataclass(frozen=True)
class CrossCheckResult:
    """The comparisons of one cross-check over ``periods`` simulated periods.

    Parameters
    ----------
    periods
        The periods simulated.
    comparisons
        Each statistic's exact and simulated values.
    """

    periods: int
    comparisons: tuple[Comparison, ...]

    @property
    def passed(self) -> bool:
        """Whether every comparison agrees."""
        return all(c.agrees for c in self.comparisons)


def bernstein_bound(draws: int, variance: float, spread: float) -> float:
    """Return t with P(|mean of ``draws`` - expectation| >= t) <= FALSE_FAILURE.

    ``variance`` is each draw's variance and ``spread`` bounds each draw's distance
    from the expectation (Bernstein's inequality; module docstring). With variance 0
    every draw is the expectation, so the bound is 0.
    """
    if variance == 0:
        return 0.0
    log_term = math.log(2 / FALSE_FAILURE)
    linear = log_term * spread / 3
    return (linear + math.sqrt(linear**2 + 2 * draws * log_term * variance)) / draws


def _compare(statistic: str, exact: float, simulated: float, threshold: float) -> Comparison:
    allowance = threshold + ROUNDING * max(1.0, abs(exact))
    return Comparison(statistic, exact, simulated, threshold, abs(simulated - exact) <= allowance)


def compare(exact: Outcome, simulated: Outcome, periods: int) -> CrossCheckResult:
    """Compare a simulated outcome of ``periods`` periods with an evaluated outcome."""
    expected, observed = rates(exact), rates(simulated)
    comparisons = [
        _compare(name, p, frequency, bernstein_bound(periods, p * (1 - p), max(p, 1 - p)))
        for name, p, frequency in (
            ("trade_rate", expected.trade, observed.trade),
            ("rejection_rate", expected.rejection, observed.rejection),
            ("idle_rate", expected.idle, observed.idle),
        )
    ]
    mean, variance = price_mean(exact), price_variance(exact)
    observed_mean = price_mean(simulated)
    # Without simulated trades the trade rate's comparison already covers the prices.
    if mean is not None and variance is not None and observed_mean is not None:
        trades = round(observed.trade * periods)
        spread = max(abs(r.price - mean) for r in exact.trades if r.price is not None)
        threshold = bernstein_bound(trades, variance, spread)
        comparisons.append(_compare("price_mean", mean, observed_mean, threshold))
    return CrossCheckResult(periods, tuple(comparisons))


def check_against_simulation(run: RunConfig, run_seed: int, periods: int) -> CrossCheckResult:
    """Simulate ``run`` for ``periods`` periods and compare it with its evaluation.

    Both run in floating point whatever the run's arithmetic, so the check compares the
    simulator with the evaluator, not one arithmetic with another.

    Parameters
    ----------
    run
        The run configuration.
    run_seed
        The run seed.
    periods
        The periods to simulate.

    Returns
    -------
    CrossCheckResult
        The comparisons.
    """
    float_run = run.model_copy(update={"arithmetic": "float"})
    observed = Outcome.of_log(
        float_run.market.build(run_seed), simulate(float_run, run_seed, periods)
    )
    return compare(Outcome.of_run(float_run, run_seed), observed, periods)
