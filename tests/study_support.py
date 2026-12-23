"""Test-only studies, registered here, that exercise barnet's study machinery.

Research studies live in the projects that declare them. These two have their usual
shapes: a sweep along depth with a claim, a summary, sign counts and figures, and a
sensitivity study with figures per metric. Importing this module registers them once.
"""

import math

import pandas as pd

from barnet.analysis import (
    DEPTH,
    ClaimSpec,
    MainEffectsFigure,
    MarketSweep,
    MarketSweepsFigure,
    NetworkFigure,
    SignalNoiseFigure,
    SignSpec,
    SobolFigure,
    Study,
    SummarySpec,
    SweepFigure,
    Undefined,
    register_study,
)
from barnet.conjectures import Verdict

#: The test claim's description, which figures refer to.
GAP_CLAIM = "Delta(k) >= 0 at every finite k"
#: The metrics whose sensitivity figures the test sensitivity study draws.
SENSITIVITY_METRICS = ("price_variance", "dispersion_gap", "w1_to_reference", "trade_rate")


def gap_nonnegative(sweep: MarketSweep) -> Verdict | Undefined:
    """Delta(k) >= 0 at every finite depth. Measure: -min Delta(k)."""
    gaps = [
        float(gap)
        for depth, gap in zip(
            sweep.rows[DEPTH].tolist(), sweep.rows["dispersion_gap"].tolist(), strict=True
        )
        if not pd.isna(depth)
    ]
    if not gaps or any(math.isnan(g) for g in gaps):
        return Undefined("dispersion_gap undefined at some depth")
    worst = -min(gaps)
    return Verdict(holds=worst <= 0, measure=worst, comparisons=len(gaps))


SWEEP_STUDY = register_study(
    Study(
        "test_sweep",
        "Test study: the dispersion gap along depth k",
        claims=(ClaimSpec("T1", GAP_CLAIM, gap_nonnegative),),
        summaries=(
            SummarySpec(
                "mean Delta(k) by depth, pooled over market size and density",
                "dispersion_gap",
                pool_market=True,
                keep=("market.delta",),
            ),
        ),
        signs=(SignSpec("markets by the sign of Delta(k)", "dispersion_gap"),),
        figures=(
            SweepFigure("dispersion_gap", pool_market=True, keep=("market.delta",)),
            MarketSweepsFigure(GAP_CLAIM, "dispersion_gap"),
            NetworkFigure(GAP_CLAIM, "cutoff_error"),
        ),
    )
)

SENSITIVITY_STUDY = register_study(
    Study(
        "test_sensitivity",
        "Test study: sensitivity with main-effect and Sobol figures per metric",
        sensitivity=True,
        figures=(
            SignalNoiseFigure(),
            *(
                spec
                for metric in SENSITIVITY_METRICS
                for spec in (MainEffectsFigure(metric), SobolFigure(metric))
            ),
        ),
    )
)
