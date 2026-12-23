"""Shared experiments and claims for the figure tests."""

from pathlib import Path
from typing import Any

from barnet.analysis import MarketSweep
from barnet.conjectures import Verdict
from barnet.experiments import ExperimentConfig, StoredExperiment, load_results, run_experiment
from tests.experiment_support import RANDOM_3X3

DEPTHS = [1, 2, None]


def experiment_of(tmp_path: Path, deltas: list[float] | None = None) -> StoredExperiment:
    """Run and load a depth sweep on random 3 x 3 markets (optionally over delta)."""
    axes: list[dict[str, Any]] = [{"path": "population.depth", "values": DEPTHS}]
    if deltas is not None:
        axes.append({"path": "market.delta", "values": deltas})
    config = ExperimentConfig.model_validate(
        {
            "name": "sweep",
            "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": axes,
            "replications": 8,
            "seed": 17,
            "metrics": [{"kind": "rates"}, {"kind": "price_moments"}, {"kind": "dispersion_gap"}],
        }
    )
    run_experiment(config, tmp_path)
    return load_results(tmp_path, "sweep")


def constant_trade_rate(sweep: MarketSweep) -> Verdict:
    """Claim: the trade rate does not depend on depth (false where depth-1 agents reject)."""
    # "The trade rate does not depend on depth": false wherever depth-1 agents reject.
    values = [float(v) for v in sweep.rows["trade_rate"].tolist()]
    spread = max(values) - min(values)
    return Verdict(spread <= 1e-12, spread, len(values) - 1)
