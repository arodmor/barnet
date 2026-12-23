"""Sampled experiments shared by the sensitivity analysis and figure tests."""

from typing import Any

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig
from tests.experiment_support import RANDOM_3X3

W_MARKET: dict[str, Any] = talamas_w(delta=0.95).model_dump(mode="json")


def market_w_sampled(
    method: str = "saltelli", size: int = 32, replications: int = 2
) -> ExperimentConfig:
    """Market W sampled over delta and a saturated depth (exact, no noise)."""
    # Depths 2 to 4 all equal full rationality on Market W (saturation), so the metrics
    # do not depend on the sampled depth (null), while delta moves prices (power).
    return ExperimentConfig.model_validate(
        {
            "name": "w-sensitivity",
            "base": {"market": W_MARKET, "population": {"kind": "local_talamas", "depth": 2}},
            "replications": replications,
            "seed": 3,
            "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
            "sample": {
                "method": method,
                "size": size,
                "parameters": [
                    {"path": "market.delta", "low": 0.8, "high": 0.99},
                    {"path": "population.depth", "low": 2, "high": 4, "integer": True},
                ],
            },
            "study": "sensitivity",
        }
    )


def random_sampled(replications: int, link: tuple[float, float] = (0.3, 0.9)) -> ExperimentConfig:
    """Random 3 x 3 markets sampled over link probability and delta, depths 1 and infinity."""
    return ExperimentConfig.model_validate(
        {
            "name": "random-sensitivity",
            "base": {"market": RANDOM_3X3, "population": {"kind": "local_talamas", "depth": 1}},
            "axes": [{"path": "population.depth", "values": [1, None]}],
            "replications": replications,
            "seed": 9,
            "metrics": [{"kind": "rates"}, {"kind": "price_moments"}],
            "sample": {
                "method": "saltelli",
                "size": 8,
                "parameters": [
                    {"path": "market.topology.link_probability", "low": link[0], "high": link[1]},
                    {"path": "market.delta", "low": 0.9, "high": 0.99},
                ],
            },
            "study": "sensitivity",
        }
    )
