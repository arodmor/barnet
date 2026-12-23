"""Scale: shared solves at unbounded depth change no result."""

from typing import Any

import pytest

from barnet import EXACT, FLOAT, LocalTalamas, MarketConfig, StationaryAgent
from barnet.local_models import local_cutoffs_in


def _market(link_probability: float, seed: int) -> Any:
    config = MarketConfig.model_validate(
        {
            "topology": {
                "kind": "random_bipartite",
                "n_b": 9,
                "n_s": 8,
                "link_probability": link_probability,
            },
            "types": {"kind": "uniform"},
            "delta": 0.95,
        }
    )
    return config.build(seed)


@pytest.mark.parametrize("numbers", [FLOAT, EXACT], ids=["float", "exact"])
@pytest.mark.parametrize("local_network", ["induced", "tree"])
@pytest.mark.parametrize("boundary", ["truncation", "pessimistic", "prior"])
@pytest.mark.parametrize(("link_probability", "seed"), [(0.15, 0), (0.15, 3), (0.4, 1)])
def test_unbounded_agents_match_one_solve_per_agent(
    numbers: Any, local_network: str, boundary: str, link_probability: float, seed: int
) -> None:
    # Sparse draws are disconnected, so several components share no solve. Mixed depths
    # check that bounded agents are untouched.
    market = _market(link_probability, seed)
    depths = {a: None if n % 3 else 1 for n, a in enumerate(market.agents)}
    population = LocalTalamas.model_validate(
        {
            "kind": "local_talamas",
            "depth": {"agents": depths},
            "local_network": {"kind": local_network},
            "boundary": {"kind": boundary},
        }
    )
    built = population.build(market, numbers)
    system = numbers.system(market)
    for agent in market.agents:
        alone = local_cutoffs_in(
            system, agent, depths[agent], population.local_network, population.boundary
        )
        receiver = alone.receiver
        expected = StationaryAgent(
            market.side(agent),
            receiver,
            None if receiver is None else alone.neighbors[receiver],
            alone.own,
        )
        assert built[agent] == expected  # bit for bit, not approximately
