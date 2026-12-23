"""The simulator: period-by-period runs and their event logs."""

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from barnet.examples import talamas_w
from barnet.market import BuyerSellerMarket
from barnet.market_config import MarketConfig
from barnet.run_config import RunConfig
from barnet.simulator import IdleEvent, OfferEvent, ReplacementEvent, TradeEvent, simulate

PAIR: dict[str, Any] = {
    "topology": {"kind": "explicit", "buyers": ["b0"], "sellers": ["s0"], "links": [["b0", "s0"]]},
    "types": {"kind": "explicit", "v": {"b0": 1.0}, "c": {"s0": 0.0}},
    "delta": 0.9,
}

POPULATIONS: list[dict[str, Any]] = [
    {"kind": "fully_rational"},
    {"kind": "local_talamas", "depth": 1},
    {"kind": "local_talamas", "depth": 2, "local_network": {"kind": "tree"}},
    {"kind": "local_talamas", "depth": 1, "boundary": {"kind": "pessimistic"}},
    {"kind": "local_talamas", "depth": 1, "boundary": {"kind": "prior"}},
]


def _run(market: dict[str, Any], population: dict[str, Any], **extra: Any) -> RunConfig:
    return RunConfig.model_validate({"market": market, "population": population, **extra})


def _random_market(n_b: int, n_s: int) -> dict[str, Any]:
    return {
        "topology": {"kind": "random_bipartite", "n_b": n_b, "n_s": n_s, "link_probability": 0.5},
        "types": {"kind": "uniform"},
        "delta": 0.95,
    }


def test_the_single_pair_trades_every_period_at_the_two_cutoffs():
    # Fully rational pair, n = 2, delta = 0.9: the buyer pays the seller's cutoff 9/20,
    # the seller receives the buyer's cutoff 11/20, and both are replaced after each trade.
    log = simulate(_run(PAIR, {"kind": "fully_rational"}), 0, 200)
    events = list(log)
    offers = [e for e in events if isinstance(e, OfferEvent)]
    trades = [e for e in events if isinstance(e, TradeEvent)]
    replacements = [e for e in events if isinstance(e, ReplacementEvent)]
    assert len(offers) == len(trades) == 200
    assert len(replacements) == 400
    for offer in offers:
        assert offer.accepted
        expected = 9 / 20 if offer.proposer == "b0" else 11 / 20
        # Algorithm A's float cutoffs carry a few roundings of numbers near 1/2: about 20
        # ulps of 0.45 (5.6e-17 each) at most, under 1e-15.
        assert abs(offer.price - expected) <= 1e-15
    assert {o.proposer for o in offers} == {"b0", "s0"}
    assert all((t.buyer, t.seller) == ("b0", "s0") for t in trades)


def test_the_same_seed_gives_the_same_log_and_another_seed_another():
    run = _run(talamas_w(delta=0.98).model_dump(), {"kind": "local_talamas", "depth": 1})
    assert simulate(run, 3, 500).same_history(simulate(run, 3, 500))
    assert not simulate(run, 3, 500).same_history(simulate(run, 4, 500))


def _explicit(market: BuyerSellerMarket) -> dict[str, Any]:
    """Each agent offers her first neighbor the midpoint of their types; cutoff her type."""
    strategies: dict[str, Any] = {}
    for i in market.agents:
        neighbors = market.neighbors(i)
        strategy: dict[str, Any] = {"cutoff": market.type_of(i)}
        if neighbors:
            j = neighbors[0]
            strategy |= {"receiver": j, "offer": (market.type_of(i) + market.type_of(j)) / 2}
        strategies[i] = strategy
    return {"kind": "explicit_strategy", "strategies": strategies}


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10**6), n_b=st.integers(1, 4), n_s=st.integers(1, 4))
def test_every_period_follows_the_protocol(seed: int, n_b: int, n_s: int):
    market_config = _random_market(n_b, n_s)
    built = MarketConfig.model_validate(market_config).build(seed)
    for population in [*POPULATIONS, _explicit(built)]:
        run = _run(market_config, population)
        market = run.market.build(seed)
        log = simulate(run, seed, 300)
        events = list(log)
        assert {e.period for e in events} == set(range(300))
        for period in range(300):
            this = [e for e in events if e.period == period]
            first, rest = this[0], this[1:]
            assert isinstance(first, IdleEvent | OfferEvent)
            if isinstance(first, IdleEvent):
                assert rest == []
                continue
            assert first.receiver in market.neighbors(first.proposer)
            if not first.accepted:
                assert rest == []
                continue
            trade, *replaced = rest
            assert isinstance(trade, TradeEvent)
            assert trade.price == first.price
            assert {trade.buyer, trade.seller} == {first.proposer, first.receiver}
            assert market.side(trade.buyer) == "buyer"
            assert sorted(r.agent for r in replaced if isinstance(r, ReplacementEvent)) == sorted(
                [trade.buyer, trade.seller]
            )
            assert len(replaced) == 2


def test_an_agent_without_an_offer_is_an_idle_period():
    # b0's value is below s0's cost: both are dummies, so every period is idle.
    market = {**PAIR, "types": {"kind": "explicit", "v": {"b0": 0.25}, "c": {"s0": 0.5}}}
    events = list(simulate(_run(market, {"kind": "fully_rational"}), 0, 50))
    assert len(events) == 50
    assert all(isinstance(e, IdleEvent) for e in events)


@pytest.mark.parametrize("periods", [0, -1])
def test_periods_must_be_positive(periods: int):
    with pytest.raises(ValueError, match="at least one period"):
        simulate(_run(PAIR, {"kind": "fully_rational"}), 0, periods)


def test_simulations_run_in_floating_point():
    with pytest.raises(ValueError, match="floating point"):
        simulate(_run(PAIR, {"kind": "fully_rational"}, arithmetic="exact"), 0, 10)


def test_chains_play_one_market_with_their_own_proposers():
    run = _run(talamas_w(delta=0.98).model_dump(), {"kind": "local_talamas", "depth": 1})
    plain = simulate(run, 3, 500)
    first, second = simulate(run, 3, 500, chain=0), simulate(run, 3, 500, chain=1)
    assert first.agents == second.agents == plain.agents
    assert not first.same_history(second)
    assert not first.same_history(plain)
    # Without a chain the single-run stream is used: the same log as before.
    assert plain.same_history(simulate(run, 3, 500, chain=None))
    with pytest.raises(ValueError, match="non-negative"):
        simulate(run, 3, 10, chain=-1)


@pytest.mark.parametrize("chain", [None, 0, 2])
def test_a_shorter_run_is_a_prefix_of_a_longer_one(chain: int | None):
    # Stage stability: extending a run to 2T periods keeps its first T periods.
    run = _run(_random_market(4, 4), {"kind": "local_talamas", "depth": 1})
    short, long = simulate(run, 5, 400, chain=chain), simulate(run, 5, 800, chain=chain)
    for column in ("proposer", "receiver", "outcome"):
        assert (getattr(long, column)[:400] == getattr(short, column)).all()
    assert np.array_equal(long.price[:400], short.price[:400], equal_nan=True)
