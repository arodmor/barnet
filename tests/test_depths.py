"""Heterogeneous depths of local Talamas agents: per side, per agent, mixed with k = inf."""

from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from barnet.evaluator import Offer, evaluate
from barnet.examples import talamas_w
from barnet.run_config import RunConfig

# Market W at delta = 0.98, n = 5: chi = (49/250) / (54/250) = 49/54, and a free pair
# shares its surplus at chi / (1 + chi) = 49/103 each (design/04 §2.4).
F = Fraction


def _run(depth: Any, arithmetic: str = "exact") -> RunConfig:
    return RunConfig.model_validate(
        {
            "market": talamas_w(delta=0.98).model_dump(),
            "population": {"kind": "local_talamas", "depth": depth},
            "arithmetic": arithmetic,
        }
    )


def test_buyers_at_depth_1_and_sellers_at_depth_2():
    # Buyers see only their neighbors: b1 and b2 each see one pair and offer the
    # seller's pair cutoff (4900/103 and 4020/103); b3 sees s1 and s2 without their other
    # buyers and offers s1 49/103 * 50 = 2450/103. Sellers see two links out: s1's own
    # cutoff is 4900/103 (b1-s1 mutual), s2's is 20 + 49/103 * 40 = 4020/103 (b2-s2
    # mutual). So b1 and b2 are accepted at exactly the sellers' cutoffs, b3 is
    # rejected, and the sellers offer the buyers' pair cutoffs, which the buyers' own
    # depth-1 models match.
    outcome = evaluate(_run({"buyers": 1, "sellers": 2}), 0)
    assert outcome.offers == {
        "b1": Offer("s1", F(4900, 103), accepted=True),
        "b2": Offer("s2", F(4020, 103), accepted=True),
        "b3": Offer("s1", F(2450, 103), accepted=False),
        "s1": Offer("b1", F(5400, 103), accepted=True),
        "s2": Offer("b2", F(4220, 103), accepted=True),
    }
    assert outcome.rejection_mass == F(1, 5)


def test_buyers_at_depth_2_and_sellers_at_depth_1():
    # b3 now sees the whole market and offers s2 4020/103, which is s2's own cutoff at
    # depth 1 (she sees b2 and b3; b2-s2 is mutual). No offer is rejected.
    # The other offers are as at depth 1: b1 and b2 see s1's and s2's pairs (their other
    # buyer is an edge agent who, under truncation, prefers no one else), and each
    # seller's own depth-1 cutoff is her pair cutoff.
    outcome = evaluate(_run({"buyers": 2, "sellers": 1}), 0)
    assert outcome.offers == {
        "b1": Offer("s1", F(4900, 103), accepted=True),
        "b2": Offer("s2", F(4020, 103), accepted=True),
        "b3": Offer("s2", F(4020, 103), accepted=True),
        "s1": Offer("b1", F(5400, 103), accepted=True),
        "s2": Offer("b2", F(4220, 103), accepted=True),
    }
    assert outcome.rejection_mass == 0


def test_one_agents_depth_changes_the_outcome():
    everyone_at_2 = dict.fromkeys(("b1", "b2", "b3", "s1", "s2"), 2)
    assert evaluate(_run({"agents": everyone_at_2}), 0).rejection_mass == 0
    b3_at_1 = {**everyone_at_2, "b3": 1}
    outcome = evaluate(_run({"agents": b3_at_1}), 0)
    assert outcome.rejection_mass == F(1, 5)
    assert outcome.offers["b3"] == Offer("s1", F(2450, 103), accepted=False)


def test_agents_at_unbounded_depth_play_their_fully_rational_strategy():
    rational = evaluate(
        RunConfig.model_validate(
            {
                "market": talamas_w(delta=0.98).model_dump(),
                "population": {"kind": "fully_rational"},
                "arithmetic": "exact",
            }
        ),
        0,
    )
    mixed = evaluate(_run({"agents": {"b1": 1, "b2": 1, "b3": None, "s1": 1, "s2": 1}}), 0)
    offer, expected = mixed.offers["b3"], rational.offers["b3"]
    assert isinstance(offer, Offer)
    assert isinstance(expected, Offer)
    assert (offer.receiver, offer.price) == (expected.receiver, expected.price)


@pytest.mark.parametrize(
    ("depth", "error", "message"),
    [
        ({"agents": {"b1": 1, "b2": 1, "b3": 1, "s1": 1}}, ValueError, "no depth for 's2'"),
        (
            {"agents": {"b1": 1, "b2": 1, "b3": 1, "s1": 1, "s2": 1, "x": 1}},
            ValueError,
            "depth for an agent that is not an agent of the market: 'x'",
        ),
        ({"buyers": 1}, ValidationError, "sellers"),
        ({"sellers": 0, "buyers": 1}, ValidationError, "greater than or equal to 1"),
    ],
)
def test_invalid_depths_are_rejected(depth: Any, error: type[Exception], message: str):
    with pytest.raises(error, match=message):
        evaluate(_run(depth), 0)


@pytest.mark.parametrize(
    "depth", [2, None, {"buyers": 1, "sellers": None}, {"agents": {"b1": 1, "s1": None}}]
)
def test_every_depth_shape_round_trips_through_json(depth: Any):
    run = _run(depth)
    assert RunConfig.model_validate_json(run.model_dump_json()) == run
