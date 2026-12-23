"""Reproducibility, independence and input validation of named random streams."""

import math
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from barnet.rng import child, stream

SEEDS = st.integers(min_value=0, max_value=2**63 - 1)
NAMES = st.text(min_size=1, max_size=40)

# Two-sided tail of N(0, 1) with probability 1e-6: under independence, sqrt(n) times the
# sample correlation of n pairs is approximately standard normal, so a test that flags
# |r| > Z / sqrt(n) fails spuriously with probability about 1e-6 per name pair for a random
# seed (about 3e-6 for the three pairs below). The seed is fixed, so the outcome is
# deterministic. N_DRAWS sets the detectable correlation: the bound is 4.892 / sqrt(1e5)
# = 0.0155, and an injected correlation of 0.03 was confirmed to fail the test (2026-11-25).
Z_FALSE_FAILURE_1E6 = 4.892
N_DRAWS = 100_000


@given(seed=SEEDS, name=NAMES)
def test_same_seed_and_name_reproduce_the_same_draws(seed: int, name: str):
    assert np.array_equal(stream(seed, name).random(8), stream(seed, name).random(8))


@pytest.mark.parametrize(
    ("first", "second"), [("types", "proposers"), ("types", "network"), ("a", "b")]
)
def test_streams_with_different_names_are_uncorrelated(first: str, second: str):
    x = stream(20261125, first).standard_normal(N_DRAWS)
    y = stream(20261125, second).standard_normal(N_DRAWS)
    r = np.corrcoef(x, y)[0, 1]
    assert abs(r) < Z_FALSE_FAILURE_1E6 / math.sqrt(N_DRAWS)


def test_draws_do_not_depend_on_request_order():
    types_first = stream(5, "types").random(4)
    proposers_after = stream(5, "proposers").random(4)
    proposers_first = stream(5, "proposers").random(4)
    types_after = stream(5, "types").random(4)
    assert np.array_equal(types_first, types_after)
    assert np.array_equal(proposers_first, proposers_after)


def test_different_seeds_give_different_draws():
    assert not np.array_equal(stream(1, "types").random(8), stream(2, "types").random(8))


@pytest.mark.parametrize("seed", [1.5, True, "3"])
def test_non_integer_seed_is_rejected(seed: object):
    with pytest.raises(TypeError, match="seed must be an int"):
        stream(cast(int, seed), "types")


def test_numpy_integer_seed_is_accepted_as_its_value():
    assert np.array_equal(stream(np.int64(3), "types").random(4), stream(3, "types").random(4))


@pytest.mark.parametrize("name", [None, b"types", 3])
def test_non_string_name_is_rejected(name: object):
    with pytest.raises(TypeError, match="stream name must be a str"):
        stream(0, cast(str, name))


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match="seed must be non-negative, got -1"):
        stream(-1, "types")


def test_empty_name_is_rejected():
    with pytest.raises(ValueError, match="stream name must be non-empty"):
        stream(0, "")


def test_name_to_stream_mapping_is_pinned():
    # Recorded once (2026-11-25) from this implementation: a regression pin, not an
    # independent expectation. It changes only if the name-to-key mapping or the bit
    # generator changes, which would silently alter every stored run.
    assert int(stream(0, "types").integers(2**32)) == 3174656508


@given(seed=SEEDS, name=NAMES)
def test_a_child_depends_on_its_parents_seeding_not_on_its_draws(seed: int, name: str):
    parent = stream(seed, "topology")
    first = child(parent, name).random(4)
    parent.random(10)
    assert np.array_equal(child(parent, name).random(4), first)
    assert np.array_equal(child(stream(seed, "topology"), name).random(4), first)


def test_drawing_from_a_child_does_not_advance_its_parent():
    parent, twin = stream(5, "topology"), stream(5, "topology")
    child(parent, "rewired").random(100)
    assert np.array_equal(parent.random(4), twin.random(4))


def test_children_with_other_names_or_parents_draw_differently():
    parent = stream(5, "topology")
    draws = child(parent, "transform:rewired:1").random(4)
    assert not np.array_equal(child(parent, "transform:rewired:2").random(4), draws)
    assert not np.array_equal(child(stream(6, "topology"), "transform:rewired:1").random(4), draws)


def test_a_child_needs_a_name():
    with pytest.raises(ValueError, match="non-empty"):
        child(stream(1, "x"), "")
