"""Typed closeness assertions (``pytest.approx`` has untyped stubs under pyright strict)."""

import math
from collections.abc import Mapping
from fractions import Fraction

type Real = float | Fraction


def assert_close(actual: Real, expected: Real, tol: float) -> None:
    """Assert ``|actual - expected| <= tol``, showing both values on failure."""
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol), (
        f"{actual} differs from {expected} by more than {tol}"
    )


def assert_all_close[K](actual: Mapping[K, Real], expected: Mapping[K, Real], tol: float) -> None:
    """Assert the same keys and every value within ``tol``, naming the first that is not."""
    assert set(actual) == set(expected), f"keys differ: {[*actual]} vs {[*expected]}"
    for key, value in expected.items():
        assert math.isclose(actual[key], value, rel_tol=0.0, abs_tol=tol), (
            f"{key}: {actual[key]} differs from {value} by more than {tol}"
        )
