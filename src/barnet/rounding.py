"""The rounding tolerance: when two float values computed from equal quantities tie.

Metrics are floats computed from exact (or float) evaluations: sums of at most a few
hundred terms, each rounded to about 1e-16 relative, so values that are equal in exact
arithmetic agree to about 1e-13 of their scale. Differences within ``ROUNDING`` of the
scale (at least 1) are therefore ties, not signs or effects; 1e-12 leaves a margin of
ten over that estimate and is far below every effect the studies measure (1e-7 and up).
"""

#: Relative tolerance below which two metric values are a tie (see the module docstring).
ROUNDING = 1e-12


def tie_tolerance(*values: float) -> float:
    """Return the absolute tie tolerance for values of this size: ROUNDING * max(1, |v|)."""
    return ROUNDING * max(1.0, *(abs(v) for v in values))
