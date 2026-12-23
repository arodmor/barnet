"""Test-suite configuration.

Hypothesis is derandomized so every run draws the same examples: test outcomes are
reproducible, as the scientific-code skill requires for stochastic tests.
"""

from hypothesis import settings

settings.register_profile("reproducible", derandomize=True)
settings.load_profile("reproducible")
