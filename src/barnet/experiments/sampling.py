"""Samples of continuous parameters: Morris, Saltelli and random points.

An experiment's ``sample`` block names scalar fields of the run configuration (dotted
paths, as axes do) with ranges. SALib draws points in the unit cube; each coordinate is
mapped to its parameter's range, uniformly (``low + u (high - low)``), log-uniformly
(``log`` parameters) or onto the integers ``low..high`` with equal probability
(``integer`` parameters: ``low + floor(u (high - low + 1))``, the top coordinate 1
mapped to ``high``; on Morris's grid of levels, the nearest integer to
``low + u (high - low)`` instead, so that the levels spread evenly with both ends). The methods:

- ``morris``: ``size`` trajectories of D + 1 points on a grid of ``levels`` levels, for
  elementary effects (Morris 1991; Campolongo, Cariboni and Saltelli 2007);
- ``saltelli``: a scrambled Sobol sequence of base ``size`` N (a power of 2) arranged
  for first- and total-order Sobol indices, N (D + 2) points (Saltelli et al. 2010);
- ``random``: ``size`` independent uniform points, for exploration.

The sampler's seed comes from the experiment seed's ``"sample"`` stream, so the points
are reproducible and independent of the run seeds.
"""

import math
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator
from SALib.sample import morris, sobol

from barnet.components import Component
from barnet.rng import stream

type SampledValue = float | int


def paths_overlap(a: str, b: str) -> bool:
    """Whether two dotted configuration paths set the same field, or one a part of the other."""
    first, second = a.split("."), b.split(".")
    shorter = min(len(first), len(second))
    return first[:shorter] == second[:shorter]


class SampleParameter(Component):
    """One sampled scalar field: its dotted path and range (``integer`` or ``log``).

    Parameters
    ----------
    path
        The field's dotted path in the run configuration.
    low
        The low end of its range.
    high
        The high end of its range.
    integer
        Whether the field takes integers ``low..high``.
    log
        Whether values are log-uniform on the range.
    """

    path: str = Field(min_length=1)
    low: float
    high: float
    integer: bool = False
    log: bool = False

    @property
    def segments(self) -> tuple[str, ...]:
        """The path's field names, outermost first."""
        return tuple(self.path.split("."))

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low < self.high):
            raise ValueError(f"parameter {self.path!r} needs finite low < high")
        if self.log and self.low <= 0:
            raise ValueError(f"a log parameter needs low > 0: {self.path!r}")
        if self.integer and (not self.low.is_integer() or not self.high.is_integer()):
            raise ValueError(f"parameter {self.path!r} needs integer bounds")
        if self.integer and self.log:
            raise ValueError(f"parameter {self.path!r} cannot be both integer and log")
        return self

    def value(self, u: float, *, on_grid: bool = False) -> SampledValue:
        """Return the parameter's value at unit coordinate ``u`` (module docstring).

        Parameters
        ----------
        u
            A coordinate in [0, 1].
        on_grid
            Whether ``u`` is a level of Morris's grid: an integer parameter then takes the
            nearest integer to ``low + u (high - low)``, so that the levels spread evenly
            over the range with both ends; otherwise integers are equally likely (flooring).

        Returns
        -------
        float or int
            The parameter's value.
        """
        if self.integer:
            low, high = int(self.low), int(self.high)
            if on_grid:
                return low + math.floor(u * (high - low) + 0.5)  # halves round up
            return min(low + math.floor(u * (high - low + 1)), high)
        if self.log:
            return math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        return self.low + u * (self.high - self.low)


@dataclass(frozen=True)
class Sample:
    """Sample points: their unit-cube coordinates (points x parameters) and values.

    Parameters
    ----------
    unit
        The points' unit-cube coordinates, points x parameters.
    values
        Each point's values, by path.
    """

    unit: npt.NDArray[np.float64]
    values: tuple[dict[str, SampledValue], ...]


class SampleSettings(Component):
    """An experiment's sample of continuous parameters (module docstring).

    Parameters
    ----------
    method
        ``"morris"``, ``"saltelli"`` or ``"random"``.
    size
        Morris's trajectories, Saltelli's base N (a power of 2), or the number of random
        points.
    levels
        The levels of Morris's grid.
    parameters
        The sampled fields.
    """

    method: Literal["morris", "saltelli", "random"]
    size: int = Field(ge=1)
    levels: int = Field(default=4, ge=2)
    parameters: tuple[SampleParameter, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.method == "saltelli" and self.size & (self.size - 1):
            raise ValueError(f"a Saltelli sample's size must be a power of 2, got {self.size}")
        for i, a in enumerate(self.parameters):
            for b in self.parameters[i + 1 :]:
                if paths_overlap(a.path, b.path):
                    raise ValueError(f"sample paths overlap: {a.path!r} and {b.path!r}")
        return self

    def problem(self) -> dict[str, object]:
        """Return the SALib problem of the unit cube, one dimension per parameter.

        Returns
        -------
        dict
            The SALib problem.
        """
        names = [p.path for p in self.parameters]
        return {"num_vars": len(names), "names": names, "bounds": [[0.0, 1.0]] * len(names)}

    def points(self) -> int:
        """Return the number of sample points.

        Returns
        -------
        int
            The number of sample points.
        """
        dimensions = len(self.parameters)
        if self.method == "morris":
            return self.size * (dimensions + 1)
        if self.method == "saltelli":
            return self.size * (dimensions + 2)
        return self.size

    def draw(self, seed: int) -> Sample:
        """Return the sample of the experiment with seed ``seed``.

        Parameters
        ----------
        seed
            The experiment seed.

        Returns
        -------
        Sample
            The sample points.
        """
        generator = stream(seed, "sample")
        sampler_seed = int(generator.integers(2**31))
        if self.method == "morris":
            unit = morris.sample(
                self.problem(), self.size, num_levels=self.levels, seed=sampler_seed
            )
        elif self.method == "saltelli":
            unit = sobol.sample(
                self.problem(), self.size, calc_second_order=False, seed=sampler_seed
            )
        else:
            unit = generator.random((self.size, len(self.parameters)))
        unit = np.asarray(unit, dtype=np.float64)
        values = tuple(
            {
                p.path: p.value(float(u), on_grid=self.method == "morris")
                for p, u in zip(self.parameters, row, strict=True)
            }
            for row in unit
        )
        return Sample(unit, values)
