"""Degree laws: the degrees a configuration model gives its agents.

A degree law is a given sequence, or a distribution to draw from (Poisson, power law).
The configuration families (``configuration``, ``bipartite_configuration``) take one per
network, or one per side; they check the bounds that depend on the network (the largest
possible degree), so the laws themselves check only what is intrinsic to them.
"""

from typing import Annotated, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

type Degrees = npt.NDArray[np.int64]


class _DegreeLaw(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SequenceDegrees(_DegreeLaw):
    """A given degree sequence: the k-th agent has degree ``values[k]``.

    Parameters
    ----------
    law
        ``"sequence"``.
    values
        The degrees, each at least 0.
    """

    law: Literal["sequence"] = "sequence"
    values: tuple[Annotated[int, Field(ge=0)], ...] = Field(min_length=1)

    @property
    def n(self) -> int:
        """The number of agents."""
        return len(self.values)


class PoissonDegrees(_DegreeLaw):
    """Degrees drawn independently from a Poisson distribution, capped at the largest possible.

    Parameters
    ----------
    law
        ``"poisson"``.
    n
        The number of agents, at least 1.
    mean
        The Poisson mean, greater than 0.
    """

    law: Literal["poisson"] = "poisson"
    n: int = Field(ge=1)
    mean: float = Field(gt=0)


class PowerLawDegrees(_DegreeLaw):
    """Degrees drawn independently with P(d) proportional to d^(-gamma).

    The support is ``min_degree``, ..., ``max_degree``, where ``max_degree`` defaults to the
    largest possible degree in the network.

    Parameters
    ----------
    law
        ``"power_law"``.
    n
        The number of agents, at least 1.
    gamma
        The exponent, greater than 1.
    min_degree
        The smallest degree, at least 1.
    max_degree
        The largest degree; the largest possible if omitted.

    Raises
    ------
    ValueError
        If ``max_degree`` is less than ``min_degree``.
    """

    law: Literal["power_law"] = "power_law"
    n: int = Field(ge=1)
    gamma: float = Field(gt=1)
    min_degree: int = Field(ge=1)
    max_degree: int | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.max_degree is not None and self.max_degree < self.min_degree:
            raise ValueError("max_degree must be at least min_degree")
        return self


type DegreeLaw = Annotated[
    SequenceDegrees | PoissonDegrees | PowerLawDegrees, Field(discriminator="law")
]


def degree_bounds(law: DegreeLaw, largest: int) -> tuple[int, int]:
    """Return the smallest and largest degree ``law`` gives when none may exceed ``largest``.

    Raises
    ------
    ValueError
        If the law's degrees cannot fit under ``largest``; the message says why.
    """
    if isinstance(law, SequenceDegrees):
        if max(law.values) > largest:
            raise ValueError(f"each degree must be at most {largest}")
        return min(law.values), max(law.values)
    if isinstance(law, PoissonDegrees):
        return 0, largest
    top = largest if law.max_degree is None else law.max_degree
    if not law.min_degree <= top <= largest:
        raise ValueError(f"the degrees must satisfy min_degree <= max_degree <= {largest}")
    return law.min_degree, top


def draw_degrees(law: DegreeLaw, rng: np.random.Generator, largest: int) -> Degrees:
    """Return the law's degrees: the sequence, or a draw capped at ``largest``."""
    if isinstance(law, SequenceDegrees):
        return np.array(law.values, dtype=np.int64)
    low, high = degree_bounds(law, largest)
    if isinstance(law, PoissonDegrees):
        return np.minimum(rng.poisson(law.mean, size=law.n), high).astype(np.int64)
    return power_law(rng, law.n, law.gamma, low, high)


def power_law(rng: np.random.Generator, size: int, gamma: float, low: int, high: int) -> Degrees:
    """Draw ``size`` degrees in [low, high] with P(d) proportional to d^(-gamma)."""
    support = np.arange(low, high + 1)
    weights = support.astype(np.float64) ** -gamma
    return rng.choice(support, size=size, p=weights / weights.sum()).astype(np.int64)


def move_to_total(
    rng: np.random.Generator, degrees: Degrees, target: int, low: int, high: int
) -> Degrees:
    """Move randomly chosen degrees by one, within [low, high], until they sum to ``target``.

    ``target`` must lie in ``[len(degrees) * low, len(degrees) * high]``, so the loop ends.
    """
    moved = degrees.copy()
    while (gap := target - int(moved.sum())) != 0:
        movable = np.flatnonzero(moved < high) if gap > 0 else np.flatnonzero(moved > low)
        chosen = rng.choice(movable, size=min(abs(gap), movable.size), replace=False)
        moved[chosen] += 1 if gap > 0 else -1
    return moved
