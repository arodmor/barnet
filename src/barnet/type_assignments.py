"""Type assignments: how buyers get values and sellers get costs.

Each type assignment is a component (``barnet.components``) registered in
:data:`type_assignments`. Random assignments draw from the generator they are given (the
run's ``"types"`` stream).
"""

import math
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal, Self, override

import numpy as np
from pydantic import AfterValidator, PlainSerializer, model_validator

from barnet.components import Component, Registry
from barnet.market import BipartiteNetwork


@dataclass(frozen=True)
class Types:
    """Buyers' values ``v`` and sellers' costs ``c``.

    Parameters
    ----------
    v
        Each buyer's value, by id.
    c
        Each seller's cost, by id.
    """

    v: Mapping[str, float]
    c: Mapping[str, float]


class TypeAssignment(Component):
    """Base of every type assignment."""

    @abstractmethod
    def build(self, network: BipartiteNetwork, rng: np.random.Generator) -> Types:
        """Assign types to the agents of ``network``, drawing any randomness from ``rng``.

        Parameters
        ----------
        network
            The network whose agents get types.
        rng
            The run's ``"types"`` stream; a deterministic assignment ignores it.

        Returns
        -------
        Types
            Every buyer's value and every seller's cost.
        """


type_assignments: Registry[TypeAssignment] = Registry(TypeAssignment)


def _freeze(types: Mapping[str, float]) -> Mapping[str, float]:
    return MappingProxyType(dict(types))


def _thaw(types: Mapping[str, float]) -> dict[str, float]:
    return dict(types)


# A read-only per-agent map in a config, serialized as a plain JSON object.
type TypeMap = Annotated[
    Mapping[str, float],
    AfterValidator(_freeze),
    PlainSerializer(_thaw, return_type=dict[str, float]),
]


@type_assignments.register
class ExplicitTypes(TypeAssignment):
    """Values and costs given agent by agent.

    Parameters
    ----------
    kind
        The component's registered name, ``"explicit"``.
    v
        Each buyer's value, by id; every buyer of the network needs one.
    c
        Each seller's cost, by id; every seller of the network needs one.
    """

    kind: Literal["explicit"] = "explicit"
    v: TypeMap
    c: TypeMap

    @override
    def build(self, network: BipartiteNetwork, rng: np.random.Generator) -> Types:
        return Types(v=self.v, c=self.c)


type Bounds = tuple[float, float]


@type_assignments.register
class UniformTypes(TypeAssignment):
    """Values and costs drawn independently and uniformly within their bounds.

    Continuous draws make Talamàs's genericity assumption hold almost surely (D-T5).
    Buyers' values are drawn first, in network order, then sellers' costs.

    Parameters
    ----------
    kind
        The component's registered name, ``"uniform"``.
    v_range
        The (low, high) bounds of buyers' values.
    c_range
        The (low, high) bounds of sellers' costs.
    """

    kind: Literal["uniform"] = "uniform"
    v_range: Bounds = (0.0, 1.0)
    c_range: Bounds = (0.0, 1.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        for name, (low, high) in (("v_range", self.v_range), ("c_range", self.c_range)):
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"{name} must be finite with low < high, got {(low, high)}")
        return self

    @override
    def build(self, network: BipartiteNetwork, rng: np.random.Generator) -> Types:
        values = rng.uniform(*self.v_range, size=len(network.buyers))
        costs = rng.uniform(*self.c_range, size=len(network.sellers))
        return Types(
            v=dict(zip(network.buyers, values.tolist(), strict=True)),
            c=dict(zip(network.sellers, costs.tolist(), strict=True)),
        )
