"""Cutoff systems: what the Talamàs solver solves.

A cutoff system holds the agents, with their sides and types, the buyer-seller links
among them, each agent's weight chi (and 1 - chi), and optionally **pinned** agents whose
surplus z is fixed rather than solved. The solver finds the surpluses

    z_i = chi_i * max(0, max_{j linked to i} (t_b - t_s - z_j))   for every free agent i,

(``design/04 §2.3``). A market gives one system (:func:`market_system`); an agent's local
model gives another, with the market's true chi (``design/03 §1.4``, D-S4).
"""

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal, overload

from barnet.exact import Arithmetic, exact_q, simplest_fraction
from barnet.market import BuyerSellerMarket, Link, Side

# omega and chi may each carry rounding of a few ulps; their sum must be 1 to within this.
_OMEGA_SLACK = 4 * sys.float_info.epsilon

# The approached cost's default, typed Any because it serves both arithmetics:
# ``CutoffSystem.__post_init__`` stores it as zero in the system's arithmetic.
_NO_COST: Any = 0


@dataclass(frozen=True)
class CutoffSystem[N: (float, Fraction)]:
    """A system of cutoff equations, in floats or fractions.

    ``links`` are (buyer, seller) pairs. ``omega`` is 1 - chi, given separately so that
    it keeps its digits when chi is close to 1 (``market_system`` computes it from delta
    and q). ``pinned`` maps agents to fixed surpluses. Agents are ordered as in ``sides``.

    Parameters
    ----------
    sides
        Each agent's side, in the agents' order.
    types
        Each agent's type: a buyer's value or a seller's cost.
    links
        The (buyer, seller) pairs that can trade.
    chi
        Each agent's effective discount factor, in (0, 1).
    omega
        Each agent's 1 - chi, given separately so that it keeps its digits when chi is
        close to 1.
    pinned
        Fixed surpluses for some agents.
    approached_cost
        The approached cost c^app, what an agent pays for rejecting an offer (the market's
        ``approached_cost``); 0 by default, then stored as zero in the system's
        arithmetic. A local model carries its market's.
    q
        Each agent's proposer probability. Required for every agent when the approached
        cost is positive: how often others approach an agent depends on their q, which
        chi does not determine. A local model keeps the market's true q, so they may sum
        to less than 1.
    delta
        Each agent's discount factor; required with ``q``.

    Raises
    ------
    ValueError
        If the system has no agent; an agent lacks a type, chi or omega; an entry names
        an unknown agent; a chi is outside (0, 1) or an omega is not 1 - chi; a type or
        pinned surplus is not finite; the approached cost is negative or not finite; the
        approached cost is positive and an agent lacks q or delta; a q or delta names
        an unknown agent, is out of range, or does not give the agent's chi; or a link
        is repeated or does not join a buyer and a seller.
    """

    sides: Mapping[str, Side]
    types: Mapping[str, N]
    links: tuple[Link, ...]
    chi: Mapping[str, N]
    omega: Mapping[str, N]
    pinned: Mapping[str, N] = field(default_factory=lambda: MappingProxyType({}))
    approached_cost: N = _NO_COST
    q: Mapping[str, N] = field(default_factory=lambda: MappingProxyType({}))
    delta: Mapping[str, N] = field(default_factory=lambda: MappingProxyType({}))
    neighbors: Mapping[str, tuple[str, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the system, freeze its mappings and index the neighbors."""
        if not self.sides:
            raise ValueError("a cutoff system needs at least one agent")
        self._check_entries()
        self._check_numbers()
        if not (math.isfinite(self.approached_cost) and self.approached_cost >= 0):
            raise ValueError(
                f"the approached cost must be finite and at least 0, got {self.approached_cost}"
            )
        object.__setattr__(self, "approached_cost", self.zero + self.approached_cost)
        self._check_q_and_delta()
        neighbors = self._index_links()
        for name in ("sides", "types", "chi", "omega", "pinned", "q", "delta"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "neighbors", MappingProxyType(neighbors))

    def _check_entries(self) -> None:
        required = (("type", self.types), ("chi", self.chi), ("omega", self.omega))
        for name, mapping in required:
            for agent in self.sides:
                if agent not in mapping:
                    raise ValueError(f"no {name} for {agent!r}")
        for name, mapping in (*required, ("pinned surplus", self.pinned)):
            for agent in mapping:
                if agent not in self.sides:
                    raise ValueError(f"{name} for an unknown agent: {agent!r}")

    def _check_numbers(self) -> None:
        for name, mapping in (("type", self.types), ("pinned surplus", self.pinned)):
            for agent, value in mapping.items():
                if not math.isfinite(value):
                    raise ValueError(f"{name} of {agent!r} must be finite, got {value}")
        for agent, weight in self.chi.items():
            if not 0 < weight < 1:
                raise ValueError(f"chi of {agent!r} must be in (0, 1), got {weight}")
            omega = self.omega[agent]
            residual = omega + weight - 1
            exact = isinstance(residual, Fraction)
            if (exact and residual != 0) or (not exact and abs(residual) > _OMEGA_SLACK):
                raise ValueError(f"omega of {agent!r} must be 1 - chi, got {omega}, chi {weight}")

    def _check_q_and_delta(self) -> None:
        for name, mapping in (("q", self.q), ("delta", self.delta)):
            for agent in mapping:
                if agent not in self.sides:
                    raise ValueError(f"{name} for an unknown agent: {agent!r}")
        if self.approached_cost > 0:
            missing = [i for i in self.sides if i not in self.q or i not in self.delta]
            if missing:
                raise ValueError(
                    "a positive approached cost needs every agent's q and delta; missing "
                    f"for {missing}"
                )
        for agent in self.q.keys() & self.delta.keys():
            q, delta = self.q[agent], self.delta[agent]
            if not (0 < q <= 1 and 0 < delta < 1):
                raise ValueError(
                    f"q and delta of {agent!r} must be in (0, 1], (0, 1): {q}, {delta}"
                )
            chi = delta * q / (1 - delta + delta * q)
            residual = chi - self.chi[agent]
            exact = isinstance(residual, Fraction)
            if (exact and residual != 0) or (not exact and abs(residual) > _OMEGA_SLACK):
                raise ValueError(
                    f"chi of {agent!r} is not delta q / (1 - delta + delta q) for its q and "
                    f"delta: {self.chi[agent]} against {chi}"
                )

    def _index_links(self) -> dict[str, tuple[str, ...]]:
        neighbors: dict[str, list[str]] = {agent: [] for agent in self.sides}
        for buyer, seller in self.links:
            if self.sides.get(buyer) != "buyer" or self.sides.get(seller) != "seller":
                raise ValueError(f"a link joins a buyer and a seller, got {(buyer, seller)!r}")
            if seller in neighbors[buyer]:
                raise ValueError(f"link {(buyer, seller)!r} is repeated")
            neighbors[buyer].append(seller)
            neighbors[seller].append(buyer)
        return {agent: tuple(sorted(ns)) for agent, ns in neighbors.items()}

    @property
    def agents(self) -> tuple[str, ...]:
        """The agents, in the order of ``sides``."""
        return tuple(self.sides)

    @property
    def zero(self) -> N:
        """Zero in the system's arithmetic."""
        return next(iter(self.chi.values())) * 0

    @property
    def exact(self) -> bool:
        """Whether the system's numbers are fractions."""
        return isinstance(self.zero, Fraction)

    def surplus(self, i: str, j: str) -> N:
        """Return the surplus t_b - t_s of a buyer and a seller, in either order.

        Parameters
        ----------
        i
            A buyer or a seller.
        j
            An agent of the other side.

        Returns
        -------
        N
            The buyer's type minus the seller's.
        """
        buyer, seller = (i, j) if self.sides[i] == "buyer" else (j, i)
        return self.types[buyer] - self.types[seller]


def _weights[N: (float, Fraction)](
    delta: Mapping[str, N], q: Mapping[str, N]
) -> tuple[dict[str, N], dict[str, N]]:
    """Chi and omega = 1 - chi from delta and q, omega without cancellation.

    1 - delta is exact for delta >= 1/2 (Sterbenz), so omega keeps its digits near
    delta = 1.
    """
    chi = {i: delta[i] * q[i] / (1 - delta[i] + delta[i] * q[i]) for i in delta}
    omega = {i: (1 - delta[i]) / (1 - delta[i] + delta[i] * q[i]) for i in delta}
    return chi, omega


@overload
def market_system(
    market: BuyerSellerMarket, arithmetic: Literal["float"] = "float"
) -> CutoffSystem[float]: ...
@overload
def market_system(
    market: BuyerSellerMarket, arithmetic: Literal["exact"]
) -> CutoffSystem[Fraction]: ...
def market_system(
    market: BuyerSellerMarket, arithmetic: Arithmetic = "float"
) -> CutoffSystem[float] | CutoffSystem[Fraction]:
    """Return the cutoff system of ``market``.

    chi_i = delta_i q_i / (1 - delta_i + delta_i q_i), with 1 - chi_i computed without
    cancellation; the approached cost, q and delta are the market's. In exact mode every
    input is read as the simplest fraction that rounds to it (``barnet.exact``), q
    through :func:`~barnet.exact.exact_q`.

    Parameters
    ----------
    market
        The market.
    arithmetic
        ``"float"`` or ``"exact"`` (fractions).

    Returns
    -------
    CutoffSystem
        The market's cutoff system, in that arithmetic.
    """
    sides: dict[str, Side] = {i: market.side(i) for i in market.agents}
    if arithmetic == "exact":
        types = {i: simplest_fraction(market.type_of(i)) for i in market.agents}
        delta = {i: simplest_fraction(market.delta[i]) for i in market.agents}
        q = exact_q(market)
        chi, omega = _weights(delta, q)
        cost = simplest_fraction(market.approached_cost)
        return CutoffSystem(
            sides, types, market.links, chi, omega, approached_cost=cost, q=q, delta=delta
        )
    delta_f, q_f = dict(market.delta), dict(market.q)
    chi_f, omega_f = _weights(delta_f, q_f)
    types_f = {i: market.type_of(i) for i in market.agents}
    return CutoffSystem(
        sides,
        types_f,
        market.links,
        chi_f,
        omega_f,
        approached_cost=market.approached_cost,
        q=q_f,
        delta=delta_f,
    )
