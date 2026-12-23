"""The fully rational benchmark of Talamàs (2019), ``design/04``.

Talamàs, E. (2019), "Price Dispersion in Stationary Networked Markets", Games and Economic
Behavior 115, 247-264.
"""

from barnet.talamas.equilibrium import (
    Equilibrium,
    Method,
    NearTie,
    Proposal,
    solve,
    solve_system,
)
from barnet.talamas.limit import LimitDecomposition, LimitSide, LimitTie, Submarket, solve_limit
from barnet.talamas.system import CutoffSystem, market_system

__all__ = [
    "CutoffSystem",
    "Equilibrium",
    "LimitDecomposition",
    "LimitSide",
    "LimitTie",
    "Method",
    "NearTie",
    "Proposal",
    "Submarket",
    "market_system",
    "solve",
    "solve_limit",
    "solve_system",
]
