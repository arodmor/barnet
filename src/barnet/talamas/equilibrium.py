"""Finite-δ equilibrium of Talamàs (2019): cutoff prices and preferred partners.

Every agent has a unique cutoff price rho (Prop. 2.1). An agent proposes to her preferred
partner, the neighbor with the best cutoff (lowest for a buyer, highest for a seller),
at that neighbor's cutoff, if it leaves her a gain; otherwise she is a dummy. The
cutoffs solve the surplus form of the cutoff equations (``design/04 §2.3``)

    z_i = chi_i * max(0, max_{j in N(i)} (Sigma(i, j) - z_j)),
    chi_i = delta_i q_i / (1 - delta_i + delta_i q_i),

with rho_b = v_b - z_b for a buyer and rho_s = c_s + z_s for a seller. The surplus form
uses only role-free market queries (decision D-E6). For a common delta and uniform q,
chi_i is Talamàs's alpha (Prop. 2.2).

Algorithm A runs in floating point or, in exact mode, in fractions (``barnet.exact``):
its steps are rational, so exact mode gives exact cutoffs and exact ties.

With a positive breakdown cost c^app on the approached agent, the equilibrium is the one
chosen by the selection of :mod:`barnet.talamas.breakdown`, in exact mode only.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, cast, overload

from barnet.exact import Arithmetic
from barnet.market import BuyerSellerMarket, Link
from barnet.talamas import breakdown
from barnet.talamas._precision import VALUE_ITERATION_TOLERANCE, Precision, type_scale
from barnet.talamas.system import CutoffSystem, market_system

type Method = Literal["algorithm_a", "value_iteration"]


@dataclass(frozen=True)
class Proposal[N: (float, Fraction)]:
    """An agent's equilibrium offer: to ``receiver``, at the receiver's cutoff ``price``.

    Parameters
    ----------
    receiver
        The agent receiving the offer.
    price
        The receiver's cutoff.
    """

    receiver: str
    price: N


@dataclass(frozen=True)
class NearTie:
    """An agent whose choice of preferred partner was close (D-T5).

    ``options`` are the options whose gains are within the report margin (1e-9 of the
    market's type scale; 0 in exact mode) of the best, in id order with ``None`` (not
    trading) first. The preferred partner is still the best option; agent ids decide
    only among options indistinguishable at the solver's resolution
    (``barnet.talamas._precision``). With a positive approached cost, ``options``
    are instead the available options worth exactly as much as the selected target at
    the selected profile, the target among them.

    Parameters
    ----------
    agent
        The agent.
    options
        Her options within the report margin, as described above.
    """

    agent: str
    options: tuple[str | None, ...]


@dataclass(frozen=True)
class Equilibrium[N: (float, Fraction)]:
    """The finite-δ equilibrium of a buyer-seller market (Talamàs 2019, §2).

    Numbers are floats, or fractions in exact mode. With a positive approached cost it is
    the selected equilibrium (:mod:`barnet.talamas.breakdown`), in fractions.

    Parameters
    ----------
    rho
        Each agent's equilibrium cutoff price: the price at which she accepts an offer,
        v - r for a buyer and c + r for a seller, with r her cutoff surplus,
        max(z - c^app, 0); r = z without costs.
    z
        Each agent's equilibrium surplus.
    chi
        Each agent's effective discount factor. With a positive approached cost it does
        not determine the surpluses, which depend on q and delta separately.
    pp
        Each agent's preferred partner (with costs, her selected target), or ``None`` for
        a dummy (no profitable partner).
    proposals
        The offers of the non-dummy agents.
    mutual_pairs
        The (buyer, seller) pairs who prefer each other.
    components
        The connected components of the preferred-partner network, leaving out agents
        with no link in it (each sorted, in order of their first agent).
    ties
        The close choices of preferred partner.
    rounds
        The rounds of best responses the selection took at the given costs, the largest
        over components; 0 without costs (Algorithm A).
    """

    rho: Mapping[str, N]
    z: Mapping[str, N]
    chi: Mapping[str, N]
    pp: Mapping[str, str | None]
    proposals: Mapping[str, Proposal[N]]
    mutual_pairs: tuple[Link, ...]
    components: tuple[tuple[str, ...], ...]
    ties: tuple[NearTie, ...]
    rounds: int = 0

    @property
    def dummies(self) -> tuple[str, ...]:
        """The agents without a profitable partner, who never trade."""
        return tuple(agent for agent, partner in self.pp.items() if partner is None)


@overload
def solve(
    market: BuyerSellerMarket,
    method: Method = "algorithm_a",
    arithmetic: Literal["float"] = "float",
) -> Equilibrium[float]: ...
@overload
def solve(
    market: BuyerSellerMarket, method: Method = "algorithm_a", *, arithmetic: Literal["exact"]
) -> Equilibrium[Fraction]: ...
def solve(
    market: BuyerSellerMarket, method: Method = "algorithm_a", arithmetic: Arithmetic = "float"
) -> Equilibrium[float] | Equilibrium[Fraction]:
    """Compute the equilibrium of ``market`` at its discount factors.

    Parameters
    ----------
    market
        The market; heterogeneous discount factors and proposer probabilities are allowed.
    method
        ``"algorithm_a"`` (default): Algorithm A, exact up to rounding, at most n steps.
        ``"value_iteration"``: iterate the cutoff equations until every surplus, and
        hence every cutoff, is within 1e-12 of the market's type scale; an independent
        check of Algorithm A.
    arithmetic
        ``"float"`` (default), or ``"exact"``: Algorithm A in fractions, reading every
        input as the simplest fraction that rounds to it (``barnet.exact``). Only exact
        ties are then broken by agent id and reported.

    Returns
    -------
    Equilibrium
        The equilibrium, in the chosen arithmetic.

    Raises
    ------
    ValueError
        If value iteration would need more than ``MAX_SWEEPS`` sweeps, as it does for
        discount factors very close to 1, or is asked for in exact mode.

    Examples
    --------
    >>> from barnet import talamas_w
    >>> from barnet.talamas import solve
    >>> equilibrium = solve(talamas_w(delta=0.95).build(run_seed=0))
    >>> equilibrium.pp["b3"]
    's2'
    >>> round(equilibrium.rho["s1"], 3)
    44.186
    """
    if arithmetic == "exact":
        return solve_system(market_system(market, "exact"), method)
    return solve_system(market_system(market), method)


MAX_SWEEPS = 1_000_000


def solve_system[N: (float, Fraction)](
    system: CutoffSystem[N], method: Method = "algorithm_a"
) -> Equilibrium[N]:
    """Solve a cutoff system (``barnet.talamas.system``).

    The arithmetic is the system's: fractions give exact cutoffs and exact ties, floats
    the tie policy of ``design/04 §4`` at the system's type scale. Pinned agents keep
    their surplus and choose no partner. With a positive approached cost the system must
    be exact, and the selection of :mod:`barnet.talamas.breakdown` starts from Algorithm
    A's preferred partners.

    Parameters
    ----------
    system
        The cutoff system.
    method
        ``"algorithm_a"`` or ``"value_iteration"``, as in :func:`solve`.

    Returns
    -------
    Equilibrium
        The equilibrium, in the system's arithmetic.

    Raises
    ------
    ValueError
        If value iteration is asked for on an exact system, or would need more than
        ``MAX_SWEEPS`` sweeps; or if the system has a positive approached cost and is in
        floats, has pinned agents, or asks for value iteration; or if the selection
        fails (:func:`barnet.talamas.breakdown.select`).
    """
    if system.approached_cost > 0:
        return _with_costs(system, method)
    if system.exact:
        if method == "value_iteration":
            raise ValueError("value iteration has no exact mode; use method='algorithm_a'")
        return _equilibrium(system, _algorithm_a(system), Precision.exact())
    scale = type_scale(system.types.values())
    if method == "algorithm_a":
        z = _algorithm_a(system)
    else:
        z = _value_iteration(system, VALUE_ITERATION_TOLERANCE * scale)
    return _equilibrium(system, z, Precision.for_scale(scale))


def _with_costs[N: (float, Fraction)](system: CutoffSystem[N], method: Method) -> Equilibrium[N]:
    """Return the selected equilibrium of a system with a positive approached cost."""
    if not system.exact:
        raise ValueError("breakdown costs need exact arithmetic; the system is in floats")
    if system.pinned:
        raise ValueError(
            "breakdown costs with pinned agents are not supported: the selection has no "
            f"treatment of fixed surpluses (pinned: {sorted(system.pinned)})"
        )
    if method != "algorithm_a":
        raise ValueError("value iteration has no breakdown-cost mode; use method='algorithm_a'")
    exact = cast("CutoffSystem[Fraction]", system)
    start = _equilibrium(exact, _algorithm_a(exact), Precision.exact()).pp
    selected = breakdown.select(exact, start)
    return cast("Equilibrium[N]", _selected_equilibrium(exact, selected))


def _selected_equilibrium(
    system: CutoffSystem[Fraction], selected: breakdown.Selection
) -> Equilibrium[Fraction]:
    z, pp = selected.z, selected.target
    rho: dict[str, Fraction] = {}
    for i in system.agents:
        r = breakdown.cutoff_surplus(system, z, i)
        rho[i] = system.types[i] - r if system.sides[i] == "buyer" else system.types[i] + r
    ties: list[NearTie] = []
    for i in system.agents:
        worth = breakdown.options(system, z, i)
        top = max(worth.values())
        near = tuple(option for option, value in worth.items() if value == top)
        if len(near) > 1:
            ties.append(NearTie(i, near))
    return _assemble(system, rho, z, pp, ties, selected.rounds)


def _update[N: (float, Fraction)](system: CutoffSystem[N], z: Mapping[str, N]) -> dict[str, N]:
    updated = dict(system.pinned)
    for i in system.agents:
        if i not in system.pinned:
            gains = [system.surplus(i, j) - z[j] for j in system.neighbors[i]]
            updated[i] = system.chi[i] * max([system.zero, *gains])
    return updated


def _value_iteration[N: (float, Fraction)](system: CutoffSystem[N], tol: float) -> dict[str, N]:
    # The update is a sup-norm contraction with modulus chi_max over the free agents
    # (design/04 §2.3). Starting from z0 (pinned values, else 0), after k updates the error
    # is at most chi_max**k / (1 - chi_max) times the first update's size (Banach), which
    # fixes the number of updates in advance.
    start = {i: system.pinned.get(i, system.zero) for i in system.agents}
    free = [i for i in system.agents if i not in system.pinned]
    if not free:
        return start
    chi_max = max(system.chi[i] for i in free)
    z = _update(system, start)
    first = max(abs(z[i] - start[i]) for i in free)
    if first == 0:
        return z
    sweeps = max(1, math.ceil(math.log(tol * (1 - chi_max) / first) / math.log(chi_max)))
    if sweeps > MAX_SWEEPS:
        raise ValueError(
            f"value iteration would need {sweeps} sweeps (more than {MAX_SWEEPS}) at "
            f"chi_max = {chi_max}; use method='algorithm_a'"
        )
    for _ in range(sweeps - 1):
        z = _update(system, z)
    return z


def _algorithm_a[N: (float, Fraction)](system: CutoffSystem[N]) -> dict[str, N]:
    """Algorithm A (Talamàs 2017, dissertation Def. 2.3.4), for buyer-seller pairs.

    Each step gives every free agent her best "wage" among staying alone (0), a pair with
    a free neighbor j (her share of a bilateral Rubinstein deal,
    chi_i (1 - chi_j) / (1 - chi_i chi_j) Sigma(i, j)) and a pair with a tied neighbor
    j (chi_i (Sigma(i, j) - z_j)). A coalition is perfect if it is a best choice of all
    its free members; members of perfect coalitions are tied at their best wage. Each
    step ties at least one agent (Prop. 2.3.2), and the tied wages are the surpluses z
    (Prop. 2.3.3).

    The free-pair share uses omega = 1 - chi as the system gives it (from delta and q for
    a market): near delta = 1, subtracting chi from 1 would lose most of omega's digits,
    and with them the small margins that decide preferred partners.

    Pinned agents start tied at their pinned surplus. Talamàs's propositions cover
    systems without them; with them, agreement with value iteration is checked
    numerically (``tests/test_cutoff_systems.py``).
    """
    chi, omega, zero = system.chi, system.omega, system.zero
    free = {i for i in system.agents if i not in system.pinned}
    z: dict[str, N] = dict(system.pinned)
    while free:
        best: dict[str, N] = {}
        choices: dict[str, set[str | None]] = {}
        for i in free:
            wages: dict[str | None, N] = {None: zero}
            for j in system.neighbors[i]:
                surplus = system.surplus(i, j)
                if j in free:
                    pair = omega[i] + omega[j] - omega[i] * omega[j]  # 1 - chi_i chi_j
                    wages[j] = chi[i] * omega[j] / pair * surplus
                else:
                    wages[j] = chi[i] * (surplus - z[j])
            best[i] = max(wages.values())
            choices[i] = {option for option, wage in wages.items() if wage == best[i]}
        tied = {
            i
            for i in free
            if any(j is None or j not in free or i in choices[j] for j in choices[i])
        }
        if not tied:  # pragma: no cover  reason: unreachable by Prop. 2.3.2
            raise RuntimeError("Algorithm A tied no agent, contradicting Prop. 2.3.2")
        z.update({i: best[i] for i in tied})
        free -= tied
    return z


def _equilibrium[N: (float, Fraction)](
    system: CutoffSystem[N], z: Mapping[str, N], precision: Precision
) -> Equilibrium[N]:
    # Every choice is made here, from z alone, so both methods decide alike whenever
    # their surpluses agree to the resolution.
    types, sides, zero = system.types, system.sides, system.zero
    rho = {i: types[i] - z[i] if sides[i] == "buyer" else types[i] + z[i] for i in system.agents}
    pp: dict[str, str | None] = {}
    ties: list[NearTie] = []
    for i in system.agents:
        if i in system.pinned:
            pp[i] = None
            continue
        gains: dict[str | None, N] = {None: zero}
        gains.update({j: system.surplus(i, j) - z[j] for j in system.neighbors[i]})
        pp[i], near = precision.best(gains)
        if len(near) > 1:
            ties.append(NearTie(i, near))
    return _assemble(system, rho, z, pp, ties)


def _assemble[N: (float, Fraction)](
    system: CutoffSystem[N],
    rho: Mapping[str, N],
    z: Mapping[str, N],
    pp: Mapping[str, str | None],
    ties: list[NearTie],
    rounds: int = 0,
) -> Equilibrium[N]:
    # The fields that follow from the cutoffs and the targets alike in both solves.
    buyers = [i for i in system.agents if system.sides[i] == "buyer"]
    return Equilibrium(
        rho=dict(rho),
        z=dict(z),
        chi=dict(system.chi),
        pp=dict(pp),
        proposals={i: Proposal(j, rho[j]) for i, j in pp.items() if j is not None},
        mutual_pairs=tuple((b, s) for b in buyers if (s := pp[b]) is not None and pp[s] == b),
        components=_components(pp),
        ties=tuple(ties),
        rounds=rounds,
    )


def _components(pp: Mapping[str, str | None]) -> tuple[tuple[str, ...], ...]:
    # Union-find over the links i - pp(i). A receiver is normally not a dummy (her gain
    # from the proposer is positive), but at the resolution she can be, so receivers
    # get a root of their own.
    links = [(i, j) for i, j in pp.items() if j is not None]
    root = {agent: agent for link in links for agent in link}

    def find(i: str) -> str:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i, j in links:
        root[find(i)] = find(j)
    groups: dict[str, list[str]] = {}
    for i in root:
        groups.setdefault(find(i), []).append(i)
    return tuple(sorted(tuple(sorted(group)) for group in groups.values()))
