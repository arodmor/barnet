"""The k = ∞ benchmark with breakdown costs: the decided selection of an equilibrium.

When a rejected offer costs the approached agent c^app > 0, the surpluses of a pure
profile (each agent i with a target t_i, a neighbor or none) solve (the benchmark's
working note, eq. (1))

    z_i = delta_i [q_i P_i + A_i r_i + (1 - q_i - A_i) z_i],

where A_i = sum of q_l over the agents l whose target is i (the probability that i is
approached), r_j = max(z_j - c^app, 0) is j's cutoff surplus under prices bounded to
[c_s, v_b], and P_i = Sigma(i, t_i) - r_{t_i}, or z_i with no target. Every offer of the
profile is taken as accepted at the receiver's cutoff surplus. An offer to a neighbor j is
*available* to i when r_j <= Sigma(i, j), and is then worth Sigma(i, j) - r_j; no offer is
worth z_i. The proposer's cost enters no surplus: no offer is rejected in an equilibrium.

Equilibria need not be unique (the note, Example 4.1). The selection (decided
2026-12-18) starts from Algorithm A's preferred partners and iterates simultaneous best
responses; a tie keeps the current target, else goes to no offer, else to the first tied
neighbor in id order. It stops at a fixed point, which it checks is an equilibrium, and
raises on a cycle or after :data:`MAX_ROUNDS` rounds: convergence is not proved. It runs
on each connected component of the system separately, since components do not interact.

Only exact systems are solved here (``barnet.talamas.solve_system`` refuses others).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from barnet.talamas.system import CutoffSystem

MAX_ROUNDS = 200
"""The rounds of best responses allowed per component (the reference's bound)."""

type Target = str | None


@dataclass(frozen=True)
class Selection:
    """The selected profile: each agent's target, the surpluses and the rounds taken.

    Parameters
    ----------
    target
        Each agent's target, or ``None`` for no offer.
    z
        Each agent's surplus at the profile.
    rounds
        The rounds of best responses taken, the largest over components; 0 when the
        start is already an equilibrium.
    """

    target: Mapping[str, Target]
    z: Mapping[str, Fraction]
    rounds: int


def cutoff_surplus(system: CutoffSystem[Fraction], z: Mapping[str, Fraction], j: str) -> Fraction:
    """Return r_j = max(z_j - c^app, 0), agent j's cutoff surplus under bounded prices.

    Parameters
    ----------
    system
        The cutoff system.
    z
        The surpluses.
    j
        An agent.

    Returns
    -------
    Fraction
        Her cutoff surplus.
    """
    return max(z[j] - system.approached_cost, system.zero)


def options(
    system: CutoffSystem[Fraction], z: Mapping[str, Fraction], i: str
) -> dict[Target, Fraction]:
    """Return agent i's available options and their worth, in id order (no offer first).

    Parameters
    ----------
    system
        The cutoff system.
    z
        The surpluses.
    i
        An agent.

    Returns
    -------
    dict
        No offer (``None``), worth z_i, then each neighbor j with r_j <= Sigma(i, j),
        worth Sigma(i, j) - r_j.
    """
    worth: dict[Target, Fraction] = {None: z[i]}
    for j in system.neighbors[i]:
        r = cutoff_surplus(system, z, j)
        if r <= system.surplus(i, j):
            worth[j] = system.surplus(i, j) - r
    return worth


def select(system: CutoffSystem[Fraction], start: Mapping[str, Target]) -> Selection:
    """Select an equilibrium by best responses from ``start``, component by component.

    Parameters
    ----------
    system
        An exact cutoff system with a positive approached cost and its agents' q and
        delta, without pinned agents.
    start
        Each agent's starting target: Algorithm A's preferred partner.

    Returns
    -------
    Selection
        The selected profile.

    Raises
    ------
    ValueError
        If a component's best responses cycle or take more than :data:`MAX_ROUNDS`
        rounds, the surpluses of a profile do not settle (see :func:`_surpluses`), or the
        fixed point fails the equilibrium check.
    """
    target: dict[str, Target] = {}
    z: dict[str, Fraction] = {}
    rounds = 0
    for component in _components(system):
        selected = _select_component(system, component, start)
        target.update(selected.target)
        z.update(selected.z)
        rounds = max(rounds, selected.rounds)
    return Selection(
        {i: target[i] for i in system.agents}, {i: z[i] for i in system.agents}, rounds
    )


def _components(system: CutoffSystem[Fraction]) -> list[tuple[str, ...]]:
    """Return the connected components of the system's links, each in the agents' order."""
    seen: set[str] = set()
    order = {agent: k for k, agent in enumerate(system.agents)}
    found: list[tuple[str, ...]] = []
    for agent in system.agents:
        if agent in seen:
            continue
        stack, members = [agent], {agent}
        while stack:
            for j in system.neighbors[stack.pop()]:
                if j not in members:
                    members.add(j)
                    stack.append(j)
        seen |= members
        found.append(tuple(sorted(members, key=order.__getitem__)))
    return found


def _select_component(
    system: CutoffSystem[Fraction], agents: tuple[str, ...], start: Mapping[str, Target]
) -> Selection:
    """Select by best responses within one connected component."""
    target = {i: start[i] for i in agents}
    seen = {tuple(target.values())}
    for rounds in range(MAX_ROUNDS):
        z = _surpluses(system, agents, target)
        best = {i: _best_response(system, z, i, target[i]) for i in agents}
        if best == target:
            _check_equilibrium(system, agents, target, z)
            return Selection(target, z, rounds)
        key = tuple(best.values())
        if key in seen:  # pragma: no cover  reason: no market found (search with the reference)
            raise ValueError(f"best responses cycled in the component of {agents[0]!r}")
        seen.add(key)
        target = best
    raise ValueError(  # pragma: no cover  reason: no market found (search with the reference)
        f"best responses did not settle in {MAX_ROUNDS} rounds in the component of {agents[0]!r}"
    )


def _best_response(
    system: CutoffSystem[Fraction], z: Mapping[str, Fraction], i: str, current: Target
) -> Target:
    worth = options(system, z, i)
    top = max(worth.values())
    if worth.get(current) == top:
        return current
    return next(option for option, value in worth.items() if value == top)


def _approach(
    system: CutoffSystem[Fraction], agents: tuple[str, ...], target: Mapping[str, Target]
) -> dict[str, Fraction]:
    """A_i, the probability that each agent is approached under ``target``."""
    approach = dict.fromkeys(agents, system.zero)
    for ell in agents:
        if (j := target[ell]) is not None:
            approach[j] += system.q[ell]
    return approach


def _surpluses(
    system: CutoffSystem[Fraction], agents: tuple[str, ...], target: Mapping[str, Target]
) -> dict[str, Fraction]:
    """Solve the surplus equations of a pure profile, guessing which r_j are 0.

    The guess starts with no floored agent and becomes the agents with z_j < c^app,
    until it is unchanged, as the reference implementation behind the test fixture does
    (``tests/data/README.md``).

    Raises
    ------
    ValueError
        If the guess has not settled after n + 2 revisions, n the agents of the whole
        system (a known limit, as in the reference).
    """
    floored: frozenset[str] = frozenset()
    for _ in range(len(system.agents) + 2):
        z = _linear_surpluses(system, agents, target, floored)
        guess = frozenset(i for i in agents if z[i] < system.approached_cost)
        if guess == floored:
            return z
        floored = guess
    raise ValueError(  # pragma: no cover  reason: no profile found where it does not settle
        f"the floored agents did not settle in the component of {agents[0]!r}"
    )


def _linear_surpluses(
    system: CutoffSystem[Fraction],
    agents: tuple[str, ...],
    target: Mapping[str, Target],
    floored: frozenset[str],
) -> dict[str, Fraction]:
    """Solve the surplus equations with r_j = 0 for ``floored`` agents, z_j - c^app else.

    Each equation involves only z_i and z of i's target, so
    z_i = intercept_i + slope_i z_{t_i}: a functional graph (each agent points to her
    target), solved along each agent's chain of targets in linear time. The coefficient
    of z_i exceeds q_i >= |coefficient of z_{t_i}| by at least 1/delta_i - 1 > 0, so
    |slope_i| < 1 and every cycle of targets has a unique solution.
    """
    cost, approach = system.approached_cost, _approach(system, agents, target)
    intercept: dict[str, Fraction] = {}
    slope: dict[str, Fraction] = {}
    next_agent: dict[str, str | None] = {}
    for i in agents:
        q, t = system.q[i], target[i]
        diagonal = 1 / system.delta[i] - (1 - q - approach[i])
        rhs = system.zero
        next_agent[i] = None
        coupling = system.zero
        if t is None:
            diagonal -= q
        else:
            rhs += q * system.surplus(i, t)
            if t not in floored:
                rhs += q * cost
                coupling = q
                next_agent[i] = t
        if approach[i] and i not in floored:
            diagonal -= approach[i]
            rhs -= approach[i] * cost
        intercept[i], slope[i] = rhs / diagonal, -coupling / diagonal
    z: dict[str, Fraction] = {}
    for first in agents:
        path: list[str] = []
        position: dict[str, int] = {}
        i: str | None = first
        while i is not None and i not in z:
            if i in position:
                cycle = path[position[i] :]
                constant, gain = system.zero, system.zero + 1
                for j in reversed(cycle):
                    constant, gain = intercept[j] + slope[j] * constant, slope[j] * gain
                z[cycle[0]] = constant / (1 - gain)
                break
            position[i] = len(path)
            path.append(i)
            i = next_agent[i]
        for j in reversed(path):
            if j not in z:
                successor = next_agent[j]
                z[j] = intercept[j]
                if successor is not None:
                    z[j] += slope[j] * z[successor]
    return z


def _check_equilibrium(
    system: CutoffSystem[Fraction],
    agents: tuple[str, ...],
    target: Mapping[str, Target],
    z: Mapping[str, Fraction],
) -> None:
    """Check the surplus equations and best responses directly at the fixed point.

    It shares :func:`options` and :func:`cutoff_surplus` with the selection, not the
    linear solve, which it checks.
    """
    approach = _approach(system, agents, target)
    for i in agents:
        worth, q = options(system, z, i), system.q[i]
        best = max(worth.values())
        payoff = worth.get(target[i])
        right = None
        if payoff == best:
            r = cutoff_surplus(system, z, i)
            right = system.delta[i] * (q * best + approach[i] * r + (1 - q - approach[i]) * z[i])
        if right != z[i]:  # pragma: no cover  reason: holds at every settled fixed point
            raise ValueError(f"the selected profile is not an equilibrium at {i!r}")
