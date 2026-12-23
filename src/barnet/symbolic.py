"""Symbolic mode: an evaluation as closed forms, valid on a region (``design/05 §3.4``).

At the configured point, each cutoff system's solution has a **structure**: every free
agent's chosen option (her preferred partner, or none). On a fixed structure the cutoff
equations are linear,

    z_i = alpha (t_b - t_s - z_j)  for the partner j she chose,   z_i = 0  for none,

with a unique solution because alpha < 1 makes them a contraction. Solving them with the
types and alpha as symbols gives closed forms. They are the true equilibrium wherever the
structure stays optimal: the **region**, the inequalities under which every chosen option
is still at least as good as every other (and acceptances stay as they were). Inside it,
the linear solution satisfies the max-equations, so it is the unique fixed point.

The symbols are each buyer's value ``v_<id>``, each seller's cost ``c_<id>``, and
``alpha`` (Talamàs's chi for a common delta and q = 1/n). Masses are exact numbers, since
q = 1/n is known.

Cost: one exact solve and one symbolic solve per cutoff system (one for fully rational
agents, one per agent for depth-k agents). Each cutoff is a rational function of alpha,
linear in the types, with a degree in alpha that grows with the length of the chain of
choices behind it; expressions and regions therefore grow with the market and the depth.
Meant for small markets; nothing is limited.

At a tie the solver picks by tie order (not trading first, then ids; ``design/04 §4``).
The region follows it: beating an option earlier in that order is a strict inequality,
so the region holds exactly the points where the solver makes the same choices. The
conditions met with equality at the point are its ties (:attr:`SymbolicEvaluation.tight`).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from sympy import Expr, Rational, Symbol, cancel

from barnet.agents import FullyRational, LocalTalamas, Population
from barnet.market import BuyerSellerMarket, Side
from barnet.run_config import RunConfig
from barnet.talamas import CutoffSystem, NearTie, market_system, solve_system

__all__ = [
    "ALPHA",
    "DELTA",
    "Condition",
    "N",
    "SymbolicAtom",
    "SymbolicEvaluation",
    "SymbolicOffer",
    "SymbolicSystem",
    "in_delta_n",
    "solve_symbolically",
    "symbolic_evaluate",
    "symbolic_evaluate_market",
    "type_symbol",
]

ALPHA = Symbol("alpha", positive=True)
DELTA = Symbol("delta", positive=True)
N = Symbol("n", positive=True)


def type_symbol(agent: str, side: Side) -> Symbol:
    """Return the symbol of ``agent``'s type: ``v_<id>`` for a buyer, ``c_<id>`` for a seller.

    Parameters
    ----------
    agent
        The agent's id.
    side
        ``"buyer"`` or ``"seller"``.

    Returns
    -------
    sympy.Symbol
        The symbol of her type.
    """
    return Symbol(f"{'v' if side == 'buyer' else 'c'}_{agent}", real=True)


def in_delta_n(expression: Expr) -> Expr:
    """Return ``expression`` with alpha = delta / (delta + (1 - delta) n).

    Parameters
    ----------
    expression
        An expression in alpha.

    Returns
    -------
    sympy.Expr
        The expression in delta and n.
    """
    return cancel(expression.subs({ALPHA: DELTA / (DELTA + (1 - DELTA) * N)}))


def _rational(x: Fraction) -> Rational:
    return Rational(x.numerator, x.denominator)


def _value(expression: Expr, values: Mapping[Symbol, Fraction]) -> Fraction:
    result = cancel(expression.subs({s: _rational(x) for s, x in values.items()}))
    if not isinstance(result, Rational):
        raise ValueError(f"{expression} is not a number at the given point: {result}")
    return Fraction(result.p, result.q)


@dataclass(frozen=True)
class Condition:
    """One inequality of a region: ``expression >= 0``, or ``> 0`` if ``strict``.

    Parameters
    ----------
    expression
        The expression that the region keeps nonnegative (or positive).
    strict
        Whether the inequality is strict.
    reason
        Which choice it keeps, for example "b1 prefers s1 to s2".
    """

    expression: Expr
    strict: bool
    reason: str

    def holds_at(self, values: Mapping[Symbol, Fraction]) -> bool:
        """Return whether the inequality holds at ``values`` (every symbol given).

        Parameters
        ----------
        values
            A value for every symbol of the expression.

        Returns
        -------
        bool
            Whether the inequality holds there.
        """
        value = _value(self.expression, values)
        return value > 0 if self.strict else value >= 0


@dataclass(frozen=True)
class SymbolicSystem:
    """A cutoff system's solution on its structure: cutoffs and the conditions keeping it.

    Parameters
    ----------
    rho
        Each node's cutoff, as an expression.
    pp
        Each node's preferred partner, or ``None``.
    conditions
        The inequalities that keep this solution.
    ties
        The exact ties at the configured point.
    """

    rho: Mapping[str, Expr]
    pp: Mapping[str, str | None]
    conditions: tuple[Condition, ...]
    ties: tuple[NearTie, ...]


def solve_symbolically(
    system: CutoffSystem[Fraction], symbols: Mapping[str, Symbol | Rational]
) -> SymbolicSystem:
    """Solve an exact cutoff system on its structure, with ``symbols`` as node types.

    A node's type may be a symbol or a number (a boundary rule's stand-in). Every chi
    must be the same (it becomes alpha); pinned surpluses stay numbers.

    Parameters
    ----------
    system
        An exact cutoff system.
    symbols
        Each node's type, as a symbol or a number.

    Returns
    -------
    SymbolicSystem
        The cutoffs as closed forms, and the region where they hold.

    Raises
    ------
    ValueError
        If the agents' chi differ.
    """
    if len(set(system.chi.values())) > 1:
        raise ValueError("symbolic mode needs one chi for every agent (it becomes alpha)")
    solved = solve_system(system)
    pp = solved.pp
    types: dict[str, Expr] = dict(symbols)

    def surplus(i: str, j: str) -> Expr:
        buyer, seller = (i, j) if system.sides[i] == "buyer" else (j, i)
        return types[buyer] - types[seller]

    z = _surpluses(system, pp, surplus)
    rho = {
        i: cancel(types[i] - z[i] if system.sides[i] == "buyer" else types[i] + z[i])
        for i in system.agents
    }
    conditions: list[Condition] = []
    for i in system.agents:
        if i in system.pinned:
            continue
        options: dict[str | None, Expr] = {None: Rational(0)}
        options.update({j: surplus(i, j) - z[j] for j in system.neighbors[i]})
        chosen = pp[i]
        for other, gain in options.items():
            if other == chosen:
                continue
            # At a tie the solver takes the option first in tie order (not trading, then
            # ids; design/04 §4), so beating an earlier option needs a strict margin.
            strict = _tie_rank(other) < _tie_rank(chosen)
            reason = f"{i} prefers {chosen or 'not trading'} to {other or 'not trading'}"
            conditions.append(Condition(cancel(options[chosen] - gain), strict, reason))
    kept = tuple(c for c in conditions if c.strict or c.expression != 0)
    return SymbolicSystem(rho, pp, kept, solved.ties)


def _tie_rank(option: str | None) -> tuple[bool, str]:
    """Return the solver's tie rank: not trading first, then agent (or node) ids."""
    return (option is not None, option or "")


def _choice(pp: Mapping[str, str | None], i: str) -> str:
    j = pp[i]
    if j is None:  # pragma: no cover  reason: agents without a choice are solved first
        raise AssertionError(f"{i} has no choice")
    return j


def _surpluses(
    system: CutoffSystem[Fraction],
    pp: Mapping[str, str | None],
    surplus: Callable[[str, str], Expr],
) -> dict[str, Expr]:
    """Solve z on the structure ``pp``.

    Pinned agents and agents without a choice are solved first. Following choices from
    any other agent ends either at a solved agent or in a loop (a mutual pair, in
    Talamas's equilibria). A loop is solved by walking once round it, writing
    z_c0 = A + B z_c0; everyone else by back-substitution, partner first.
    """
    z: dict[str, Expr] = {i: _rational(x) for i, x in system.pinned.items()}
    for i in system.agents:
        if i not in z and pp[i] is None:
            z[i] = Rational(0)
    for start in system.agents:
        path: list[str] = []
        node = start
        while node not in z and node not in path:
            path.append(node)
            node = _choice(pp, node)
        if node in path:
            entry = path.index(node)
            loop = path[entry:]
            constant: Expr = Rational(0)
            slope: Expr = Rational(1)
            for t, i in enumerate(loop):
                constant = constant + slope * ALPHA * surplus(i, loop[(t + 1) % len(loop)])
                slope = slope * -ALPHA
            z[loop[0]] = cancel(constant / (1 - slope))
            order = [*reversed(loop[1:]), *reversed(path[:entry])]
        else:
            order = list(reversed(path))
        for i in order:
            j = _choice(pp, i)
            z[i] = cancel(ALPHA * (surplus(i, j) - z[j]))
    return z


@dataclass(frozen=True)
class SymbolicOffer:
    """A proposer's offer: to ``receiver`` at ``price`` (an expression), and its answer.

    Parameters
    ----------
    receiver
        The agent receiving the offer.
    price
        The price, as an expression.
    accepted
        Whether the receiver accepts it.
    """

    receiver: str
    price: Expr
    accepted: bool


@dataclass(frozen=True)
class SymbolicAtom:
    """An accepted offer's price and its weight among trades (one atom per proposer).

    Parameters
    ----------
    price
        The price, as an expression.
    weight
        Its weight among trades.
    """

    price: Expr
    weight: Fraction


@dataclass(frozen=True)
class SymbolicEvaluation:
    """An evaluation as closed forms, valid on ``region``.

    Parameters
    ----------
    cutoffs
        Each agent's own cutoff (her local one for depth-k agents).
    offers
        Each agent's offer as proposer, or ``None``.
    trade_mass
        The probability that a period ends in a trade.
    rejection_mass
        The probability that it ends in a rejected offer.
    idle_mass
        The probability that no offer is made.
    atoms
        The transaction prices and their weights.
    mean
        The mean price, or ``None`` with no trade.
    variance
        The price variance, or ``None`` with no trade.
    region
        The conditions on which the closed forms hold.
    point
        The symbols' values at the configured market, at which every expression equals
        the exact evaluation.
    ties
        The exact ties at the point, where the region is met with equality.
    """

    cutoffs: Mapping[str, Expr]
    offers: Mapping[str, SymbolicOffer | None]
    trade_mass: Fraction
    rejection_mass: Fraction
    idle_mass: Fraction
    atoms: tuple[SymbolicAtom, ...]
    mean: Expr | None
    variance: Expr | None
    region: tuple[Condition, ...]
    point: Mapping[Symbol, Fraction]
    ties: tuple[NearTie, ...]

    def at(self, expression: Expr, values: Mapping[Symbol, Fraction] | None = None) -> Fraction:
        """Return ``expression``'s value at the point, with ``values`` replacing some symbols.

        Parameters
        ----------
        expression
            An expression of this evaluation.
        values
            Values for some of the symbols, replacing the point's.

        Returns
        -------
        Fraction
            Its exact value.
        """
        return _value(expression, {**self.point, **(values or {})})

    @property
    def tight(self) -> tuple[Condition, ...]:
        """The region's conditions met with equality at the point: its exact ties.

        These include ties between options and acceptances at exactly the cutoff.
        """
        return tuple(c for c in self.region if not c.strict and self.at(c.expression) == 0)

    def in_region(self, values: Mapping[Symbol, Fraction]) -> bool:
        """Return whether the point, with ``values`` replacing some symbols, is in the region.

        Parameters
        ----------
        values
            Values for some of the symbols, replacing the point's.

        Returns
        -------
        bool
            Whether every condition of the region holds there.
        """
        merged = {**self.point, **values}
        return all(condition.holds_at(merged) for condition in self.region)


def symbolic_evaluate(run: RunConfig, run_seed: int) -> SymbolicEvaluation:
    """Evaluate the run configured by ``run`` with seed ``run_seed`` symbolically.

    Parameters
    ----------
    run
        The run configuration.
    run_seed
        The seed for the run's random draws.

    Returns
    -------
    SymbolicEvaluation
        The evaluation as closed forms.

    Raises
    ------
    ValueError
        As :func:`symbolic_evaluate_market` does, e.g. for a market with breakdown costs.
    """
    return symbolic_evaluate_market(run.market.build(run_seed), run.population)


@dataclass(frozen=True)
class _Strategy:
    own: Expr
    receiver: str | None
    price: Expr | None


def symbolic_evaluate_market(
    market: BuyerSellerMarket, population: Population
) -> SymbolicEvaluation:
    """Evaluate ``population`` in ``market`` symbolically.

    Parameters
    ----------
    market
        The market, already built.
    population
        The agents' strategies.

    Returns
    -------
    SymbolicEvaluation
        The evaluation as closed forms.

    Raises
    ------
    ValueError
        If discount factors or proposer probabilities differ across agents (alpha is
        one symbol), the market has a breakdown cost (the closed forms are Talamàs's),
        or the population has no symbolic form.
    """
    if market.proposer_cost > 0 or market.approached_cost > 0:
        raise ValueError(
            "symbolic mode has no breakdown costs: its closed forms are Talamàs's "
            f"(proposer {market.proposer_cost}, approached {market.approached_cost})"
        )
    if len(set(market.delta.values())) > 1 or len(set(market.q.values())) > 1:
        raise ValueError(
            "symbolic mode needs a common discount factor and uniform proposer probabilities"
        )
    system = market_system(market, "exact")
    symbols = {i: type_symbol(i, market.side(i)) for i in market.agents}
    point = {symbols[i]: system.types[i] for i in market.agents}
    point[ALPHA] = next(iter(system.chi.values()))
    strategies, conditions, ties = _strategies(market, population, system, symbols)
    q = Fraction(1, market.n)
    offers: dict[str, SymbolicOffer | None] = {}
    accepted_prices: list[Expr] = []
    rejected = idle = 0
    for i in market.agents:
        strategy = strategies[i]
        if strategy.receiver is None or strategy.price is None:
            offers[i] = None
            idle += 1
            continue
        receiver = strategy.receiver
        margin = _margin(market.side(receiver), strategies[receiver].own, strategy.price)
        accepted = _value(margin, point) >= 0
        offers[i] = SymbolicOffer(receiver, strategy.price, accepted)
        reason = f"{receiver} {'accepts' if accepted else 'rejects'} {i}'s offer"
        # Equality accepts, so a rejection needs a strict margin.
        conditions.append(
            Condition(margin, False, reason) if accepted else Condition(-margin, True, reason)
        )
        if accepted:
            accepted_prices.append(strategy.price)
        else:
            rejected += 1
    trade_mass = q * len(accepted_prices)
    atoms = tuple(SymbolicAtom(price, q / trade_mass) for price in accepted_prices)
    mean = variance = None
    if atoms:
        mean = cancel(sum((_rational(a.weight) * a.price for a in atoms), Rational(0)))
        variance = cancel(
            sum((_rational(a.weight) * (a.price - mean) ** 2 for a in atoms), Rational(0))
        )
    return SymbolicEvaluation(
        cutoffs={i: strategies[i].own for i in market.agents},
        offers=offers,
        trade_mass=trade_mass,
        rejection_mass=q * rejected,
        idle_mass=q * idle,
        atoms=atoms,
        mean=mean,
        variance=variance,
        region=tuple(c for c in conditions if c.expression != 0 or c.strict),
        point=point,
        ties=ties,
    )


def _margin(side: Side, cutoff: Expr, price: Expr) -> Expr:
    """How much better than the receiver's cutoff the price is (>= 0 means she accepts)."""
    return cancel(cutoff - price if side == "buyer" else price - cutoff)


def _strategies(
    market: BuyerSellerMarket,
    population: Population,
    system: CutoffSystem[Fraction],
    symbols: Mapping[str, Symbol],
) -> tuple[dict[str, _Strategy], list[Condition], tuple[NearTie, ...]]:
    if isinstance(population, FullyRational):
        solved = solve_symbolically(system, symbols)
        strategies: dict[str, _Strategy] = {}
        for i in market.agents:
            j = solved.pp[i]
            strategies[i] = _Strategy(solved.rho[i], j, None if j is None else solved.rho[j])
        return strategies, list(solved.conditions), solved.ties
    if isinstance(population, LocalTalamas):
        depths = population.depths(market)
        strategies = {}
        conditions: list[Condition] = []
        ties: list[NearTie] = []
        for i in market.agents:
            model = population.boundary.apply(population.local_network.build(system, i, depths[i]))
            node_symbols: dict[str, Symbol | Rational] = {
                n: symbols[a] for n, a in model.agent_of.items()
            }
            node_symbols |= {n: _rational(model.system.types[n]) for n in model.stand_ins}
            solved = solve_symbolically(model.system, node_symbols)
            choice = solved.pp[model.root]
            strategies[i] = _Strategy(
                solved.rho[model.root],
                None if choice is None else model.agent_of[choice],
                None if choice is None else solved.rho[choice],
            )
            conditions += [
                Condition(c.expression, c.strict, f"in {i}'s model: {c.reason}")
                for c in solved.conditions
            ]
            ties += solved.ties
        return strategies, conditions, tuple(ties)
    raise ValueError(f"{type(population).__name__} has no symbolic form")
