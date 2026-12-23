"""The δ → 1 limit of Talamàs (2019, §3): submarkets and their prices.

As frictions vanish, the preferred-partner network stops changing (Prop. 3.1); its
components are the submarkets. Every cutoff in a submarket converges to the Nash price
(v_b + c_s) / 2 of the submarket's mutually preferred pair. Algorithm B (Def. 3.3,
Thm 3.1) finds the highest-price submarket from limit best prices (Def. 3.2), and
applying it to the rest of the market finds the others (``design/04 §2.8``). The
seller-side mirror finds the same submarkets from the lowest price up (footnote 8).

Interpretation: an agent joins a submarket only if she is linked to one of its members.
Definition 3.3, read literally, would also absorb a buyer with no such link whose limit
best price outside the submarket exceeds its price; she cannot trade there. The readings
differ even when every agent has a profitable neighbor, and only the linked one makes
the buyer-side and seller-side runs agree (``design/04 §2.8``).

Close comparisons follow the solvers' shared precision policy
(``barnet.talamas._precision``): the true comparison decides unless the two sides are
indistinguishable at the resolution, and comparisons within the report margin are listed
in ``ties``. Strict inequalities of the paper count indistinguishable values as equal.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self

from barnet.market import BuyerSellerMarket, Link
from barnet.talamas._precision import Precision

type LimitSide = Literal["buyers", "sellers"]


@dataclass(frozen=True)
class Submarket:
    """A component of the limit preferred-partner network.

    Parameters
    ----------
    agents
        The submarket's agents, sorted.
    price
        The Nash price of ``pair``.
    pair
        The submarket's mutually preferred (buyer, seller) pair.
    """

    agents: tuple[str, ...]
    price: float
    pair: Link


@dataclass(frozen=True)
class LimitTie:
    """A close comparison of Algorithm B (D-T5), within the report margin.

    ``rule`` is one of:

    - ``"best-partner"``: an agent, then her near-best profitable neighbors (Def. 3.2);
    - ``"extreme-agent"``: the agents competing to open a submarket;
    - ``"threshold"``: an agent's type or outside limit best price against a submarket's
      price, with the agent followed by the submarket's pair.

    Agents compared with each other are in id order.

    Parameters
    ----------
    rule
        The step of Algorithm B, as described above.
    agents
        The agents compared.
    """

    rule: Literal["best-partner", "extreme-agent", "threshold"]
    agents: tuple[str, ...]


@dataclass(frozen=True)
class LimitDecomposition:
    """Talamàs's δ → 1 decomposition of a buyer-seller market into submarkets.

    Parameters
    ----------
    bp
        Each agent's best partner in the whole market (Def. 3.2), or ``None`` when she
        has no profitable neighbor.
    limit_best_price
        Each agent's limit best price (Def. 3.2); her own type when she has no
        profitable neighbor.
    submarkets
        The submarkets, from the highest price down.
    dummies
        The agents in no submarket.
    ties
        Each close comparison once, in the order the run met it.
    """

    bp: Mapping[str, str | None]
    limit_best_price: Mapping[str, float]
    submarkets: tuple[Submarket, ...]
    dummies: tuple[str, ...]
    ties: tuple[LimitTie, ...]

    @property
    def law_of_one_price(self) -> bool:
        """Whether every agent that trades trades at one price (Cor. 3.3).

        False when nobody trades: there is then no price at all.
        """
        return len(self.submarkets) == 1


def solve_limit(market: BuyerSellerMarket, side: LimitSide = "buyers") -> LimitDecomposition:
    """Decompose ``market`` into its δ → 1 submarkets by Algorithm B.

    Parameters
    ----------
    market
        A market with a common discount factor and uniform proposer probabilities.
    side
        ``"buyers"`` runs Algorithm B from the highest price down; ``"sellers"`` runs
        its mirror from the lowest price up. Both give the same decomposition.

    Returns
    -------
    LimitDecomposition
        The submarkets, the dummies and the close comparisons.

    Raises
    ------
    ValueError
        If discount factors or proposer probabilities differ across agents: that limit
        (Talamàs Remark 3.4) is asserted but not proved in the paper.
    """
    if len(set(market.delta.values())) > 1 or len(set(market.q.values())) > 1:
        raise ValueError(
            "the limit decomposition needs a common discount factor and uniform proposer "
            "probabilities; the heterogeneous limit (Talamàs Remark 3.4) is not implemented"
        )
    run = _Run(market)
    everyone = set(market.agents)
    bp = {a: run.best_partner(a, everyone) for a in market.agents}
    found = run.decompose(_Direction.of(market, side))
    in_submarkets = {agent for submarket in found for agent in submarket.agents}
    return LimitDecomposition(
        bp=bp,
        limit_best_price={a: run.limit_best_price(a, bp[a]) for a in market.agents},
        submarkets=tuple(sorted(found, key=lambda s: -s.price)),
        dummies=tuple(a for a in market.agents if a not in in_submarkets),
        ties=tuple(run.ties),
    )


@dataclass(frozen=True)
class _Direction:
    """Which side opens submarkets, and which way prices run from one to the next.

    From the buyer side the next submarket has the highest price, from the seller side
    the lowest; ``sign`` turns "beyond" in that direction into "above".
    """

    openers: tuple[str, ...]
    joiners: tuple[str, ...]
    sign: int

    @classmethod
    def of(cls, market: BuyerSellerMarket, side: LimitSide) -> Self:
        if side == "buyers":
            return cls(market.buyers, market.sellers, 1)
        return cls(market.sellers, market.buyers, -1)

    def pair(self, opener: str, partner: str) -> Link:
        return (opener, partner) if self.sign == 1 else (partner, opener)


class _Run:
    """One run of Algorithm B over a market, collecting the close comparisons it meets."""

    def __init__(self, market: BuyerSellerMarket) -> None:
        self.market = market
        self.precision = Precision.of(market)
        self._ties: dict[LimitTie, None] = {}

    @property
    def ties(self) -> tuple[LimitTie, ...]:
        return tuple(self._ties)

    def best_partner(self, agent: str, within: set[str]) -> str | None:
        """Def. 3.2: the profitable neighbor in ``within`` with the best type."""
        market, precision = self.market, self.precision
        # A buyer wants the lowest cost, a seller the highest value.
        sign = -1 if market.side(agent) == "buyer" else 1
        scores = {
            j: sign * market.type_of(j)
            for j in market.neighbors(agent)
            if j in within and precision.exceeds(market.surplus(agent, j), 0.0)
        }
        if not scores:
            return None
        partner, near = precision.best(scores)
        if len(near) > 1:
            self._note(LimitTie("best-partner", (agent, *near)))
        return partner

    def limit_best_price(self, agent: str, partner: str | None) -> float:
        """Def. 3.2: the Nash price with ``partner``, or the agent's own type without one."""
        own = self.market.type_of(agent)
        return own if partner is None else (own + self.market.type_of(partner)) / 2

    def decompose(self, direction: _Direction) -> list[Submarket]:
        remaining = set(self.market.agents)
        found: list[Submarket] = []
        while True:
            partners = {
                a: partner
                for a in direction.openers
                if a in remaining and (partner := self.best_partner(a, remaining)) is not None
            }
            if not partners:
                return found
            scores = {a: direction.sign * self.limit_best_price(a, p) for a, p in partners.items()}
            opener, near = self.precision.best(scores)
            if len(near) > 1:
                self._note(LimitTie("extreme-agent", near))
            partner = partners[opener]
            price = self.limit_best_price(opener, partner)
            pair = direction.pair(opener, partner)
            members = {opener, partner}
            while added := self._grow(members, remaining - members, direction, price, pair):
                members |= added
            found.append(Submarket(tuple(sorted(members)), price, pair))
            remaining -= members

    def _grow(
        self, members: set[str], outside: set[str], direction: _Direction, price: float, pair: Link
    ) -> set[str]:
        market = self.market

        def linked(agent: str) -> bool:
            return any(j in members for j in market.neighbors(agent))

        def beyond(x: float, p: float) -> bool:
            return self.precision.exceeds(direction.sign * x, direction.sign * p)

        added: set[str] = set()
        # Agents on the joining side who can trade at the submarket's price join it.
        for j in direction.joiners:
            if j in outside and linked(j):
                own = market.type_of(j)
                self._note_threshold(j, own, price, pair)
                if beyond(price, own):
                    added.add(j)
        # Agents on the opening side join if, outside the submarket, they would face a
        # price beyond it (Def. 3.3).
        for i in direction.openers:
            if i in outside and linked(i):
                outside_price = self.limit_best_price(i, self.best_partner(i, outside))
                self._note_threshold(i, outside_price, price, pair)
                if beyond(outside_price, price):
                    added.add(i)
        return added

    def _note_threshold(self, agent: str, value: float, price: float, pair: Link) -> None:
        if self.precision.near(value, price):
            self._note(LimitTie("threshold", (agent, *pair)))

    def _note(self, tie: LimitTie) -> None:
        self._ties[tie] = None
