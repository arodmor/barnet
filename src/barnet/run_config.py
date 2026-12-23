"""Run configurations: everything needed to evaluate one run from a run seed."""

from typing import Annotated, Literal, Self

from pydantic import model_validator

from barnet.agents import LocalTalamas, Population, populations
from barnet.components import Component
from barnet.exact import Arithmetic
from barnet.market_config import MarketConfig


class RunConfig(Component):
    """A run: the market configuration, the population that plays it, and the arithmetic.

    ``arithmetic`` is ``"float"`` (default) or ``"exact"`` (``barnet.exact``).

    The market protocol (random proposer) and the bilateral protocol (one
    take-it-or-leave-it offer) are the baseline's (D-T1) and not yet fields: each has
    one implementation. A field added for a second one will default to the baseline, so
    stored configurations stay valid.

    Parameters
    ----------
    kind
        ``"run"``, so stored configurations name what they describe.
    schema_version
        The configuration schema's version.
    market
        The market the run plays.
    population
        The agents' strategies: a registered population component.
    arithmetic
        ``"float"`` (default) or ``"exact"`` (fractions). A market with a positive
        breakdown cost needs ``"exact"``.

    Raises
    ------
    ValueError
        If the market has a positive breakdown cost and the arithmetic is ``"float"``,
        or a positive approached cost and a ``local_talamas`` population with a boundary
        rule other than truncation.
    """

    kind: Literal["run"] = "run"
    schema_version: Literal[1] = 1
    market: MarketConfig
    population: Annotated[Population, populations]
    arithmetic: Arithmetic = "float"

    @model_validator(mode="after")
    def _check(self) -> Self:
        costs = self.market.breakdown_cost
        if costs.positive and self.arithmetic == "float":
            raise ValueError(
                "breakdown costs need arithmetic 'exact'; float runs are not supported "
                f"(proposer {costs.proposer}, approached {costs.approached})"
            )
        if isinstance(self.population, LocalTalamas):
            self.population.check_approached_cost(costs.approached)
        return self
