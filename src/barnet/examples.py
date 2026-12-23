"""Example markets from the literature, as market configurations.

Talamàs, E. (2019), "Price Dispersion in Stationary Networked Markets", Games and
Economic Behavior 115, 247-264. Values, costs and links are transcribed from the paper;
see ``design/04 §2.9``.
"""

from barnet.market import Link
from barnet.market_config import MarketConfig
from barnet.topologies import ExplicitTopology
from barnet.type_assignments import ExplicitTypes

_M_PRIME_LINKS: tuple[Link, ...] = (
    ("b0", "s0"),
    ("b1", "s0"),
    ("b1", "s1"),
    ("b1", "s2"),
    ("b2", "s2"),
    ("b2", "s3"),
)


def talamas_w(delta: float) -> MarketConfig:
    """Market W: Talamàs (2019), Example 1.1 and Figure 1.

    Parameters
    ----------
    delta
        The common discount factor, in (0, 1).

    Returns
    -------
    MarketConfig
        Market W's configuration.

    Examples
    --------
    Talamàs's Market W: three buyers and two sellers.

    >>> from barnet import talamas_w
    >>> config = talamas_w(delta=0.95)
    >>> market = config.build(run_seed=0)
    >>> market.buyers, market.sellers
    (('b1', 'b2', 'b3'), ('s1', 's2'))
    """
    return MarketConfig(
        topology=ExplicitTopology(
            buyers=("b1", "b2", "b3"),
            sellers=("s1", "s2"),
            links=(("b1", "s1"), ("b3", "s1"), ("b3", "s2"), ("b2", "s2")),
        ),
        types=ExplicitTypes(v={"b1": 100.0, "b2": 60.0, "b3": 50.0}, c={"s1": 0.0, "s2": 20.0}),
        delta=delta,
    )


def talamas_m_prime(delta: float) -> MarketConfig:
    """Market M': Talamàs (2019), Figure 4 (left).

    Parameters
    ----------
    delta
        The common discount factor, in (0, 1).

    Returns
    -------
    MarketConfig
        The configuration of Market M'.
    """
    return _m_prime(delta, _M_PRIME_LINKS)


def talamas_m_double_prime(delta: float) -> MarketConfig:
    """Market M'': Market M' plus the link b0-s1; Talamàs (2019), Figure 4 (right).

    Parameters
    ----------
    delta
        The common discount factor, in (0, 1).

    Returns
    -------
    MarketConfig
        The configuration of Market M''.
    """
    return _m_prime(delta, (*_M_PRIME_LINKS, ("b0", "s1")))


def _m_prime(delta: float, links: tuple[Link, ...]) -> MarketConfig:
    return MarketConfig(
        topology=ExplicitTopology(
            buyers=("b0", "b1", "b2"), sellers=("s0", "s1", "s2", "s3"), links=links
        ),
        types=ExplicitTypes(
            v={"b0": 130.0, "b1": 100.0, "b2": 72.0},
            c={"s0": 0.0, "s1": 10.0, "s2": 20.0, "s3": 40.0},
        ),
        delta=delta,
    )
