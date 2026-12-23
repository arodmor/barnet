"""Markets for the solver tests: hand-built, random, and meeting the standing assumption."""

from hypothesis import strategies as st

from barnet.market import BipartiteNetwork, BuyerSellerMarket, Link
from barnet.market_config import MarketConfig
from barnet.rng import stream


def hand_market(
    v: dict[str, float], c: dict[str, float], links: tuple[Link, ...], delta: float = 0.9
) -> BuyerSellerMarket:
    """A market with the given types and links and a common discount factor."""
    network = BipartiteNetwork(tuple(v), tuple(c), links)
    return BuyerSellerMarket(network, v, c, dict.fromkeys(network.agents, delta))


def random_market(
    seed: int, n_b: int, n_s: int, *, delta: float = 0.95, link_probability: float = 0.5
) -> BuyerSellerMarket:
    """A random bipartite market with types uniform on [0, 1] (generic almost surely)."""
    config = MarketConfig.model_validate(
        {
            "topology": {
                "kind": "random_bipartite",
                "n_b": n_b,
                "n_s": n_s,
                "link_probability": link_probability,
            },
            "types": {"kind": "uniform"},
            "delta": delta,
        }
    )
    return config.build(run_seed=seed)


def with_heterogeneous_frictions(market: BuyerSellerMarket, seed: int) -> BuyerSellerMarket:
    """``market`` with discount factors on [0.5, 0.99] and uneven proposer probabilities."""
    rng = stream(seed, "frictions")
    delta = {
        a: float(x) for a, x in zip(market.agents, rng.uniform(0.5, 0.99, market.n), strict=True)
    }
    weights = rng.uniform(0.5, 1.5, market.n)
    q = {a: float(w / weights.sum()) for a, w in zip(market.agents, weights, strict=True)}
    return BuyerSellerMarket(market.network, market.v, market.c, delta, q)


def _market_with_frictions(
    seed: int, n_b: int, n_s: int, heterogeneous: bool, delta: float, link_probability: float
) -> BuyerSellerMarket:
    market = random_market(seed, n_b, n_s, delta=delta, link_probability=link_probability)
    return with_heterogeneous_frictions(market, seed) if heterogeneous else market


def random_markets(
    max_side: int, *, delta: float = 0.9, link_probability: float = 0.5
) -> st.SearchStrategy[BuyerSellerMarket]:
    """Random markets of up to ``max_side`` buyers and sellers; about half have
    heterogeneous discount factors and proposer probabilities."""
    return st.builds(
        _market_with_frictions,
        seed=st.integers(0, 10**6),
        n_b=st.integers(1, max_side),
        n_s=st.integers(1, max_side),
        heterogeneous=st.booleans(),
        delta=st.just(delta),
        link_probability=st.just(link_probability),
    )


def market_with_profitable_neighbors(
    seed: int, n_b: int, n_s: int, delta: float = 0.95
) -> BuyerSellerMarket:
    """A random market meeting Talamàs's standing assumption (§1.1) by construction.

    Types are uniform on [0, 1] and links random with probability 1/2, so unprofitable
    links occur. Then a buyer with no profitable counterpart anywhere gets a value
    above the lowest cost, after which a seller with none gets a cost below the highest
    value; lowering costs keeps the buyers' counterparts. Last, an agent without a
    profitable neighbor is linked to a profitable counterpart drawn at random.
    """
    types, links = stream(seed, "types"), stream(seed, "topology")
    buyers = tuple(f"b{i}" for i in range(n_b))
    sellers = tuple(f"s{i}" for i in range(n_s))
    v = {b: float(x) for b, x in zip(buyers, types.uniform(0, 1, n_b), strict=True)}
    c = {s: float(x) for s, x in zip(sellers, types.uniform(0, 1, n_s), strict=True)}
    lowest_cost = min(c.values())
    for b in buyers:
        if v[b] <= lowest_cost:
            v[b] = float(types.uniform(lowest_cost, 1))
    highest_value = max(v.values())
    for s in sellers:
        if c[s] >= highest_value:
            c[s] = float(types.uniform(0, highest_value))
    chosen = {(b, s) for b in buyers for s in sellers if links.random() < 0.5}

    def link(i: str, j: str) -> Link:
        return (i, j) if i in v else (j, i)

    def surplus(i: str, j: str) -> float:
        buyer, seller = link(i, j)
        return v[buyer] - c[seller]

    for agent in (*buyers, *sellers):
        others = sellers if agent in v else buyers
        if not any(surplus(agent, j) > 0 and link(agent, j) in chosen for j in others):
            profitable = [j for j in others if surplus(agent, j) > 0]
            chosen.add(link(agent, profitable[int(links.integers(len(profitable)))]))
    return hand_market(v, c, tuple(sorted(chosen)), delta)
