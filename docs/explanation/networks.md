# Networks and their measures

In barnet a network is something you study, not only the stage a market is played on: you
choose it, transform it, measure it, and relate outcomes to its measures. This page
explains how networks become markets, and what the built-in measures mean, mostly on
buyer-seller networks.

## Networks before markets

A topology builds a **role-free network** ({class}`barnet.Network`): agents, undirected
links and named groups, with no buyers or sellers. Most families in graph theory are
role-free: Erdős–Rényi, small worlds, preferential attachment, configuration models,
block models, geometric networks, trees, lattices, and anything from networkx or a file.

The baseline market of Talamàs (2019) is a buyer-seller market: every link joins a
buyer and a seller, so its network is a {class}`barnet.BipartiteNetwork`. The
market's **sides rule** makes one from the other. The design keeps the two apart on
purpose: a future market kind (traders who can buy and sell, say) can play any network,
and the measures below see only the role-free network, so they serve every kind.

The two-sided families (`random_bipartite`, `bipartite_small_world`,
`bipartite_configuration`, `bipartite_block`, `bipartite_geometric`, ...) build sides
themselves, and their parameters describe the market that is played: `m` buyers, a degree
law per side. Use them when the question is about buyer-seller markets of a given shape.

The configuration models (`configuration`, `bipartite_configuration`) are the **erased**
model: they pair link ends at random and drop the pairs that join an agent to itself or
repeat a pair, so the degrees played fall short of the degrees drawn. With Poisson degrees
of mean 3 on both sides, about 4.5 pairs are dropped: 9% of the drawn pairs at 15 agents
per side (4.3 pairs), 0.15% at 1,000; under a power law with exponent below 3 the share does not fall with
size. The `network` metric records each run's share (`network.erased_link_share`), and
the `degrees` measure the degrees played.

## Sides rules change the network

The default sides rule, `as_built`, never changes a network: it keeps a network's own
`buyer` and `seller` groups, or 2-colors a bipartite network, and refuses a network with
an odd cycle, naming one. Every other rule changes the network that is played:

- `random`, `max_cut` and `by_measure` assign sides and **drop** the links within a
  side. A triangle can never be played whole: one of its links joins two agents of the
  same side. `max_cut` keeps the most links its local search finds, at least half;
- `double_cover` keeps every link, but **doubles** the agents: agent $i$ becomes the
  buyer $i_b$ and the seller $i_s$, and each link $i$–$j$ becomes two, $i_b$–$j_s$ and
  $j_b$–$i_s$. The cover's adjacency spectrum is the network's together with its
  negatives, so its spectral radius is the network's; its distances are not (a cover of
  an odd cycle of length $\ell$ is one cycle of length $2\ell$). A network that is
  already bipartite gets two disconnected copies of itself, one for each way of giving
  its sides the roles, so use `as_built` for it.

So a result about "a small world of diameter 5" needs care: after `random` or
`by_measure`, the market played has fewer links and usually a larger diameter, or is
disconnected. The `network` metric measures the network that is played and records the
share of links dropped (`network.dropped_link_share`); a question about the original
network measures it before the sides rule. [Convert a non-bipartite
network](../how-to/convert-a-network.md) compares the rules.

## Measures on bipartite networks

Some textbook measures are degenerate on bipartite networks:

- **Triangle clustering** is always 0: a bipartite network has no triangles. Use square
  clustering (Lind et al.) or the bipartite clustering of Robins and Alexander (4 times
  the 4-cycles over the paths of three links), which count the short cycles a bipartite
  network does have.
- **The spectrum is symmetric:** if $\lambda$ is an eigenvalue of the adjacency matrix
  $A$, so is $-\lambda$. The spectral radius $\lambda_1(A)$ is still the largest, but the
  most negative eigenvalue $-\lambda_1$ carries no further information, and the spectral
  gap $\lambda_1 - \lambda_2$ uses the second largest.
- **The girth is even**, at least 4, and missing on a forest.
- **Degree assortativity** can be measured, but on a two-sided network it mixes the two
  sides' degree laws.

## Connectedness and missing values

Many markets drawn at small sizes are disconnected. A measure that does not exist on a
network is missing (`None`, stored as a missing value), never silently computed on the
largest component instead: the diameter, radius and mean distance of a disconnected
network; eccentricity and closeness for each agent of one; the girth of a forest;
eigenvector centrality when $\lambda_1$ is not a simple eigenvalue (two components with
the same $\lambda_1$); Katz–Bonacich centrality when the series diverges. The analysis
functions count missing rows rather than drop them silently (`missing` in a
covariate summary, `undefined` markets in an agent summary). To restrict a study to
connected markets, say so in the topology: the `connected` transform redraws until the
network is connected, or keeps its largest component.

## Numerics of spectral measures

Distances are exact (breadth-first search). Spectral measures (spectral radius and gap,
algebraic connectivity, eigenvector and Katz–Bonacich centrality) use a dense symmetric
eigensolver up to `DENSE_LIMIT` (1,500) agents, and a sparse one (ARPACK, with a fixed
start vector) above it. Both are deterministic on one machine and agree across machines
to floating-point rounding, about $10^{-12}$ relative, so these columns are compared with
a tolerance, never for equality. Measures that need the same distances or spectrum
compute them once per network.

At 1,000 agents every built-in measure takes at most about 0.15 s, except betweenness
(Brandes's exact algorithm, about 1.5 s); see the `barnet.network_measures` module.

## Katz–Bonacich centrality

An agent's Katz–Bonacich centrality is her entry of $(I - \alpha A)^{-1}\mathbf{1}$: the
number of walks that start at her, each walk of length $\ell$ weighted by $\alpha^\ell$.
The series converges only for $\alpha < 1/\lambda_1(A)$; for larger $\alpha$ every value
is missing, so choose $\alpha$ from the spectral radius of the networks in a study.

In network games with linear-quadratic payoffs, Ballester, Calvó-Armengol and Zenou
(2006) showed that equilibrium actions are proportional to Katz–Bonacich centrality,
with $\alpha$ set by the strength of the complementarity; de Martí and Zenou (2015)
extend this to players with incomplete information. It is the centrality measure with
the closest tie to equilibrium theory, and one of several candidates (with degree,
eigenvector centrality and betweenness) for relating an agent's place in a bargaining
network to her outcomes. Which of them, if any, predicts prices in Talamàs's model is a
research question: barnet measures it, through the agent table and
{func}`barnet.analysis.agent_summary`, and does not assume an answer.

## Observational and controlled designs

Across a family of networks, measures move together: as a small world is rewired, its
diameter, mean distance and clustering all fall. Relating an outcome to one measure
across such networks (an **observational** design, {func}`~barnet.analysis.covariate_summary`)
shows association, not the effect of that measure. A **controlled** design holds other
properties fixed and moves one: the `targeted` transform swaps link ends, keeping every
degree, toward a target value of a measure, and every target starts from the same base
network in a replication, so the comparison is paired. It still moves whatever else
degree-preserving swaps move, so measure the properties you mean to hold fixed. See [Run a
controlled design](../how-to/controlled-design.md) and tutorial
{doc}`../tutorials/t10-network-study`.

## In the design record

- [The simulation engine](https://github.com/arodmor/barnet/blob/main/design/05_simulation_engine.md),
  §3.1: the extension points, the network measures among them.
- The [design record's index](https://github.com/arodmor/barnet/blob/main/design/README.md).

## References

- Ballester, C., Calvó-Armengol, A. and Zenou, Y. (2006). Who's who in networks. Wanted:
  the key player. *Econometrica* 74(5), 1403–1417.
- de Martí, J. and Zenou, Y. (2015). Network games with incomplete information.
  *Journal of Mathematical Economics* 61, 221–240.
- Lind, P. G., González, M. C. and Herrmann, H. J. (2005). Cycles and clustering in
  bipartite networks. *Physical Review E* 72, 056127.
- Robins, G. and Alexander, M. (2004). Small worlds among interlocking directors: network
  structure and distance in bipartite graphs. *Computational and Mathematical
  Organization Theory* 10, 69–94.
- Talamàs, E. (2019). Price dispersion in stationary networked markets. *Games and
  Economic Behavior* 115, 247–264.
