# The model: Talamàs's market and its benchmark

barnet studies price formation in the market of Talamàs (2019): buyers and sellers on a
network, bargaining one offer at a time, with traders replaced as they leave. Its fully
rational equilibrium is solved exactly and serves as the benchmark that bounded
rationality is measured against.

## The market

- **Network.** Buyers and sellers are the two sides of a bipartite network $G$; only
  linked pairs can trade. There are $n_b$ buyers, $n_s$ sellers and $n = n_b + n_s$
  agents.
- **Types.** Buyer $b$ values the good at $v_b$ and seller $s$ has cost $c_s$. A pair's
  surplus is $v_b - c_s$.
- **Replicas.** When a pair trades, both leave and are replaced by exact copies (same
  type, same links), so the market is stationary: it looks the same every period.
- **A period.** One agent is drawn as proposer, with probability $q_i$ ($1/n$ by
  default). She picks one neighbor, the receiver, and makes one take-it-or-leave-it
  price offer. If the receiver accepts, they trade and are replaced; if not, both
  stay. Either way the next period starts with a new draw.
- **Payoffs.** A buyer who trades at price $p$ after $\tau$ periods gets
  $\delta^\tau (v_b - p)$; a seller gets $\delta^\tau (p - c_s)$. The discount factor
  $\delta$ applies per period of the whole market.
- **Information.** Under full rationality, types, the network and $\delta$ are common
  knowledge.

A market is built from a {class}`~barnet.MarketConfig`: a topology, a type assignment
and $\delta$. Talamàs's own examples are {func}`~barnet.talamas_w`,
{func}`~barnet.talamas_m_prime` and {func}`~barnet.talamas_m_double_prime`.

## Cutoff prices

In equilibrium every agent $i$ has a **cutoff price** $\rho_i$: a buyer accepts any
offer below her cutoff and rejects any above it; a seller the reverse. Cutoffs are
unique for every $\delta < 1$ and every network.

A buyer proposes to her **preferred partner**, the neighbor with the lowest cutoff, at
that neighbor's cutoff, and the offer is accepted; a seller proposes to the neighbor
with the highest cutoff. An agent with no profitable neighbor is a **dummy**: her cutoff
is her own type and she never trades.

The cutoffs solve a fixed point that runs through the whole network:

$$
\rho_b = (1-\chi_b)\,v_b + \chi_b \min\Big\{v_b,\ \min_{s \in N(b)} \rho_s\Big\},
\qquad
\rho_s = (1-\chi_s)\,c_s + \chi_s \max\Big\{c_s,\ \max_{b \in N(s)} \rho_b\Big\},
$$

with $\chi_i = \delta_i q_i / (1 - \delta_i + \delta_i q_i)$, which is
$\alpha = \delta / (\delta + (1-\delta) n)$ for a common $\delta$ and $q_i = 1/n$. In
surplus form, with $z_b = v_b - \rho_b$ and $z_s = \rho_s - c_s$, each agent's surplus
is $\chi_i$ times her best net gain from a neighbor, or 0.

barnet solves this system with Talamàs's Algorithm A, exact up to rounding in at most
$n$ steps, or by value iteration as an independent check
({func}`barnet.talamas.solve`). In exact arithmetic the inputs are read as fractions and
the cutoffs are exact.

With a **breakdown cost** paid by an agent who rejects an offer ($c^{\mathrm{app}} > 0$),
the cutoffs above no longer describe the equilibrium, and equilibria need not be unique.
Each agent then proposes to a **target** whose **cutoff surplus**
$r_j = \max(z_j - c^{\mathrm{app}}, 0)$ the pair's gains cover, and an agent who is
approached also gains from rejecting:

$$
z_i = \delta_i\big[q_i P_i + A_i r_i + (1 - q_i - A_i)\, z_i\big],
$$

with $P_i$ the proposer's net gain from her target ($z_i$ with none) and $A_i$ her
**approach probability**. barnet reports one equilibrium, the **selected equilibrium**:
simultaneous best responses from Algorithm A's preferred partners, ties kept, until no
agent changes target. The selection is exact only, its convergence is not proved (barnet
raises on a cycle), and `Equilibrium.rounds` records how many **best-response rounds** it
took.

## The benchmark distribution

Each period, a non-dummy proposer trades with her preferred partner at the partner's
cutoff; a dummy proposer makes no offer. The **transaction price distribution** is
therefore a mixture over proposers, weighted by proposer probability and renormalized
over trades:

$$
P(G, \infty; \delta) = \sum_{i \text{ non-dummy}}
\frac{q_i}{\sum_{i' \text{ non-dummy}} q_{i'}}\,
\mathbf{1}\{p = \rho_{\operatorname{pp}(i)}\}.
$$

Its variance is the benchmark of the **dispersion gap** $\Delta(k)$, the difference
between the price variance under depth-$k$ agents and this one. It is a distribution
over transactions, not over links.

## Submarkets and the limit $\delta \to 1$

The preferred-partner network links each agent to her preferred partner. Generically,
each of its components with at least two agents contains exactly one **mutually
preferred pair**, and its cutoffs are pinned down by that pair. Above some $\bar\delta < 1$ the
network no longer changes, and its components are Talamàs's **submarkets**: every cutoff
in a submarket converges to the Nash price $(v_b + c_s)/2$ of its mutually preferred
pair. Talamàs's Algorithm B finds the submarkets from the highest price down
({func}`barnet.talamas.solve_limit`); its seller-side mirror gives the same
decomposition, which barnet's tests check. barnet joins a buyer to a submarket only if she is
linked to one of its sellers, a reading of the algorithm recorded in the design record.

The limit decomposition is defined for a common $\delta$ and uniform proposer
probabilities; at finite $\delta$ the solver also takes heterogeneous discount factors
and proposer probabilities.

## Genericity and ties

Talamàs's results assume genericity: distinct values, distinct costs, and distinct
pairwise Nash prices that differ from every type. Continuous type draws satisfy it with
probability 1; round-number examples, including the paper's own, do not.
{func}`~barnet.genericity_report` lists a market's ties. The solver reports close
choices of preferred partner and breaks only those it cannot distinguish, by agent id.

## In the design record

- [The Talamàs solver](https://github.com/arodmor/barnet/blob/main/design/04_talamas_solver.md):
  what the paper proves, the algorithms, the tie policy and the worked examples.
- Decisions D-T1 to D-T5 in the
  [design record's index](https://github.com/arodmor/barnet/blob/main/design/README.md).
