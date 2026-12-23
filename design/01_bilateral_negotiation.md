# Design Subproject 1: Bilateral Negotiation
**Rubinstein Bargaining in Bipartite Networks**

*Status: Design — partially resolved (2026-03-23)*

> **2026-11-25, D-T1/D-T2 (`design/README.md`):** the **baseline** bilateral interaction is now a single take-it-or-leave-it offer per world step (Talamàs's protocol), with benchmark price $p^R_{bs}$. The alternating-offers `BilateralSAO` described below is a **secondary protocol variant**. Sections on horizon, termination and $p^*$ apply to that variant only.

---

## 1. Theoretical Foundations

### 1.0 Primary Anchor Papers

Two papers anchor the theoretical framework of barnet and its parallel analytical exercise:

**Talamàs (2018/2019) — "Price Dispersion in Stationary Networked Markets"** *(Games and Economic Behavior 115, 247–264)*

Studies bilateral bargaining in a stationary networked market where agents **strategically choose** whom to make offers to, unlike standard random-matching models. Key results:
- The market decomposes endogenously into **submarkets** determined jointly by network structure and strategic matching choices.
- The **law of one price holds within** each submarket as bargaining frictions vanish (δ → 1), but **fails across** submarkets — persistent price dispersion is an equilibrium phenomenon, not a friction artifact.
- Strategic partner selection **qualitatively changes** how network structure shapes prices, relative to random-matching benchmarks. It is this feature — not shared with Rubinstein–Wolinsky or Gale — that barnet's partner selection module (Subproject 2) directly operationalizes.

The central research observable of barnet (price dispersion across network edges) is directly motivated by this result. The simulation will allow us to study how price dispersion depends on topology, k, and agent strategy in cases where analytical characterization is difficult.

**Sadler (2015): Local Bayesian Equilibrium** *(see `design/03 §1.0`)*

Provides the solution concept for depth-$k$ agents. Players are Bayesian within simplified local models: types are prototype decision problems, beliefs are over neighbors' types, and equilibrium is a Nash equilibrium among types. The concept does not depend on bargaining. barnet's instantiation is proposed in `design/03 §1.4`.

*Correction (2026-11-25):* this section previously attributed to Sadler the result that the unique BNE is a weighted combination of Katz–Bonacich centralities. That result is **de Martí & Zenou (2015)** (see `design/README.md`). It is a global ($k=\infty$) reference for the future incomplete-information extension (D-T3).

### 1.1 The Rubinstein (1982) Model

The canonical reference is Rubinstein's infinite-horizon alternating-offers game. Two players (buyer B, seller S) negotiate over a surplus of size 1 (or equivalently over a price p ∈ [0,1]).

**Protocol:**
- Odd rounds: Seller proposes a price p; Buyer accepts or rejects.
- Even rounds: Buyer proposes a price p; Seller accepts or rejects.
- On rejection, the game continues to the next round.
- Each round of delay is costly: player i discounts payoffs by δᵢ ∈ (0,1) per round.

**Payoffs:**
- Seller's payoff from agreement at price p in round t: δₛᵗ · (p − cₛ)
- Buyer's payoff from agreement at price p in round t: δᵦᵗ · (vᵦ − p)

where cₛ is the seller's cost (reservation price) and vᵦ is the buyer's valuation.

**Unique Subgame Perfect Equilibrium (SPE):**

```
p* = cₛ + (vᵦ − cₛ) · (1 − δᵦ) / (1 − δₛδᵦ)
```

Agreement is immediate (in round 1), with the seller obtaining p* and the buyer obtaining vᵦ − p*. The full surplus (vᵦ − cₛ) is divided in proportion determined solely by the discount factors.

**Key properties:**
- Higher δₛ (more patient seller) → higher p* (seller extracts more)
- Higher δᵦ (more patient buyer) → lower p* (buyer extracts more)
- As both δ → 1, p* → cₛ + (vᵦ − cₛ)/2 (equal split)
- First-mover advantage: seller (first proposer) gets a premium of (1−δᵦ)/(1−δₛδᵦ) · (vᵦ−cₛ)

### 1.2 Key Extensions Relevant to barnet

#### a) Finite Horizon (Deadline Bargaining)

With T rounds, equilibrium is solved by backward induction. The equilibrium price depends on T mod 2 (last-mover advantage) and produces a sawtooth pattern in the price space. This is directly implementable via NegMAS's `n_steps` parameter.

**Design implication:** `BilateralSAO` should support both finite (T < ∞) and infinite (T = ∞, approximated by large T or discount-driven termination) horizons.

#### b) Outside Options (Rubinstein–Wolinsky 1985)

When agents can leave the negotiation and seek an alternative partner, the outside option becomes a credible threat that alters the equilibrium. If agent i's best alternative yields utility ōᵢ, the outside option is binding iff ōᵢ > δᵢ · (own equilibrium payoff without outside option). This is the critical link to **Partner Selection (Subproject 2)**: the outside option of a buyer is the best deal available from an alternative connected seller, and vice versa.

**Design implication:** Each agent's reservation value fed into `BilateralSAO` should be dynamically set to `max(intrinsic_reservation, best_outside_option)`, where the latter is computed from the local model of depth k.

#### c) Nash Bargaining Solution (Cooperative Benchmark)

The Nash (1950) axiomatic solution yields the price maximizing the Nash product:

```
p^Nash = argmax_{p} (p − cₛ)^αₛ · (vᵦ − p)^αᵦ
```

where αₛ, αᵦ are bargaining power parameters. For equal power: p^Nash = (cₛ + vᵦ)/2.

**Design implication:** Implement as a theoretical benchmark for efficiency and fairness analysis, not as an agent strategy. NegMAS's preference tools can compute this analytically.

#### d) Stochastic Bargaining / Random Recognition

An alternative timing: at each round, each player is selected to make an offer with probability qᵢ (qₛ + qᵦ = 1). This avoids the first-mover asymmetry and connects naturally to the random-activation world structure in Subproject 2.

---

## 2. What We Are Bargaining Over

### 2.1 Single-Good, Single-Issue (Price Only)

The simplest model: buyer and seller negotiate over price p ∈ [rₛ, vᵦ] where rₛ is the seller's reservation price and vᵦ the buyer's valuation. The good is homogeneous and indivisible (one unit).

**Issues:** `{price: ContinuousIssue([rₛ, vᵦ])}`

**Utility functions:**
- Seller: u_s(p, t) = δₛᵗ · (p − rₛ)
- Buyer: u_b(p, t) = δᵦᵗ · (vᵦ − p)

This is the minimal viable model and the most analytically tractable.

### 2.2 Two-Issue (Price + Quantity)

Price and quantity are both negotiated: (p, q) ∈ ℝ² with constraints.

**Issues:** `{price: ContinuousIssue([rₛ, p_max]), quantity: DiscreteIssue(1..q_max)}`

**Utility functions:**
- Seller: u_s(p, q, t) = δₛᵗ · (p − cₛ) · q
- Buyer: u_b(p, q, t) = δᵦᵗ · (vᵦ − p) · q − h · q² (demand curvature optional)

**Design note:** NegMAS's `LinearAdditiveUtilityFunction` supports multi-issue naturally.

### 2.3 Multi-Attribute (Price + Quality + Delivery)

For future extension: add non-price attributes. Not in scope for initial phases.

---

## 3. Bipartite Network Structure

### 3.1 Topology

The network G = (B ∪ S, E) where:
- B = set of buyers (nodes)
- S = set of sellers (nodes)
- E ⊆ B × S (only buyer–seller edges; no B–B or S–S)

NetworkX: `nx.bipartite` module with `bipartite=0` (buyers) and `bipartite=1` (sellers) node attributes.

### 3.2 Relevant Bipartite Topologies

| Topology | Structure | Economic interpretation |
|---|---|---|
| Complete bipartite Kₙ,ₘ | Every buyer connected to every seller | Walrasian market (no frictions) |
| Random bipartite (Erdős–Rényi) | Each edge present with prob p | Market with random access constraints |
| Regular bipartite | Every node has degree d | Symmetric market with bounded access |
| Star bipartite | One central hub (buyer or seller) | Monopsonist buyer / monopolist seller |
| Path/chain | B₁–S₁–B₂–S₂–... | Sequential intermediation chain |
| Preferential attachment | Power-law degree distribution | Heterogeneous market access |

### 3.3 Degree Asymmetry and Bargaining Power

A seller's degree dₛ (number of connected buyers) directly affects their outside options and thus their bargaining power. In networks, Corominas-Bosch (2004) showed that the equilibrium depends on whether the network is "buyer-advantaged" or "seller-advantaged" depending on whether there exists a perfect matching or not.

**Design implication:** The `NetworkTopology` class must expose:
- `degree(node)` — number of connections
- `has_perfect_matching()` — via NetworkX's `nx.bipartite.maximum_matching()`
- `matching_partners(node)` — which partners appear in maximum matchings (a proxy for indispensability)

---

## 4. Mapping to NegMAS

> **2026-11-25 (D-E1/D-E2):** the core is custom (`design/05`). This mapping applies only to the **optional NegMAS adapter** for the secondary alternating-offers and multi-issue protocols. Code sketches elsewhere in this doc should be read against the interfaces in `design/05 §3.1`.

### 4.1 `BilateralSAO` Class Design

```python
class BilateralSAO(SAOMechanism):
    """
    Rubinstein-style alternating-offers mechanism for bilateral
    buyer-seller bargaining on a network edge.
    """
    # Edge metadata
    buyer_id: str
    seller_id: str
    good: Good

    # Horizon
    horizon: int | None          # None = infinite (large T approximation)

    # Discount factors (set from agent parameters, not mechanism)
    # Agents carry their own DiscountedUtilityFunction

    # Outside option injection
    # Called by NetworkMarketWorld before each mechanism starts
    def set_outside_options(
        self,
        buyer_outside_option: float,
        seller_outside_option: float
    ) -> None: ...

    # Theoretical benchmark (for analysis, not agent strategy)
    def rubinstein_spe(self) -> tuple[float, int]:
        """Returns (p*, round) of the Rubinstein SPE given known parameters."""
        ...

    def nash_solution(self) -> float:
        """Returns Nash bargaining price given known parameters."""
        ...
```

### 4.2 Utility Function Design

```python
class SellerMarketUFun(DiscountedUtilityFunction):
    reservation_price: float      # cₛ — private
    discount_factor: float        # δₛ — private

    def value(self, outcome: Outcome) -> float:
        price = outcome[0]
        return price - self.reservation_price   # undiscounted; discount applied by wrapper

class BuyerMarketUFun(DiscountedUtilityFunction):
    valuation: float              # vᵦ — private
    discount_factor: float        # δᵦ — private

    def value(self, outcome: Outcome) -> float:
        price = outcome[0]
        return self.valuation - price           # undiscounted
```

**Note:** NegMAS's `DiscountedUtilityFunction` wraps any utility function with `u_discounted(t) = δᵗ · u(outcome)`. The inner function handles price; the wrapper handles time discounting. This is the cleanest decomposition.

### 4.3 Negotiation Lifecycle in the World

```
World.step()
  → randomly select agent A (via Subproject 2 mechanism)
  → A.select_partner() → partner B (via Subproject 2 strategy)
  → World.request_negotiation(A, B, good)
      → validate edge (A,B) ∈ E                     ← network constraint
      → compute outside options for A and B          ← k-depth local model
      → instantiate BilateralSAO(A, B, good, ...)
      → inject outside options into A's and B's ufuns
      → run mechanism (may span multiple world steps or complete atomically)
  → on agreement: execute_contract(Trade(A, B, price, quantity))
  → on failure: record, update beliefs
```

---

## 5. Key Design Questions (Open)

### Q1: Horizon — Finite or Infinite?

**RESOLVED:** **Both**, as a configuration parameter on `BilateralSAO`.

- **Infinite horizon** (discount-driven): primary analytical baseline; corresponds to the clean Rubinstein SPE. Operationally approximated by a very large T with early stopping when no further concession is possible.
- **Finite horizon** (deadline T): secondary configuration for studying deadline effects and last-mover advantage. Maps directly to NegMAS's `n_steps`.

For finite T, the following **time-limiting mechanisms** will be explored as sub-configurations:
- **Hard deadline:** negotiation ends at round T regardless; outcome is disagreement
- **Forced acceptance:** at round T, the current proposal is automatically accepted (or accepted if above reservation)
- **Exogenous deadline (world-clock):** T is set by the world step budget, not the mechanism round counter
- **Endogenous deadline:** agents can voluntarily declare impasse at any point

### Q2: What Triggers Protocol Termination?

Options (not mutually exclusive):
1. Agreement (any offer accepted)
2. Deadline reached (T rounds exhausted)
3. Outside option exercised (agent leaves to pursue alternative partner)
4. Disagreement/impasse declared by an agent

In standard Rubinstein, only (1) is an outcome in equilibrium (disagreement is off-path). For bounded rational agents, (2)–(4) become live possibilities.

### Q3: Is Negotiation Synchronous or Asynchronous with World Steps?

**Option A — Atomic negotiation:** Each negotiation (multiple Rubinstein rounds) completes within a single world step. World steps are strategic (partner selection); negotiation rounds are tactical.

**Option B — Interleaved:** Each world step = one Rubinstein round of one ongoing negotiation. More realistic; agents can be interrupted and switch partners.

**Option C — Concurrent:** Multiple negotiations can be active simultaneously on different edges; each world step advances all of them by one round.

**Recommendation:** Start with Option A (atomic, cleaner theory); add Option C later for realism.

### Q4: Surplus Normalization

**RESOLVED (partially):** The primary issue is **price only** (single-issue bargaining). Price dispersion across the network is the central research observable, motivating the analytical exercise.

Multi-issue bargaining (price + quantity) is supported as a secondary configuration but not the analytical focus.

For the single-issue case: cₛ and vᵦ are drawn from distributions at agent creation, then fixed for that agent's lifetime (stationarity). Replacement agents are drawn from the same distributions. This means the aggregate type distribution is stationary even as individual agents turn over.

### Q5: Role of the Bipartite Matching

The maximum matching in the bipartite graph defines which agents are "indispensable." Should the matching be:
- (a) Computed at the start and fixed (static network)
- (b) Recomputed as agents exit the market after agreement (dynamic)
- (c) Irrelevant to the protocol (left for analysis only)

---

## 6. Theoretical Benchmarks to Implement

For research purposes, the following benchmarks should be computable analytically (independently of simulation):

| Benchmark | Formula | Purpose |
|---|---|---|
| Rubinstein SPE price | p* = cₛ + (vᵦ−cₛ)·(1−δᵦ)/(1−δₛδᵦ) | Efficient, rational baseline |
| Nash bargaining | p^N = (αᵦcₛ + αₛvᵦ)/(αₛ+αᵦ) | Cooperative/axiomatic benchmark |
| Competitive (Walrasian) | p^W = market-clearing price | Full-information, frictionless benchmark |
| Split-the-difference | p^S = (cₛ + vᵦ)/2 | Simple heuristic baseline |

---

## 7. Relationship to Other Subprojects

- **→ Subproject 2 (Partner Selection):** The outside option in the utility function is derived from the best deal available via alternative partners. BilateralSAO must expose the outcome as a signal to update outside options.
- **→ Subproject 3 (Bounded Rationality):** Agents may not know δ of their counterpart; they form beliefs (see Subproject 3). The mechanism remains the same; the strategies change. Agents at depth k=1 observe offers but not private valuations.

---

## 8. Configurable Breakdown Cost

**RESOLVED:** A configurable breakdown cost is added to the model. When a negotiation ends in disagreement, both parties may incur an explicit cost in addition to the implicit opportunity cost of the wasted activation step.

**Breakdown costs, decided 2026-12-18 (Antonio):** under the baseline take-it-or-leave-it protocol, two fixed costs paid on a rejection: `proposer_cost` and `approached_cost`, the same for every agent in a role, common knowledge and anticipated in the $k=\infty$ benchmark and in every local model. An approached agent may accept a trade below her type to avoid the cost. *Amended 2026-12-18:* prices are bounded to $[c_s,v_b]$, so she may accept a trade that leaves her nothing but not one below her type; `proposer_cost` must be positive whenever `approached_cost` is; the benchmark reports one equilibrium, selected by best responses from Talamàs's profile (rounds and ties reported, an error if no fixed point is reached). `proportional` and per-agent costs are left for later. The parameterization below is the original sketch; the implementation follows an extension of Talamàs's equilibrium derived for it.

**Implemented 2026-12-19.** The sketch below is superseded by two fixed amounts. A market configuration's `breakdown_cost` has `proposer` ($c^{\mathrm{pro}}$) and `approached` ($c^{\mathrm{app}}$), and the market carries them as `proposer_cost` and `approached_cost`. There is no `cost_type`: `none` is both amounts at 0, `fixed` is equal amounts, `asymmetric` is unequal ones, and `proportional` and per-agent costs are not implemented. With a positive approached cost, `solve` returns the selected equilibrium (exact arithmetic only), depth-k agents solve their local models the same way with the market's true $q$ and $\delta$, and only the truncation boundary rule is allowed. `welfare` is net of the costs, and the opt-in `breakdown_cost` metric records them (how-to: `docs/how-to/breakdown-costs.md`).

### Motivation

Without an explicit breakdown cost, the only cost of failure is the opportunity cost of a missed world step. With a configurable cost, disagreement becomes actively harmful, which changes the incentives to:
- Make concessions vs. hold firm
- Select partners strategically (avoid likely-to-fail negotiations)
- Exercise outside options

This is also consistent with many real markets where failed negotiations carry explicit costs (lawyer fees, time, reputational damage, logistics).

### Parameterization

```python
@dataclass
class BreakdownCostConfig:
    cost_type: Literal[
        "none",            # only opportunity cost (default, baseline)
        "fixed",           # fixed utility penalty c_b ≥ 0 to both parties
        "proportional",    # fraction f ∈ [0,1] of potential surplus foregone
        "asymmetric",      # separate costs for proposer vs. approached party
    ] = "none"
    proposer_cost: float = 0.0     # cost to the agent who initiated
    approached_cost: float = 0.0   # cost to the agent who was approached
    # For "proportional": costs = f * (v_b - c_s) where known, else f * price_range
```

### Research implications

- `cost_type="none"` → baseline, comparable to standard Rubinstein/random-matching literature
- `cost_type="fixed"` → breakdown creates a credible threat to agree; reduces impasse rates
- `cost_type="asymmetric"` → strategic refusal by approached agents becomes costly, affecting Q1 (mandatory vs. optional engagement)
- Interaction with bounded rationality: agents at low k may fail to anticipate breakdown costs in their partner selection → systematic selection errors

---

## 9. Open Literature Connections

- Rubinstein (1982) — "Perfect equilibrium in a bargaining model." *Econometrica.*
- Rubinstein & Wolinsky (1985) — "Equilibrium in a market with sequential bargaining." *Econometrica.*
- Talamàs (2018/2019) — "Price Dispersion in Stationary Networked Markets." *Games and Economic Behavior* 115, 247–264. **[Primary anchor paper]**
- Sadler (2015) — "Network Games with Incomplete Information Played by 'Bayesian' Players." **[Primary anchor paper — see note in design/README.md]**
- Corominas-Bosch (2004) — "Bargaining in a network of buyers and sellers." *Journal of Economic Theory.*
- Abreu & Manea (2012) — "Bargaining and efficiency in networks." *Journal of Economic Theory.*
- Gale (1986) — "Bargaining and competition." *Econometrica.*
- Manea (2011) — "Bargaining in stationary networks." *AER.*
