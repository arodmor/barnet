# Design Subproject 2: Strategic Partner Selection
**Who to Negotiate With, and When**

*Status: Design — partially resolved (2026-03-23)*

> **2026-11-25, D-T1 (`design/README.md`):** in the baseline world step, the activated agent picks one receiver and makes a single take-it-or-leave-it price offer. The receiver accepts or rejects. Rejection ends the step, with no fallback partner. This **resolves Q1 / Q-A** (§4, §9). At $k=\infty$ the selection rule is the preferred partner $\operatorname{pp}(i)$ (`04 §2.5`).

---

## 1. Theoretical Foundations

### 1.0 Primary Anchor: Talamàs (2018/2019)

The central theoretical reference for partner selection is **Talamàs (2018/2019) — "Price Dispersion in Stationary Networked Markets"** *(Games and Economic Behavior 115, 247–264)*.

The paper departs from random-matching models precisely through **strategic partner selection**: agents endogenously choose whom to negotiate with, subject to network constraints. This generates the following result that directly motivates Subproject 2:

> *The market decomposes into submarkets determined by the network structure and agents' strategic choices. Strategic selection qualitatively changes how the network shapes prices — in a way that random-matching cannot capture.*

The strategic selection in barnet is the simulation counterpart of the equilibrium selection strategies studied analytically in Talamàs. The key question barnet can address that the analytical paper cannot (tractably) address: how does the decomposition into submarkets emerge from local strategic decisions under bounded rationality (finite k), and how does it depend on topology?

**What "strategic selection introduces subtle effects" means concretely (correcting the earlier statement about random-matching):**
- In random-matching models, an agent's outside option is proportional to the **probability** of finding any match. Network structure affects this probability uniformly.
- In Talamàs's strategic model, outside options depend on **which specific neighbors an agent can credibly threaten to approach** — a function of the network's matching structure. Agents with more credible alternatives extract better prices.
- This creates endogenous market segmentation, not present in Rubinstein–Wolinsky or Gale.

### 1.1 The Selection Problem

At each discrete time step t, a single agent aₜ is drawn uniformly at random from the agent population (B ∪ S). The selected agent then **chooses one neighbor** from her neighborhood N(aₜ) ⊆ G to initiate a negotiation with.

This is a **sequential random-proposer game** (also called a "random-matching with search" model). It differs from standard matching models in that:
1. Selection is *strategic*, not random — the selected agent optimizes.
2. Only one agent is activated per step — not simultaneous.
3. The "market" is a fixed bipartite network, not a pool.

### 1.2 Connection to Bargaining Literature

#### Random Matching Models (Rubinstein–Wolinsky 1985, Gale 1986)

In these models, agents are randomly matched each period. The equilibrium surplus split depends on the probability of finding an alternative partner. In barnet, this probability is *endogenous* — it depends on network structure and the strategies of others.

#### Network Bargaining (Corominas-Bosch 2004, Abreu–Manea 2012)

These models study how the bipartite matching structure determines bargaining power. A key result: agents who appear in more maximum matchings have more alternatives and thus greater bargaining power. Strategic partner selection in barnet operationalizes this insight — a rational agent should prefer partners with fewer alternatives (less bargaining power).

#### Search Theory (Diamond 1982, Mortensen–Pissarides)

Each agent "searches" among neighbors for a trading partner. The search cost is time (delay through the discount factor). Agent's problem: when to stop searching and accept an offer vs. continue searching.

### 1.3 Decision-Theoretic Framing

The selected agent aₜ solves:

```
partner*(aₜ) = argmax_{j ∈ N(aₜ)} V(aₜ, j | local_model_k(aₜ))
```

where V(aₜ, j) is the expected value of initiating a negotiation with j, conditional on aₜ's local model of depth k.

The expected value V(aₜ, j) must account for:
- The negotiated price p*(aₜ, j) — which depends on the bilateral surplus and discount factors
- The probability of agreement π(aₜ, j)
- The opportunity cost of this negotiation (other neighbors missed)
- Time discounting (waiting for negotiation to complete)

---

## 2. Timing and Structure of the World Step

### 2.1 Baseline Timing (RESOLVED)

```
t = 1, 2, 3, ...

At each t:
  1. Draw aₜ ~ Uniform(B ∪ S)                         [random activation]
  2. aₜ computes V(aₜ, j) for each j ∈ N(aₜ)          [strategic evaluation — k-depth local model]
  3. aₜ selects partner* = argmax V(aₜ, j)             [strategic selection]
  4. partner* decides whether to accept the approach    [acceptance / refusal — open, see Q1]
  5. If accepted: run BilateralSAO(aₜ, partner*)        [negotiation — ATOMIC, completes here]
  6a. If agreement: both agents exit; two replicas enter [stationarity replacement]
  6b. If disagreement: both agents remain; beliefs updated
  7. All agents update local models based on observable signals per information regime
```

**Key resolved properties:**
- **Atomic:** Step 5 runs to completion (agreement or breakdown) before the world advances to t+1. No interleaving of world steps and negotiation rounds.
- **No concurrency:** While aₜ and partner* are negotiating, no other agent is activated. An agent in an ongoing negotiation cannot be simultaneously selected or approached.
- **Stationarity:** Successful agreement triggers immediate replacement of both parties by exact replicas (same type, valuation, cost, δ, and network edges). Population and type distribution remain constant.

### 2.2 Key Open Questions in Timing (see §5)

- **Q1:** Can agents *refuse* to engage in step 4? If so, what are the consequences?
- **Q2:** Is the negotiation in step 5 *atomic* (completes within step t) or *interleaved* (spans multiple t)?
- **Q3:** Can an agent be selected while already in an ongoing negotiation?
- **Q4:** Is selection deterministic (always best neighbor) or stochastic (probabilistic choice)?

### 2.3 Alternative Timing Models

| Model | Description | Theoretical connection |
|---|---|---|
| **Sequential random proposer** (baseline) | One random agent activated per step | Binmore–Rubinstein–Wolinsky (1986) |
| **Simultaneous** | All agents propose simultaneously, then match | Standard competitive equilibrium |
| **Alternating sides** | Odd steps: buyers propose; even steps: sellers propose | Asymmetric bargaining power |
| **Poisson arrivals** | Activation is a Poisson process, continuous time | Search-and-matching (Mortensen–Pissarides) |

---

## 3. Partner Selection Strategies

### 3.1 Taxonomy

Partner selection strategies differ along two key dimensions:
- **Information used:** What does the agent know about each neighbor?
- **Optimization criterion:** What objective is maximized?

#### 3.1.1 Baseline (Non-Strategic)

| Strategy | Rule | Use |
|---|---|---|
| **Random** | Pick uniformly at random from N(aₜ) | Null hypothesis / ZI agent |
| **Round-robin** | Cycle through neighbors in fixed order | Fairness baseline |
| **Most-recent** | Pick the neighbor most recently interacted with | Habit-based |

#### 3.1.2 Greedy / Myopic (k = 1 information)

| Strategy | Rule | Rationale |
|---|---|---|
| **Best-last-offer** | Pick neighbor j whose last offer was most favorable | Use observed history |
| **Highest-surplus** | Pick j who maximizes estimated (vᵦ − cₛ) with them | Maximize pie size |
| **Most-desperate** | Pick j with fewest alternative neighbors (min degree) | Target weakest competitor |
| **Aspiration** | Pick j most likely to meet current target price | Satisficing |

#### 3.1.3 Network-Aware (k ≥ 1 information)

| Strategy | Rule | Rationale |
|---|---|---|
| **Lowest-centrality** | Pick j with smallest betweenness/degree centrality | Exploit poor alternatives |
| **Matching-vulnerable** | Pick j not in maximum matching (indispensable to fewer) | Corominas-Bosch insight |
| **Isolation exploiter** | Pick j whose other neighbors are all currently engaged | Monopolize attention |
| **Best-outside-option** | Pick j that offers best BATNA relative to j's alternatives | Rubinstein–Wolinsky logic |

#### 3.1.4 Forward-Looking (k ≥ 2 information)

| Strategy | Rule | Rationale |
|---|---|---|
| **Sequence planner** | Pick j now, plan which j' to approach next | Multi-step optimization |
| **Cascading pressure** | Pick j whose neighbors are in weak positions | Exploit network cascades |
| **Reputation-based** | Pick j based on their track record with 2nd-degree neighbors | Use indirect signals |

### 3.2 Formal Selection Model

A general parameterized selection rule:

```
score(aₜ, j) = w₁ · surplus_estimate(aₜ, j)
             + w₂ · agreement_prob_estimate(aₜ, j)
             + w₃ · competitor_pressure(j)       ← degree of j
             + w₄ · urgency(aₜ)                  ← aₜ's inventory pressure
             + w₅ · relationship_history(aₜ, j)  ← past outcomes

partner* = argmax_{j ∈ N(aₜ)} score(aₜ, j)
```

Special cases:
- w = (1,0,0,0,0): pure surplus maximization
- w = (0,0,1,0,0): pure competitor exploitation
- w = (0,0,0,0,1): relationship-based (loyalty)

---

## 4. The Approached Partner's Response

### 4.1 Does the Approached Agent Have a Choice?

This is a critical design decision with theoretical implications.

**Option A — Mandatory acceptance:**
Any approached agent must enter negotiation. This simplifies analysis (no strategic refusal) and matches some theoretical models where negotiation is costless.

**Option B — Strategic refusal:**
The approached agent can decline. Reasons to decline:
- Already in ongoing negotiation
- Believes this proposer is unattractive (low expected surplus)
- Waiting for a better proposal from another neighbor

**Option C — Refusal with history:**
Agent can decline but must do so consistently — refusing now affects future interactions (reputation).

**Design implication:** Option B adds a second layer of strategic behavior. The approached agent j runs their own evaluation:

```
accept_approach(j, aₜ) = V(j, aₜ | local_model_k(j)) ≥ ō_j(t)
```

where ō_j(t) is j's current outside option. If the proposer's expected payoff is less than j's outside option, j refuses.

### 4.2 Consequences of Refusal

If j refuses:
- aₜ's activation is wasted (she cannot approach another neighbor in the same step)?
- OR: aₜ can try the next-best neighbor?

**Design implication:** This creates a selection ordering problem. If aₜ can fall back to the second-best neighbor, the selection is not a one-shot decision but a sequential search.

---

## 5. Concurrency: One vs. Multiple Simultaneous Negotiations

### 5.1 Exclusive Engagement Model (One at a time)

An agent can participate in at most one active negotiation at any time. While in a negotiation, they cannot be approached by others (or must decline).

**Advantages:**
- Clean theory (no portfolio effects)
- Simpler implementation
- Consistent with classical Rubinstein (two-person)

**Disadvantages:**
- Agents may be idle for many steps if negotiations are long
- Does not capture multi-sourcing or competitive pressure

### 5.2 Concurrent Negotiations Model

**RESOLVED: Not in scope for initial implementation.** Deferred as a future extension.

Concurrency is architecturally compatible with the platform design (NegMAS supports it via `negmas.concurrent`; under D-E1 it would be a `MarketProtocol` extension, `design/05 §3.1`) but introduces portfolio utility complications and is not needed for the baseline analytical exercise. Will be revisited once the single-negotiation model is established.

---

## 6. Modeling Partner Selection in barnet

### 6.1 Class Design

```python
class PartnerSelectionStrategy(Protocol):
    """
    Interface for all partner selection strategies.
    Plugged into BarnetAgent; called during agent.step().
    """
    def select(
        self,
        agent_id: str,
        neighbors: list[str],
        local_model: LocalModel,       # from Subproject 3
        history: NegotiationHistory,
    ) -> str:
        """Returns the ID of the selected neighbor."""
        ...

class ApproachResponseStrategy(Protocol):
    """
    Interface for the approached agent's decision to accept or refuse.
    """
    def respond(
        self,
        agent_id: str,
        proposer_id: str,
        local_model: LocalModel,
        history: NegotiationHistory,
        outside_option: float,
    ) -> bool:
        """Returns True to accept approach, False to refuse."""
        ...
```

### 6.2 Built-in Implementations

```python
# Baseline
class RandomSelection(PartnerSelectionStrategy): ...
class RoundRobinSelection(PartnerSelectionStrategy): ...

# Greedy
class BestLastOfferSelection(PartnerSelectionStrategy): ...
class HighestSurplusSelection(PartnerSelectionStrategy): ...
class MostDesperate(PartnerSelectionStrategy): ...       # target min-degree neighbor

# Network-aware
class MatchingVulnerableSelection(PartnerSelectionStrategy): ...
class IsolationExploiter(PartnerSelectionStrategy): ...

# Composite (weighted score)
class WeightedScoreSelection(PartnerSelectionStrategy):
    weights: SelectionWeights   # (w1..w5) as in §3.2
```

### 6.3 Integration with BarnetAgent

```python
class BarnetAgent(Agent):
    selection_strategy: PartnerSelectionStrategy
    response_strategy: ApproachResponseStrategy

    def step(self) -> None:
        if self.awi.is_engaged():          # exclusive engagement check
            return
        neighbors = self.awi.available_neighbors()  # not engaged, not exhausted
        if not neighbors:
            return
        partner = self.selection_strategy.select(
            self.id, neighbors, self.local_model, self.history
        )
        self.awi.request_negotiation(partner)

    def respond_to_approach(self, proposer_id: str) -> bool:
        return self.response_strategy.respond(
            self.id, proposer_id, self.local_model,
            self.history, self.awi.outside_option()
        )
```

### 6.4 World-Level Selection Enforcement

```python
class NetworkMarketWorld(World):
    def step(self) -> None:
        # 1. Random activation
        agent = self._random_active_agent()

        # 2. Delegate to agent's selection strategy
        agent.step()   # calls selection + awi.request_negotiation internally

        # 3. Advance any ongoing negotiations by one round (if interleaved mode)
        self._advance_negotiations()

        # 4. Execute completed negotiations
        self._process_completed_negotiations()
```

---

## 7. NegotiationHistory Object

The history is a critical input to both selection and response strategies.

```python
@dataclass
class PairwiseHistory:
    partner_id: str
    n_negotiations: int
    n_agreements: int
    last_agreed_price: float | None
    price_trend: list[float]           # sequence of agreed prices
    last_offers_received: list[float]  # opponent's last N offers
    rounds_to_agreement: list[int]     # speed of past agreements
    last_refusal: int | None           # step when they last refused us

@dataclass
class NegotiationHistory:
    by_partner: dict[str, PairwiseHistory]

    def get(self, partner_id: str) -> PairwiseHistory: ...
    def best_partner(self) -> str: ...
    def agreement_rate(self, partner_id: str) -> float: ...
```

---

## 8. Outside Option Computation

The outside option of agent aₜ at step t is:

```
ō(aₜ, t) = max_{j ∈ N(aₜ) \ {current_partner}} E[V(aₜ, j)]
```

This requires beliefs about V(aₜ, j) for each alternative neighbor — which is exactly what the local model of depth k provides (Subproject 3).

For tractability, we can use the following approximations:
1. **Last-agreed-price proxy:** ō(aₜ) ≈ best surplus from past agreements with other neighbors
2. **Theoretical approximation:** ō(aₜ) ≈ surplus from Rubinstein SPE with average-typed neighbor
3. **Full Bayesian:** integrate over belief distribution about neighbors' types (see Subproject 3)

---

## 9. Key Design Questions (Open)

### Q1: Mandatory vs. Optional Engagement
**RESOLVED (2026-11-25, D-T1):** the receiver can reject the single offer. Rejection ends the step: the proposer does not fall back to another neighbor, and the next step draws a new proposer. *(Original question: can approached agents refuse? If yes, what triggers refusal and what are the fallback rules?)*

### Q2: Atomic vs. Interleaved Negotiation

**RESOLVED:** **Atomic.** Each negotiation runs to completion (agreement or breakdown) within the world step in which it is initiated. "Currently engaged" is therefore not a persistent state — it is transient within a single step. This simplifies the state space and eliminates concurrency at the world level.

### Q3: Stochastic vs. Deterministic Selection
Should selection be a hard argmax (deterministic best) or a softmax (probabilistic with temperature parameter τ)?
- Deterministic: cleaner theory, pure strategy equilibrium
- Stochastic (softmax): models exploration, approximates mixed strategies, smoother convergence

### Q4: Exhaustion — Can an Agent Revisit a Failed Negotiation?
After a failed negotiation with j, can aₜ immediately try j again? Or is j "exhausted" for some cool-down period? *(Open — to be decided.)*

### Q5: Concurrency

**RESOLVED:** **No concurrency.** Exclusive engagement; one active negotiation at a time. Concurrency deferred as a future extension.

Note: since negotiations are atomic (Q2), concurrency is not a concern within a single world step anyway. The no-concurrency rule simply means aₜ cannot initiate a *new* negotiation in the same step it just completed one — each world step activates exactly one agent and runs at most one negotiation.

### Q6: Market Exit / Stationarity

**RESOLVED:** **Stationary market.** When a buyer–seller pair reaches agreement:
- Both exit the market.
- Both are **immediately replaced by exact replicas**: same role, same valuation/cost (drawn from the same individual distribution, or identical if deterministic), same δ, same network edges.
- Population sizes |B| and |S| are invariant.
- The type distribution across the population is stationary.

This is the modeling device used to study the **steady-state** distribution of prices and outcomes, analogous to the stationary equilibrium in search-and-matching models. It ensures the simulation converges to a well-defined stationary distribution rather than a degenerate end-state.

---

## 10. Relationship to Other Subprojects

- **← Subproject 1 (Bilateral Negotiation):** The outcome of BilateralSAO feeds back into the history and outside option estimates that drive selection in the next steps.
- **→ Subproject 3 (Bounded Rationality):** The selection strategy uses only the local model of depth k. The quality of the selection decision degrades gracefully as k decreases.

---

## 11. Breakdown Cost Effects on Partner Selection

**RESOLVED:** A configurable breakdown cost (see Subproject 1, §8) interacts with partner selection in important ways:

- **Selection criterion:** The expected value V(aₜ, j) used to rank partners must account for the probability of breakdown and its cost:

  ```
  V(aₜ, j) = π(aₜ,j) · [surplus_if_agree(aₜ,j) − 0]
            + (1 − π(aₜ,j)) · [0 − breakdown_cost]
  ```

  where π(aₜ, j) is the estimated agreement probability. Under a positive breakdown cost, agents have an additional incentive to target partners with whom agreement is likely, not merely those offering the highest potential surplus.

- **Research implication:** Breakdown costs can make "safe" partners (reliable, low-friction) preferred over "high-value" partners (potentially high surplus but risky). This creates a tension between surplus maximization and risk aversion in partner selection.

- **Interaction with k:** At k=0, agents cannot estimate π(aₜ,j) and cannot factor breakdown risk into selection. At k=1, agents can use past disagreement rates per partner. At k=2, agents can infer π(aₜ,j) from the opponent's structural alternatives.

---

## 12. Open Literature Connections

- Talamàs (2018/2019) — "Price Dispersion in Stationary Networked Markets." *Games and Economic Behavior* 115, 247–264. **[Primary anchor]**
- Sadler (2015) — "Network Games with Incomplete Information Played by 'Bayesian' Players." **[Primary anchor — see README]**
- Rubinstein & Wolinsky (1985) — "Equilibrium in a market with sequential bargaining." *Econometrica.*
- Gale (1986) — "Bargaining and competition Part I: Characterization." *Econometrica.*
- Corominas-Bosch (2004) — "Bargaining in a network of buyers and sellers." *JET.*
- Abreu & Manea (2012) — "Bargaining and efficiency in networks." *JET.*
- Manea (2011) — "Bargaining in stationary networks." *AER.*
- Elliott (2015) — "Inefficiencies in networked markets." *AER.*
