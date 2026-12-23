# Design Subproject 3: Bounded Rationality and Local Models
**Depth-k Network Views and Information/Beliefs Architecture**

*Status: Design — partially resolved (2026-03-23). §1.0 rewritten and §1.4 added on 2026-11-25 after reading Sadler. D-S1 to D-S5 were all decided 2026-11-25 (`design/README.md`).*

> **2026-11-25, D-T3:** the baseline is complete information. §§2–4 below (beliefs over private reservation values, belief-update rules) apply to the **later incomplete-information extension**. Under the baseline, the depth-$k$ agent is specified in §1.4.

---

## 1. Theoretical Foundations

### 1.0 Primary Anchor: Sadler (2015) and Local Bayesian Equilibrium

*Rewritten 2026-11-25 from the primary sources:*
- Sadler, "Complex Networks and Local Bayesian Equilibrium" (SSRN 2624866, "LBE paper");
- Sadler (2015), NYU dissertation (ch. 3 = the LBE paper; ch. 5 = LBE in a dynamic game);
- Sadler (2014), on bounded rationality in networks.

The earlier summary here was partly wrong. §1.0.3 lists the corrections.

#### 1.0.1 What Sadler defines

**Type games** (LBE paper §2.1).
- A player's decision problem involves only her **neighbors** $N_\theta$, the players whose actions affect her payoff.
- She classifies people into **types** $\theta\in\Theta$. A type is a *prototype decision problem*:

$$G_\theta=\{N_\theta,\ S,\ \Omega_\theta,\ F_\theta,\ U_\theta\}$$

  - $N_\theta$: neighbors;
  - $S$: common action set;
  - $\Omega_\theta$: the states she models;
  - $F_\theta$: her beliefs, a joint distribution over states and the tuple of **neighbors' types**;
  - $U_\theta$: payoffs, which depend on the state, her action and her neighbors' actions.
- A strategy profile is a map $\sigma:\Theta\to S$. Type $\theta$'s payoff from $s$ is

$$u(\theta,\sigma,s)=\mathbb E_{F_\theta}\big[U_\theta(\omega,\sigma(t_{N_\theta}),s)\big].$$

**Definition (LBE).** $\sigma$ is a local Bayesian equilibrium if $u(\theta,\sigma,\sigma(\theta))\ge u(\theta,\sigma,s)$ for all $\theta$ and all $s$. Equivalently, it is a Nash equilibrium of the game whose *players are the types*.

**Theorem 1 (existence).** If $S$ and $\Theta$ are finite, an LBE exists in mixed strategies. This is the only general existence result. It is just Nash's theorem.

**Beliefs are primitives.**
- $F_\theta$ is part of the data. It need not be correct, and it need not be derived from the true network.
- §4 examines common priors at two levels:
  - *Thm 3:* a common prior *within* local models holds iff players believe they are in a complete network.
  - *Thm 4:* a common prior over *type networks* places essentially **no restriction** on local beliefs.
- Local disagreement can therefore be a "correct" reflection of network structure.

**Locality** (§2.3).
- A model is $k$-local if it requires no beliefs about players more than $k$ links away.
- *Def. 2:* the $k$-local neighborhood is the **tree unravelling** of the type network to depth $k$. Overlaps and cycles are invisible: "any neighborhood around a player is observationally equivalent to a tree network."
- Beliefs are *explicitly* defined only over **direct neighbors' types**. Beliefs about further players exist only *implicitly*, through neighbors' types. The hierarchy is incomplete: "beliefs about her neighbors' beliefs about their neighbors", but "no distinct beliefs about her neighbors' neighbors".
- So depth $k$ is **not a parameter of the definition**. It enters through how much of the neighborhood a type encodes.

**Dynamics** (§2.3, Thm 2; dissertation ch. 5).
- **Thm 2.** In repeated play, a player can distinguish $k$-local neighborhoods at time $k$. Histories therefore carry information from ever further away, and "local models are incompatible with dynamically consistent beliefs."
- **Sadler's remedy: bounded memory.**
  - A player who recalls only $k-1$ periods can hold a consistent $k$-local model.
  - In ch. 5, strategies depend only on (degree, current belief). Beliefs about neighbors are "given and immutable", like priors.
  - Players do not infer anything from neighbors' choices, a cursed-equilibrium flavor.

**Caveat (LBE paper §5).** "Prices… depend upon the aggregate actions of all individuals who participate in the relevant market… In its current formulation, local Bayesian equilibrium does not permit [combining local reasoning with aggregate statistics]." This bears directly on barnet (§1.4, D-S4).

#### 1.0.2 What this means for barnet

- LBE supplies a *language*: types as local models, with best responses to beliefs about neighbors' types. It supplies **no off-the-shelf theory for bargaining**: there is no existence result beyond finite games, no uniqueness, and no limit result.
- barnet's depth-$k$ agents must be *built* as an instance of the framework. §1.4 proposes how.

#### 1.0.3 Corrections to the earlier text

| Earlier claim | Status |
|---|---|
| "LBE → BNE as $k\to\infty$" (also in `design/README.md`) | **Not in Sadler.** His definition has no $k$. For barnet it is an open question. |
| "Within the local model agents hold correct beliefs" | **No.** $F_\theta$ is a primitive and may be misspecified. Correct beliefs are a modeling *choice*. |
| "LBE is a fixed point: each agent's local model is consistent with equilibrium strategies of agents within their neighborhood" | Partly. Equilibrium means each *type* best-responds to $\sigma$ given $F_\theta$. Nothing requires $F_\theta$ to match the realized neighborhood. |
| `design/01 §1.0` credits Sadler with the Katz–Bonacich BNE characterization | **Wrong.** That is de Martí & Zenou (2015) (fixed). |
| §5.3: "$k=\infty$ ≡ standard Rubinstein SPE" | Under D-T1 the $k=\infty$ benchmark is **Talamàs's SPE** (`design/04`). |

**Related Sadler publications:** Sadler (2020), "Diffusion Games," *AER* 110(1), 225–270 (dissertation ch. 4). Root & Sadler (2025), "A Theory of Network Games Part I: Utility Representations," working paper.

### 1.1 Bounded Rationality and Local Knowledge

Standard bargaining theory assumes agents have full knowledge of the network structure, all agents' types, and the full game tree. This is epistemically unrealistic for large networks. barnet models bounded rationality through **depth-k network awareness**: each agent aᵢ forms a model of the world restricted to the subgraph induced by all agents within k hops.

Formally, define the k-neighborhood of agent i as:

```
N_k(i) = { j ∈ V : d(i, j) ≤ k }
```

where d(i,j) is the shortest path distance in the network. Agent i's **local model** L_k(i) is a representation of:
1. The subgraph G[N_k(i)] (network structure within k hops)
2. Observable attributes of agents in N_k(i)
3. Beliefs about *unobservable* attributes of agents in N_k(i)
4. Awareness that agents beyond k hops exist but are unknown

This framework is inspired by several strands of bounded rationality theory:

**Level-k reasoning (Nagel 1995; Stahl–Wilson 1994):** In game theory, depth-k thinkers reason k steps about their opponents' reasoning. Here, k instead bounds *network awareness* rather than reasoning depth — a distinct but complementary notion.

**Partially observable Markov games:** Each agent observes only a partial view of the state space; our k-depth model is a specific, graph-structured form of partial observability.

**Local rationality in networks (Galeotti et al. 2010):** "Who You Know Is Who You Are" — how network position and local neighborhood shape strategic decisions.

### 1.2 What k = 0, 1, 2, ∞ Mean

| Depth | What the agent knows | Strategic implications |
|---|---|---|
| k = 0 | Only own type, valuation, reservation value | Cannot select strategically; selection is random-equivalent |
| k = 1 | Own info + direct neighbors' observable attributes + offers received | Can compare neighbors; select based on offers and degree |
| k = 2 | k=1 info + neighbors' neighbors | Can reason about neighbors' alternatives; assess their outside options |
| k = 3 | k=2 info + extended neighborhood | Can identify network bottlenecks; exploit isolation |
| k = ∞ | Full network | Fully rational benchmark |

**Critical threshold:** In a bipartite network, k=2 is the minimum depth needed to assess a direct neighbor's alternatives (their other connections). This suggests k=2 may be a qualitatively important threshold.

### 1.4 Proposed formalization: depth-$k$ agents in Talamàs's market

*Status: recommendation (2026-11-25), for Antonio to decide (D-S1 to D-S5 below). This applies to the complete-information baseline (D-T3) with Talamàs's protocol (D-T1).*

**Why locality bites in this market.**
- At $k=\infty$, agent $i$'s payoff-relevant objects are her neighbors' cutoffs $\rho_j$ (`design/04 §2.3`).
- Those cutoffs solve a fixed point that runs through the whole network:

$$\rho_b=(1-\chi)v_b+\chi\min\{v_b,\min_{s\in N(b)}\rho_s\},$$

and symmetrically for sellers.
- A depth-$k$ agent sees only part of that system. The modeling question is what she assumes at its edge.

**Two levels of model.**

**(L1) Local Talamàs agent** (proposed simulator baseline).
- Agent $i$ takes her local model to be the market $L_k(i)$, which contains:
  - the network $G[N_k(i)]$ and the types in it, all observable under D-T3;
  - a **boundary rule** for agents at distance exactly $k$, whose other links she cannot see.
- She solves Talamàs's cutoff system on that market with the **true $\chi$**, which needs $\delta$ and $n$ (D-S4). This gives local estimates $\hat\rho^{(i)}$.
- **Proposer:** offer $\hat\rho^{(i)}_j$ to $j\in\arg\min_{j\in N(i)}\hat\rho^{(i)}_j$ (buyer; mirror image for a seller).
- **Receiver:** accept iff the offer is at least as good as her own $\hat\rho^{(i)}_i$.
- **Consistency:** $k=\infty$ reproduces `FullyRationalAgent` exactly.
- **What L1 is.** A *Sadler-style type* with point beliefs: the type is the local model, and beliefs about the outside are fixed by the boundary rule. It is **not** a full LBE, because $i$ predicts $j$'s acceptance from $i$'s own model rather than from $j$'s.

**(L2) LBE proper** (analytical object, for later).
- Types: $\theta_i$ = $i$'s depth-$k$ local model.
- Beliefs: $F_{\theta_i}$ is a distribution over each neighbor $j$'s type. $j$'s model reaches one layer further than $i$ can see, so $F$ is a prior over that unseen layer, e.g. from $F_b$, $F_s$ and a degree distribution.
- Strategies: $\sigma$ maps a type to a receiver choice, an offer and an acceptance rule.
- Equilibrium: each type best-responds in the stationary game, using **history-independent (stationary) strategies**. This is Sadler's bounded-memory remedy for Thm 2.
- Proposers now shade offers against uncertainty about the receiver's threshold. That is a second channel of dispersion and inefficiency, through rejections.

**How fast local cutoffs approach the benchmark.** Whether L1 cutoffs approach Talamàs's as $k$ grows, at what rate, and on what scale is open. Each cutoff equation is $\chi$-Lipschitz in the neighbors' cutoffs, which suggests the scale $x=k(1-\delta)n$ (with common $\delta$, $\chi^k\approx e^{-x}$ when $(1-\delta)n$ is small); barnet's collapse test (`barnet.analysis.collapse`) checks whether a metric depends on $k$, $\delta$ and $n$ only through $x$.

**Decisions** (2026-11-25): All adopted (`design/README.md`). D-S1 keeps the tree unravelling as a secondary option. D-S2 uses truncation as the baseline, with the prior and pessimistic rules as compared variants. D-S4 carries a note on large-market limits. The explanation and example below were written for D-S2.

**D-S2 explained: the boundary problem.**
- *The problem.* A depth-$k$ agent $i$ sees everyone within $k$ hops and how they are linked to each other. For an agent $x$ at distance exactly $k$, $i$ sees $x$'s type but **not $x$'s links to agents at distance $k+1$**. Yet $x$'s cutoff depends on those unseen partners. To solve the cutoff equations on her local model, $i$ must *assume something* about the cutoffs of agents on the edge of her view. The boundary rule is that assumption.
- *The options:*
  - **Truncation.** Edge agents have no partners beyond those $i$ can see. Nothing is assumed about the unseen part. This is equivalent to running Talamàs's solver on $G[N_k(i)]$ as if it were the whole market.
  - **Prior.** Edge agents have unseen partners of "typical" quality. The unseen partner is replaced by a stand-in whose cutoff comes from a prior (e.g. from $F_b,F_s$ and a degree distribution). This is closer to Sadler's L2.
  - **Pessimistic or optimistic.** Edge agents have no gains from trade at all ($\rho_x=v_x$ or $c_x$), or the most favorable conceivable ones. These are bounding cases.
- *Worked example:* Market W (`design/04 §2.9`), $\delta=0.98$, buyer $b_3$ at $k=1$. $b_3$ sees $s_1$ (cost 0) and $s_2$ (cost 20), but not that $s_1$ can also sell to $b_1$ (value 100), nor that $s_2$ can sell to $b_2$.

| | $\hat\rho_{s_1}$ | $\hat\rho_{s_2}$ | $b_3$ approaches | outcome |
|---|---|---|---|---|
| True cutoffs ($k=\infty$) | 47.6 | 39.0 | $s_2$ at 39.0 | accepted |
| Truncation | 23.8 | 25.6 | $s_1$ at 23.8 | rejected ($s_1$ needs 47.6) |
| Prior (unseen buyer's cutoff 45) | 40.8 | 42.7 | $s_1$ at 40.8 | rejected |
| *Prior as adopted (values on [40, 100]: stand-in value 70, a free leaf)* | 33.3 | 43.8 | $s_1$ at 33.3 | rejected |
| Pessimistic ($\rho_x=c_x$) | 0 | 20 | $s_1$ at 0 | rejected |

  *Note (2026-11-26):* the third row is illustrative, with a fixed stand-in cutoff of 45. The adopted prior rule (decided by Antonio, 2026-11-26) gives each edge agent with u unseen links one stand-in, a free leaf whose type is the expected best of u prior draws; the fourth row is that rule.

  At $k=2$, $b_3$ sees $b_1$ and $b_2$, which here is the whole market, and gets the true cutoffs. In every $k=1$ rule above, $b_3$ chooses the wrong seller. The rules differ in **how wrong** her price is, and therefore in how strongly a boundedly rational agent misjudges outside options.
- *Choosing a rule involves two related sub-questions.*
  1. **Degree visibility.** Does $i$ see *how many* links edge agents have, even if not to whom? The old §1.2 table says $k=1$ agents know $\deg(j)$. If so, truncation ignores information the agent has, and the prior rule uses it.
  2. **Bias direction.** This is an object of study, not an assumption. The earlier statement here, that truncation always makes edge agents look weaker, was imprecise.

*Original recommendation table:*

| # | Question | Recommendation |
|---|---|---|
| D-S1 | Local network: induced subgraph $G[N_k(i)]$, or Sadler's tree unravelling? | **Induced subgraph** (keeps the existing $L_k(i)$ spec, and agents can see who is linked within $k$ hops under D-T3). Tree unravelling as a Sadler-faithful variant. *Sketch:* at $k=\infty$ both should give Talamàs's cutoffs, since the unique fixed point lifts to the universal cover. |
| D-S2 | Boundary rule for distance-$k$ agents | **Truncation**: they keep only their edges inside $N_k(i)$. It is parameter-free and is "no inference beyond the horizon". Variants: a prior-based boundary (L2 flavor: unseen partners drawn from $F_b,F_s$ and a degree distribution), or a pessimistic boundary (cutoff = own value/cost). |
| D-S3 | Simulated agent: L1 or L2? | **L1 first** (deterministic, cheap, nests the $k=\infty$ agent). L2 later, via best-response iteration over types. |
| D-S4 | Is $n$ (equivalently, proposer probability $q=1/n$) known? | **Yes, public**, like $\delta$ (rules of the game). This addresses Sadler's aggregate-statistics caveat. Otherwise $\chi$ is unknown to a depth-$k$ agent. |
| D-S5 | Memory and learning | Baseline: **stationary strategies** that do not condition on history, so local models stay local (Thm 2). Learning from observed prices or rejections, which leaks information from beyond $k$, is an extension tied to the information regime $I$. |

---

## 2. The Local Model Object

### 2.1 Structure

```python
@dataclass
class AgentView:
    """Agent i's model of agent j, at some depth d from i."""
    agent_id: str
    role: Literal["buyer", "seller"]
    depth: int                             # hops from i

    # Observable by all (public information)
    degree: int                            # number of connections
    neighbors: list[str]                   # IDs of j's neighbors (if d < k)

    # Observable at k=1 (direct interaction)
    last_offer: float | None               # most recent offer j made to i
    offers_history: list[float]            # all past offers j made to i
    is_engaged: bool                       # is j currently in a negotiation?

    # Inferred / believed (private information — see §3)
    believed_reservation: Distribution     # belief about j's reservation price
    believed_valuation: Distribution       # belief about j's valuation (if buyer)
    believed_discount: Distribution        # belief about j's discount factor δ

@dataclass
class LocalModel:
    """Agent i's k-depth view of the network."""
    self_id: str
    depth: int                             # k value of this agent
    nodes: dict[str, AgentView]            # all agents within k hops
    edges: set[tuple[str, str]]            # edges within the k-subgraph
    step: int                              # world step when last updated

    def neighbors(self) -> list[str]:
        """Direct neighbors (depth=1 nodes)."""
        return [v.agent_id for v in self.nodes.values() if v.depth == 1]

    def get(self, agent_id: str) -> AgentView | None: ...

    def outside_option_estimate(self, neighbor_id: str) -> float:
        """Estimate the outside option of a direct neighbor, using k≥2 info."""
        ...

    def own_outside_option(self) -> float:
        """Best estimated payoff from alternative neighbors."""
        ...
```

### 2.2 What Each Depth Level Reveals

**k = 1 (direct neighbors):**
- Network: I know who my neighbors are and their degree
- Observable: Their offers to me; whether they're currently engaged
- Believed: Their reservation value (inferred from their offers via Bayesian update)

**k = 2 (neighbors' neighbors):**
- Network: I know my neighbors' neighbor list (their alternatives)
- Observable: Outcomes of my neighbors' other negotiations (prices, agreements) IF public
- Believed: Rough estimates of my neighbors' valuations via their behavior with others

**k = 3 and beyond:**
- Network: Extended topology; identify hubs and bridges
- Observable: Increasingly indirect signals
- Useful for: Identifying own structural position; detecting market power imbalances

---

## 3. Information Architecture

### 3.1 Three-Tier Information Model

We distinguish three tiers of information:

**Tier 1 — Structural Information (always public):**
- Network topology: who is connected to whom
- Agent roles: buyer or seller
- Active/inactive status: is an agent currently engaged in negotiation?

**Tier 2 — Behavioral Signals (observable within k=1 or as configured):**
- Offers exchanged during a negotiation (to the counterpart only by default)
- Completed agreement prices (may be public or private — a design choice)
- Time taken to reach agreement / breakdown
- Whether an agent accepted or rejected a proposal

**Tier 3 — Private Information (never directly observable):**
- Reservation prices / production costs (cₛ)
- Valuations (vᵦ)
- Discount factors (δ)
- Planned partner sequence

### 3.2 Information Visibility Configurations

The platform should support multiple **information regimes** as a research parameter:

| Regime | Tier 2 visibility | Research question |
|---|---|---|
| **Private outcomes** | Only parties to a trade see its price | How does information opacity affect convergence? |
| **Public outcomes** | All agents see all agreement prices | Price transparency and market efficiency |
| **Neighborhood outcomes** | Agents within k=1 of a trade see its price | Network as information propagation channel |
| **Noisy outcomes** | Price observed with Gaussian noise σ | Robustness to information noise |
| **Delayed outcomes** | Price visible after lag τ steps | Information lag effects |

**Design implication:** The `InformationRegime` is a world-level configuration parameter, not agent-level. It determines what signals the `DataCollector` propagates to agents after each negotiation.

### 3.3 Formal Information Architecture Class

```python
class InformationRegime(BaseModel):
    """World-level configuration for information flows."""

    # What structural information is public?
    topology_public: bool = True           # all agents know the full graph
    roles_public: bool = True              # buyer/seller roles are public
    engagement_status_public: bool = True  # can others see who's negotiating?

    # What happens to negotiation outcomes?
    outcome_visibility: Literal[
        "private",       # only the two parties
        "neighborhood", # parties + their k=1 neighbors
        "public",        # all agents
        "noisy_public",  # public but with noise
        "delayed",       # public but after a lag
    ] = "neighborhood"
    outcome_noise_std: float = 0.0        # if noisy_public
    outcome_delay: int = 0                # if delayed (in world steps)

    # What do agents observe about offers during negotiation?
    offers_visible_to_opponent: bool = True  # standard SAO
    offers_visible_to_network: bool = False  # usually private

    # What do k=2 agents observe?
    second_hop_outcomes: bool = False      # can agents 2 hops away observe outcomes?
    second_hop_engagement: bool = True     # can agents 2 hops away see who's engaged?
```

---

## 4. Beliefs Architecture

### 4.1 What Must Agents Believe?

For a buyer B negotiating with seller S, B cannot directly observe:
- S's reservation price rₛ (cost)
- S's discount factor δₛ
- S's outside option ōₛ

B must form *beliefs* about these. The beliefs determine:
1. What offer to make (Subproject 1)
2. Whether to continue negotiating or seek a different partner (Subproject 2)
3. Whether to accept an incoming offer

### 4.2 Belief Representation

**Option A — Point estimates:**
Agent holds a single scalar estimate for each unknown parameter.
```python
believed_reservation_s: float   # single best guess
believed_discount_s: float
```
Simple, but doesn't capture uncertainty.

**Option B — Interval beliefs:**
Agent holds [low, high] bounds.
```python
believed_reservation_s: tuple[float, float]  # (lower_bound, upper_bound)
```
Consistent with Walrasian tâtonnement intuition (price converges inside the interval).

**Option C — Distributional beliefs (Bayesian):**
Agent holds a probability distribution over the unknown.
```python
believed_reservation_s: Distribution  # e.g., Beta(α, β) or Gaussian(μ, σ²)
```
Most principled; allows Bayesian updating; most computationally expensive.

**Option D — No beliefs / rule-based:**
Agents use heuristics that don't require explicit beliefs (e.g., "concede X% per round regardless"). This is the ZI-agent limiting case.

**Design implication:** The `AgentView.believed_reservation` field above uses `Distribution`, allowing all four representations (a point estimate is a degenerate distribution; an interval is a Uniform).

### 4.3 Prior Beliefs

Before any interaction, agents must have a prior. Options:

| Prior | Description | Rationale |
|---|---|---|
| **Uniform** | U[0,1] over the full price range | Maximum ignorance (Laplace) |
| **Role-informed** | U[0, p_mid] for sellers; U[p_mid, 1] for buyers | Know own role implies others have complementary role |
| **Degree-informed** | Shift prior based on neighbor's degree | Network-aware prior (higher degree → stronger outside options) |
| **Empirical** | Based on global price history if public | Only meaningful if global outcomes are observable |

### 4.4 Belief Update Rules

After observing an offer p̃ from agent j:

**Heuristic update (non-Bayesian):**
- If j is a seller and offers price p̃, infer rₛ ≤ p̃ (ZOPA lower bound)
- If j is a buyer and offers price p̃, infer vᵦ ≥ p̃ (ZOPA upper bound)
- Update interval: `believed_reservation_s = [believed_reservation_s.low, min(believed_reservation_s.high, p̃)]`

This is the standard inference used in experimental economics (e.g., Bayesian learning in bargaining).

**Bayesian update (distributional):**
If prior on rₛ is Beta(α, β) and agent observes offer p̃:
- Likelihood: P(offer p̃ | rₛ) ∝ f(p̃; rₛ) based on strategy model
- Posterior: update via Bayes rule

This requires a model of the opponent's strategy (i.e., beliefs about beliefs — the "recursive" problem).

**Simplified Bayesian (conjugate prior):**
Assume rₛ ~ Uniform[0, 1]. Upon observing offer p̃ ≤ p̂ (maximum offered so far), update to rₛ ~ Uniform[0, p̃]. This is tractable and captures the key insight.

**NegMAS integration** *(2026-11-25: only via the optional adapter, D-E2; core beliefs go through the `BeliefModel` extension point, `design/05 §3.1`)*: The `negmas.models.acceptance.AdaptiveDiscreteAcceptanceModel` and `UncertainOpponentModel` implement some of these ideas and should be used/extended rather than reimplemented.

---

## 5. Homogeneous vs. Heterogeneous k

### 5.1 Homogeneous k (All Agents Same Depth)

All agents have the same k parameter. k is a global research parameter.

**Research questions:**
- As k increases from 0 to ∞, how do outcomes change?
- Is there a "phase transition" in market efficiency at some k*?
- Does k affect convergence speed more than it affects final prices?

**Implementation:** k is a parameter of `ExperimentConfig`; all agent instances are created with the same k.

### 5.2 Heterogeneous k (Agent-Specific Depth)

Each agent i has their own kᵢ, drawn from a distribution or assigned by rule.

**Modeling dimensions:**
- **Role-based heterogeneity:** All buyers have k=2, all sellers have k=1 (or vice versa)
- **Degree-based heterogeneity:** Higher-degree agents have larger k (more information to process)
- **Random heterogeneity:** kᵢ ~ P(k) (e.g., Uniform{1,2,3} or Geometric)
- **Endogenous heterogeneity:** kᵢ is chosen optimally given some cost of information processing

**Research questions:**
- Is having a larger k always advantageous? Or can information overload hurt?
- What happens when k is correlated with network position (hubs know more)?
- Can we identify empirically what k agents "behave as if" they have?

**Implementation:** k is an attribute of each agent, part of `AgentConfig`. The `LocalModel` is constructed with the agent's own k.

### 5.3 k as a Research Lever

k connects bounded rationality to specific economic predictions:

| k value | Equivalent to | Economic model |
|---|---|---|
| 0 | Complete ignorance | Zero-intelligence agents (Gode–Sunder 1993) |
| 1 | Local information only | Matching with type uncertainty |
| 2 | Neighbor alternatives known | Rubinstein–Wolinsky outside options |
| ∞ | Full information | Talamàs (2019) SPE (`design/04`; D-T1) |

By varying k in a controlled experiment, we can trace the transition from zero-intelligence to fully rational outcomes.

---

## 6. LocalModel Update and Propagation

### 6.1 When Is the Local Model Updated?

```
At each world step t:
  1. Structural update: refresh topology within k hops (if network is static, only once)
  2. Engagement status update: observe who is currently in negotiation
  3. Outcome signal update: receive negotiation outcome signals per InformationRegime
  4. Belief update: apply update rule to new signals
  5. Depth propagation: for k≥2, propagate signals through neighborhood
```

### 6.2 Depth-2 Signal Propagation

If agent i has k=2 and observes that neighbor j reached an agreement at price p with neighbor l (j's neighbor), then i can infer:
- j's outside option is approximately p (or better)
- This raises the effective reservation price i will face when negotiating with j

This propagation logic is key for k≥2 strategies and is the mechanism by which network structure affects individual bargaining outcomes.

### 6.3 Implementation

```python
class LocalModel:
    def update(
        self,
        world_step: int,
        structural_signals: TopologyUpdate,
        engagement_signals: dict[str, bool],
        outcome_signals: list[OutcomeSignal],
    ) -> None:
        self._update_topology(structural_signals)
        self._update_engagement(engagement_signals)
        self._update_from_outcomes(outcome_signals)
        self._propagate_beliefs()              # depth≥2 propagation

    def _propagate_beliefs(self) -> None:
        """Propagate k=2 signals: update beliefs about depth-1 nodes
        based on outcomes observed at depth-2 nodes."""
        for neighbor in self.neighbors():
            view = self.nodes[neighbor]
            # Revise outside option estimate for `neighbor`
            # based on what we know about their other connections
            view.believed_outside_option = self._estimate_outside_option(neighbor)
```

---

## 7. The Information/Beliefs Architecture Matrix

The full configuration space is the cross product of:

```
InformationRegime × BeliefRepresentation × BeliefUpdateRule × k_distribution
```

For research, we propose the following **canonical configurations** as named scenarios:

| Name | k | Belief repr | Update rule | Info regime | Description |
|---|---|---|---|---|---|
| `zero_intelligence` | 0 | none | none | public | Pure ZI baseline |
| `local_greedy` | 1 | interval | heuristic | private | Standard local bargaining |
| `local_bayesian` | 1 | distributional | Bayesian | private | Bayesian learning |
| `two_hop_rational` | 2 | distributional | Bayesian | neighborhood | Outside-option-aware |
| `full_rational` | ∞ | point | exact | public | Theoretical benchmark |
| `heterogeneous_k` | varies | interval | heuristic | neighborhood | Research config |

---

## 8. Key Design Questions (Open)

### Q1: What Is the Prior on Reservation Values?

**RESOLVED:** Prior type is a **configuration parameter**. The platform will support all three options, selectable via `ExperimentConfig`:
- (a) Uniform / common-knowledge prior
- (b) Role-based prior (buyers/sellers know their own side's distribution)
- (c) Empirically calibrated (from observed market outcomes)

This allows controlled comparison across prior types in a single experiment sweep.

### Q2: Are Discount Factors Observable?

**RESOLVED (initial phase):** Discount factors δ are **observable and common knowledge** in the baseline model. This enables clean comparison with the analytical Rubinstein SPE and supports the parallel analytical research program.

**Future extension:** δ can be incorporated into the information/beliefs structure as an additional unknown — modeled as a belief distribution updated from the speed and pattern of concessions — once the baseline is established.

### Q3: How Does k=2 Information Reach the Agent?

Two sub-options:
- (a) Agents learn directly from the world (environment broadcasts within k hops)
- (b) Agents learn by asking their neighbors (information is exchanged actively, with possible strategic distortion)
- Option (b) introduces cheap talk / information verifiability issues.

### Q4: Is k Privately Known or Public?

**RESOLVED (initial phase):** k is **publicly known** — the rules of the game (including each agent's depth) are common knowledge. This keeps the model consistent with the parallel analytical treatment.

**Future extension:** Private k introduces strategic exploitation (a k=2 agent could exploit a k=1 opponent who doesn't model them at depth 2). This is a natural follow-on research question once the public-k baseline is established.

### Q5: Belief About Beliefs (Epistemic Depth)

Should agents have beliefs about *others' beliefs* (i.e., higher-order beliefs)? This is related to but distinct from k:
- k bounds *network awareness* (how far they see)
- Epistemic depth bounds *reasoning depth* (how many steps of "I think you think I think...")

For initial implementation, we propose separating these: k controls network awareness; all agents assume opponents have the same k as themselves (i.e., no strategic meta-reasoning about others' k values), unless configured otherwise.

### Q6: Cost of Information Processing

Should there be a cost to large k? Options:
- (a) No cost (k is free, just a constraint on what's observed)
- (b) Computational cost modeled as processing delay
- (c) Monetary cost (agents pay for information, e.g., market data fees)

This determines whether endogenous k choice is feasible.

---

## 9. Relationship to Other Subprojects

- **← Subproject 1 (Bilateral Negotiation):** Agents' beliefs about the opponent's reservation value and discount factor directly inform their offer-making strategy (e.g., via the Rubinstein SPE formula as a target). The mechanism doesn't change; the strategy does.
- **← Subproject 2 (Partner Selection):** Partner selection quality is bounded by k. At k=0, selection is uninformed (random). At k=1, agents can compare neighbors by observed offers. At k=2, agents can compare neighbors by their structural alternatives.
- **→ Data collection:** The primary research output is the *effect of k on outcomes*. We track: efficiency (relative to SPE), convergence speed, price variance, and welfare distribution — all as functions of k.

---

## 10. Open Literature Connections

- Rubinstein (1998) — *Modeling Bounded Rationality.* MIT Press.
- Nagel (1995) — "Unraveling in guessing games." *AER.* [Level-k reasoning]
- Galeotti et al. (2010) — "Network games." *Review of Economic Studies.*
- Gode & Sunder (1993) — "Allocative efficiency of markets with zero-intelligence traders." *JPE.* [k=0 baseline]
- Camerer, Ho & Chong (2004) — "A cognitive hierarchy model of games." *QJE.* [Cognitive hierarchy]
- Elliott (2015) — "Inefficiencies in networked markets." *AER.*
- Manea (2011) — "Bargaining in stationary networks." *AER.*
- Fudenberg & Tirole (1991) — *Game Theory,* Ch. 10. [Bargaining foundations]
