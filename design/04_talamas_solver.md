# Design Subproject 4: Talamàs Solver
**Computing Full-Rationality Equilibrium as a Simulation Benchmark**

*Status: implemented in Phase 2 (2026-11-25), see §4. Decisions D-T1 to D-T5 (§3.2) were adopted by Antonio on 2026-11-25 and are recorded in `design/README.md`.*

*Sources: Talamàs (2018) working paper (WP). The published GEB (2019) version has the same numbering and content for everything cited here. Talamàs (2017) dissertation, ch. 2, provides the finite-δ "Algorithm A" and the heterogeneous-discounting equations. Ch. 3 of the dissertation is an earlier version of the WP.*

---

## 1. Purpose and Role in the Platform

The Talamàs solver computes the **full-rationality equilibrium** ($k=\infty$) of the networked bargaining market in:

> Talamàs (2018/2019), "Price Dispersion in Stationary Networked Markets." *Games and Economic Behavior* 115, 247–264.

This equilibrium is the essentially unique **subgame-perfect equilibrium of a complete-information game** (§2.1). It is not a BNE, so it is the $k\to\infty$ limit of barnet's LBE only if barnet's baseline is also complete-information. See D-T3.

The solver is **not a bargaining agent** and does not take part in the simulated market. It is an **analytical oracle**: it takes the market structure as input and returns the theoretical equilibrium. It has four roles in the platform:

1. **Primary benchmark.** The solver's stationary price distribution $P(G,\infty)$ is the reference for simulations at finite $k$. The dispersion gap is $\Delta(k)=\operatorname{Var}(P(G,k))-\operatorname{Var}(P(G,\infty))$.
2. **Submarket decomposition.** The solver identifies the submarkets: components of the (limit) preferred-partner network, with the law of one price holding within each as $\delta\to1$. Simulation dispersion can then be stratified by submarket.
3. **Fully rational agent strategy.** The solver output defines a `FullyRationalAgent` that plays the exact equilibrium strategy.
4. **Validation.** A population of `FullyRationalAgent`s must reproduce the solver's prices. This holds because the baseline world protocol is Talamàs's protocol (D-T1, adopted).

---

## 2. What Talamàs Proves

### 2.1 The game $\Gamma(\mathcal M,\delta)$ (WP §1)

- **Market** $\mathcal M=(N,v,c,g)$. There is a finite set of buyer *types* $B$ and seller *types* $S$, with $N=B\cup S$ and $n=|N|$, and an undirected bipartite network $g$. In barnet a type is a node of $G$, so Talamàs's $n$ is barnet's $n=n_b+n_s$.
- **Unit demand and supply.** Buyer $b$ values the good at $v_b\ge0$ and seller $s$ has cost $c_s\ge0$. Without loss of generality, every buyer has a neighbor with $c_s<v_b$ and every seller has a neighbor with $v_b>c_s$.
- **Stationarity by exact replicas.** Each type has a sequence of agents $i_0,i_1,\dots$. Exactly one agent of each type is active at a time. When an active agent trades, she exits and the next agent of **the same type** (same value or cost, same edges) becomes active in the next period. This settles an early open question: replicas are exact.
- **Period protocol.** In each period $t=0,1,\dots$:
  1. One active agent is drawn **uniformly at random** as proposer, with probability $q_i=1/n$.
  2. The proposer chooses one neighbor $j$ (the *receiver*) and makes a **take-it-or-leave-it price offer** $p$.
  3. If the receiver accepts, they trade at $p$, both exit and are replaced. If the receiver rejects, both stay and the next period starts with a **new random proposer**.

  There are no alternating offers within a period. "Alternation" emerges only across periods, through random proposer selection.
- **Payoffs.** A buyer trading at $p$ after a delay of $\tau$ periods gets $\delta^{\tau}(v_b-p)$, and a seller gets $\delta^{\tau}(p-c_s)$. Immediate trade has $\tau=0$, and $\delta$ discounts *world periods*, not negotiation rounds.
- **Complete information.** Values, costs, the network and $\delta$ are common knowledge.
- **Assumption 1.1 (genericity).** All values are distinct, all costs are distinct, and all pairwise Nash prices $(v_b+c_s)/2$ are distinct and differ from every value and cost. This holds with probability 1 under continuous, atomless draws.
- **Remark 3.4.** Common $\delta$ and uniform $q$ are not essential. With proposer probabilities $q_i$ and discount *rates* $r_i$ ($\delta_i=e^{-r_i\Delta}$, period length $\Delta\to0$), Corollary 3.1 and Theorem 3.1 carry over (§2.8).

### 2.2 Cutoff prices (WP Proposition 2.1)

Each type $i$ has a **unique cutoff price** $\rho_i$ that applies in *every* SPE, and in fact under iterated conditional dominance (WP App. A):
- buyer $b$ accepts any $p<\rho_b$ and rejects any $p>\rho_b$;
- seller $s$ accepts any $p>\rho_s$ and rejects any $p<\rho_s$.

**Equilibrium behavior:**
- **Buyer.** A buyer $b$ with $\min_{s\in N(b)}\rho_s<v_b$ proposes to a **preferred partner** $\operatorname{pp}(b)\in\arg\min_{s\in N(b)}\rho_s$, at price $\rho_{\operatorname{pp}(b)}$. The offer is always accepted.
- **Seller.** The mirror image: a seller $s$ proposes to a **preferred partner** $\operatorname{pp}(s)\in\arg\max_{b\in N(s)}\rho_b$, at price $\rho_{\operatorname{pp}(s)}$, provided that maximum exceeds $c_s$.
- **No profitable partner.** Otherwise $i$ is **her own preferred partner** (a "dummy"). She has $\rho_i=v_i$ (or $c_i$), never trades (Lemma B.1), and is nobody's preferred partner.

### 2.3 The cutoff equations (WP Proposition 2.2; dissertation Theorem 2.3.1)

If $j=\operatorname{pp}(i)$, then $\rho_i$ is a weighted average of $i$'s own value or cost and $\rho_j$. Together with the definition of $\operatorname{pp}$, this gives a **fixed-point system**:

$$\rho_b=(1-\chi_b)\,v_b+\chi_b\min\Big\{v_b,\ \min_{s\in N(b)}\rho_s\Big\},\qquad
\rho_s=(1-\chi_s)\,c_s+\chi_s\max\Big\{c_s,\ \max_{b\in N(s)}\rho_b\Big\},$$

$$\chi_i:=\frac{\delta_i q_i}{1-\delta_i+\delta_i q_i}\qquad\Big(\text{common }\delta,\ q_i=1/n:\ \ \chi_i=\alpha:=\frac{\delta}{\delta+(1-\delta)n}\Big).$$

The same system can be written in **surplus form**. Let $z_b:=v_b-\rho_b$ and $z_s:=\rho_s-c_s$ be the equilibrium continuation surpluses, and $\Sigma(i,j)=v_b-c_s$. Then

$$z_i=\chi_i\max\Big\{0,\ \max_{j\in N(i)}\big(\Sigma(i,j)-z_j\big)\Big\}.$$

- **Provenance.** The WP derives the common-$\delta$ case (Prop. 2.2, $\alpha$). The heterogeneous $\chi_i$ is the dissertation's equation (2.1) for coalitional bargaining with $c_i:=\delta_iq_i/(1-\delta_i+\delta_iq_i)$. The specialization to buyer–seller pairs (coalition worth $v_b-c_s$, singletons worth 0) is mine (status: *derived, unchecked*). It reduces to Prop. 2.2 when $\delta_i\equiv\delta$, $q_i\equiv1/n$. A throwaway check (2026-11-25) found that Algorithm A (§2.6) and value iteration agree to about $10^{-13}$ on 300 random markets, half with heterogeneous $\delta_i$. That confirms the pair specialization of Algorithm A, though not the $\chi_i$ derivation itself, which both methods share.
- **Check against the paper.** Value iteration on this system reproduces every number in WP Figure 3 (§2.9).
- **Uniqueness and computation.** The solution is unique (WP Prop. A.1; dissertation Prop. A.1.1). The map is a sup-norm **contraction with modulus $\max_i\chi_i<1$**, so value iteration from any starting point converges geometrically. Since $1-\alpha\approx(1-\delta)n$, convergence is slow for $\delta$ near 1 and large $n$. Algorithm A (§2.6) gives the exact answer in at most $n$ steps.

### 2.4 Pairwise Rubinstein prices (WP Corollary 2.1)

If $b$ and $s$ are **mutually preferred partners**, their cutoffs depend only on each other:

$$\rho_b=\frac{v_b+\alpha c_s}{1+\alpha}=:p^{R}_{bs},\qquad \rho_s=\frac{c_s+\alpha v_b}{1+\alpha}=:p^{R}_{sb}.$$

With heterogeneous $\chi$ the shares become $z_b=\dfrac{\chi_b(1-\chi_s)}{1-\chi_b\chi_s}\Sigma(b,s)$ and $z_s=\dfrac{\chi_s(1-\chi_b)}{1-\chi_b\chi_s}\Sigma(b,s)$.

These are the cutoffs of the **random-proposer** Rubinstein game, where each side proposes with probability $1/n$ each period. They are **not** the alternating-offers price $p^*(b,s)$ in `docs/notation.md`. As $\delta\to1$, both $p^R_{bs}$ and $p^R_{sb}$ converge to the Nash price $(v_b+c_s)/2$.

### 2.5 Preferred-partner network and best partners (WP §2.3–2.4)

The paper has **no "BPN"**. The previous draft of this doc defined a BPN and a PPN as "mutual best partners in the BPN". Both were guesses, and both are wrong. The correct objects are these:

| Object | Definition (WP) | Depends on |
|---|---|---|
| **Best partner** $\operatorname{bp}(i)$ (Def. 2.1) | The buyer's neighbor with the **lowest cost**, or the seller's neighbor with the **highest value**. | Purely local; no equilibrium needed. |
| **Best price** (Def. 2.1) | $p^R_{i,\operatorname{bp}(i)}$: $i$'s cutoff if she could pick one partner and bargain with her in isolation. | Local. |
| **Preferred partner** $\operatorname{pp}(i)$ (§2.2) | $\arg\min_{s\in N(b)}\rho_s$ for a buyer, $\arg\max_{b\in N(s)}\rho_b$ for a seller. | Equilibrium cutoffs. |
| **Preferred-partner network** $\mathcal G$ (§2.3) | A **directed** network on $N$ with an edge $i\to j$ iff $j$ is a preferred partner of $i$. | Equilibrium; depends on $\delta$. |
| **Limit preferred-partner network** $\mathcal G^*$ (Prop. 3.1) | $\mathcal G$ for all $\delta>\bar\delta$. | — |
| **Submarket** | A connected component of $\mathcal G^*$, viewed as undirected. | — |

Best partner $\ne$ preferred partner in general. In Example W, $\operatorname{bp}(b_3)=s_1$ but $\operatorname{pp}(b_3)=s_2$, because $s_1$ can sell to the high-value buyer $b_1$.

**Structure (Prop. 2.3).**
- Generically, each type has a **unique** preferred partner, $\mathcal G$ has no cycles longer than 2, and every component with at least 2 nodes contains **exactly one mutually preferred pair**.
- All cutoffs in a component are pinned down by that pair. Along the in-tree rooted at the pair, $\rho_i=(1-\alpha)v_i+\alpha\rho_{\operatorname{pp}(i)}$, so within-component cutoffs differ at finite $\delta$ and converge as $\delta\to1$.

**Bounds (Props 2.4–2.5, Cor. 2.2).**
- A buyer's best price is a **lower** bound on her cutoff, and a seller's best price is an **upper** bound on hers.
- These bounds are tight at the extremes: the highest buyer best price *is* the highest cutoff, and that buyer and her best partner are mutually preferred. The analogous statement holds for the lowest seller best price.

### 2.6 Finite-δ algorithm

Two equivalent routes:

**(a) Value iteration** on the §2.3 system. It is simple and robust. Use it as the test oracle, and as the primary solver if Algorithm A proves fiddly.

**(b) Algorithm A** (dissertation Def. 2.3.4, Props 2.3.2–2.3.3), specialized to buyer–seller pairs. It is exact and needs at most $n$ steps.

```
Input: G = (B ∪ S, E), v, c, χ_i for all i
free := N;  y := {}            # y_i = tied surplus z_i
while free ≠ ∅:
    for each free i, compute candidate wages:
        singleton:                 w_i({i})   = 0
        pair {i,j}, j ∈ N(i) free: w_i({i,j}) = χ_i(1−χ_j)/(1−χ_iχ_j) · Σ(i,j)
        pair {i,j}, j ∈ N(i) tied: w_i({i,j}) = χ_i · (Σ(i,j) − y_j)
    best_i := max of i's candidates;  BEST_i := argmax set
    perfect coalitions := those C with C ∈ BEST_i for every free i ∈ C
    for each free i in some perfect C:  y_i := best_i;  record pp(i) from C
    free := free − newly tied          # Prop 2.3.2: ≥ 1 tied per step
Output: z = y,  ρ_b = v_b − z_b,  ρ_s = c_s + z_s,  pp(·)  (singleton ⇒ dummy)
```

- Each step ties the agents whose terms are pinned down locally. The first step ties the mutually preferred pairs whose bilateral Rubinstein deal both sides prefer. Later steps tie agents whose best option is a partner already tied.
- **Ties.** Generically the argmax sets are singletons. Close choices are reported, and only choices indistinguishable at the solver's accuracy are broken by node id (D-T5; policy in §4).

### 2.7 Equilibrium transactions and the stationary price distribution

In each period the proposer is drawn with probability $q_i$.
- If the proposer $i$ is not a dummy, she trades immediately with $\operatorname{pp}(i)$ at price $\rho_{\operatorname{pp}(i)}$. A buyer-proposer pays the seller's cutoff, and a seller-proposer receives the buyer's cutoff.
- If the proposer is a dummy, there is no trade that period.

So the benchmark distribution is

$$P(G,\infty;\delta)\;=\;\sum_{i\ \text{non-dummy}}\ \frac{q_i}{\sum_{i'\ \text{non-dummy}}q_{i'}}\ \cdot\ \mathbf 1\{p=\rho_{\operatorname{pp}(i)}\}.$$

This distribution is **over transactions, weighted by proposer probability**, not over edges. The old §4.3 snippet `np.var(prices.values())` over edges was wrong (D-T4). At finite $\delta$ the distribution has positive variance **within** submarkets. That variance vanishes only as $\delta\to1$.

### 2.8 The limit $\delta\to1$ (WP §3)

**Limit network and submarket prices.**
- **Prop. 3.1.** There is a $\bar\delta<1$ such that $\mathcal G=\mathcal G^*$ for all $\delta>\bar\delta$.
- Every cutoff in a submarket converges to the **Nash price $(v_b+c_s)/2$ of that submarket's mutually preferred pair** (the submarket price).
- The submarket price does not depend on the submarket's buyer-to-seller ratio, unlike under random matching (Manea 2011).

**Limit best price in a subset (Def. 3.2).** For $M\subseteq N$:
- *Buyer $i$.* If $i$ has a neighbor in $M$ with cost below $v_i$, her limit best partner in $M$ is the lowest-cost such neighbor $j$, and her limit best price in $M$ is $(v_i+c_j)/2$. Otherwise her limit best price is $v_i$.
- *Seller.* Symmetric: the highest-value neighbor in $M$, and limit best price $c_j$ if there is none.
- Def. 3.2 has typos: "seller $j$ in $S$" and "buyer in $S$" should read "in $M$".

**Extreme submarkets.**
- **Cor. 3.1.** The buyer with the highest limit best price and her best partner are the mutually preferred pair of the **highest-price** submarket. The analogous statement holds for the seller with the lowest limit best price and the **lowest-price** submarket.
- **Law of one price (Cor. 3.3).** The law of one price holds iff the highest buyer limit best price equals the lowest seller limit best price. A *necessary* condition is that the highest-value buyer is connected to the lowest-cost seller.

**Algorithm B (Def. 3.3, Thm 3.1)** identifies the highest-price submarket. Applying it recursively to the rest of the market gives the full decomposition.

*Interpretation (Phase 2):* a buyer joins a submarket only if she is **linked** to one of its sellers (and symmetrically on the seller side). Taken literally, Def. 3.3 also absorbs an unlinked buyer whose limit best price outside the submarket exceeds its price. That literal reading fails both the δ → 1 consistency check against the finite-δ equilibrium and the buyer/seller-side agreement. The linked reading passes both on hundreds of random markets. *Corrected after review:* the readings differ even under Talamàs's standing assumption (every agent has a profitable neighbor). Example: b1 = 1 and s1 = 0.9 form a submarket at 0.95; b0 = 0.92 is linked only to s1; b2 = 0.6 and s2 = 0.4 form a submarket at 0.5. b0 is a dummy at δ = 1 − 10⁻⁷, but the literal reading puts her into {b2, s2}, a submarket she has no link to (test `test_a_buyer_joins_only_a_submarket_she_is_linked_to`). Whether the linked reading is the paper's intent is unconfirmed.

```
remaining := N;  submarkets := []
while remaining contains a buyer with a profitable neighbor in remaining:
    M := restriction of market to `remaining` (drop all edges leaving it)   # Def D.1
    b := buyer in M with highest limit best price p (in M);  s := bp(b) in M
    X := {b, s}
    repeat:
        X_new := X
              ∪ {sellers j ∈ M : c_j < p and j has a neighbor in X}
              ∪ {buyers i ∈ M − X : limit best price of i in (M − X) > p}
    until X_new == X   (else X := X_new)
    submarkets.append((X, p, (b, s)));  remaining := remaining − X
remaining agents with no profitable partner are dummies (no trade)
```

- The buyers that join are those who would otherwise face a price above $p$, because all their cheap sellers have been absorbed into $X$.
- Footnote 8: an analogous seller-side algorithm, which works up from the lowest price, gives **the same decomposition**. This is a free consistency test.

**Heterogeneous patience and proposer probabilities (Remark 3.4).**
- Buyer $i$'s limit best price becomes

$$\min_{j\in N(i)}\ \frac{r_i/q_i}{r_i/q_i+r_j/q_j}\,v_i+\frac{r_j/q_j}{r_i/q_i+r_j/q_j}\,c_j,$$

with the best partner being the argmin. This is no longer simply the lowest-cost neighbor.
- The pair's limit price uses the same weights. It also follows from the §2.4 heterogeneous shares as $\Delta\to0$.
- Using this requires parameterizing barnet's $\delta_i$ as $e^{-r_i\Delta}$ when taking limits.
- The paper only *asserts* that Algorithm B carries over to this case (no separate proof). Status: *unverified; verify before relying on it*.

**Comparative statics, useful as property tests.**
- **Cor. 3.2.** Adding an edge never increases (highest − lowest) market price. It strictly decreases the gap iff it links the top buyer to a seller cheaper than her best partner, or the bottom seller to a buyer more valuable than hers.
- **Cor. 3.5.** Adding an edge **can increase the number of submarkets** (Markets $\mathcal M'\to\mathcal M''$).
- **Cor. 3.6.** A buyer's limit cutoff never rises, and a seller's never falls, when her neighborhood expands.

**Existence, uniqueness and conditions.**
- Cutoffs exist and are unique for every $\delta\in(0,1)$ and every network, with no conditions.
- The preferred-partner network is unique, and has the one-pair-per-component structure, **generically** (Assumption 1.1).
- The limit results need only genericity and the WLOG profitable-neighbor assumption.

### 2.9 Worked examples (test fixtures)

*Genericity (found 2026-11-25, Phase 1):* the paper's round-number examples break the literal Assumption 1.1, which requires all buyer–seller pairs' Nash prices to be distinct and to differ from every value and cost. In Market W, $(100+0)/2=50=v_{b_3}$ (b1–s1 is linked) and $(100+20)/2=60=v_{b_2}$. In $\mathcal M'$ and $\mathcal M''$, $(130+10)/2=(100+40)/2=70$. The paper's results for these markets still hold as stated. Solver tests on them must not rely on generic uniqueness at those ties (`barnet.genericity`).

**Market W** (WP Ex. 1.1, Figs 1–3).
- Values $v_{b_1}=100$, $v_{b_2}=60$, $v_{b_3}=50$. Costs $c_{s_1}=0$, $c_{s_2}=20$.
- Edges $b_1s_1$, $b_3s_1$, $b_3s_2$, $b_2s_2$; $n=5$.
- At $\delta=0.98$ ($\alpha=0.9074$), value iteration (verified 2026-11-25) gives:
  - cutoffs $\rho=(b_1\,52.43,\ b_2\,40.97,\ b_3\,40.04,\ s_1\,47.57,\ s_2\,39.03)$;
  - preferred partners $b_1\leftrightarrow s_1$, $b_2\leftrightarrow s_2$, $b_3\to s_2$.

  These match Fig. 3.
- Limit: submarkets $\{b_1,s_1\}$ at $50$ and $\{b_2,b_3,s_2\}$ at $40$. The law of one price fails, even though the top buyer is linked to the bottom-cost seller.

**Markets $\mathcal M'$ and $\mathcal M''$** (WP Figs 4–5).
- Values $v_{b_0}=130$, $v_{b_1}=100$, $v_{b_2}=72$. Costs $c_{s_0}=0$, $c_{s_1}=10$, $c_{s_2}=20$, $c_{s_3}=40$.
- $\mathcal M'$ edges: $b_0s_0$, $b_1s_0$, $b_1s_1$, $b_1s_2$, $b_2s_2$, $b_2s_3$. Limit: $\{b_0,s_0\}$ at 65 and $\{b_1,s_1,s_2,b_2,s_3\}$ at 55.
- $\mathcal M''$ = $\mathcal M'$ plus $b_0s_1$. Limit: $\{b_0,s_0,s_1\}$ at 65, $\{b_1,s_2\}$ at 60, and $\{b_2,s_3\}$ at 56.
- Checked by hand against Algorithm B (2026-11-25). Fig. 5 labels the $b_2s_2$ Nash price "45", but $(72+20)/2=46$. The label is a figure typo and does not affect the result.

**Hand-checkable graphs to add.**
- $K_{1,1}$: a single pair, so the price is $p^R$.
- Stars: one seller with $m$ buyers. The seller sells to the top buyer at that buyer's cutoff, and the other buyers' prices are determined by the seller.
- Paths.
- $K_{m,n}$ with distinct values: the law of one price holds iff the top buyer is linked to the bottom seller, which in a complete graph is automatic.

---

## 3. Status of the Information Previously Marked "Needed"

### 3.1 Checklist

| Item | Status | Where |
|---|---|---|
| Definition of "BPN" | **Resolved: no such object.** The relevant local notion is the *best partner* (Def. 2.1). | §2.5 |
| Definition of "PPN" | **Found.** Directed preferred-partner network $\mathcal G$; ties are non-generic. | §2.5, Prop. 2.3 |
| Submarket theorem | **Found.** Prop. 3.1 + Thm 3.1 (Algorithm B) + Cor. 3.1/3.3. | §2.8 |
| Equilibrium algorithm | **Found.** Finite δ: Algorithm A (dissertation) or value iteration. Limit: Algorithm B. | §2.6, §2.8 |
| Equilibrium prices (given δ) | **Found.** Fixed-point system; transaction prices $\rho_{\operatorname{pp}(i)}$. | §2.3, §2.7 |
| Limit prices (δ→1) | **Found.** Nash price of each submarket's mutually preferred pair. | §2.8 |
| Uniqueness | Cutoffs: always unique. $\mathcal G$: unique generically. | §2.2, §2.5 |
| Existence | Always (no network conditions); WLOG profitable neighbors. | §2.8 |
| Heterogeneous δ | Finite δ: $\chi_i$ (derived, unchecked). Limit: Remark 3.4 (asserted). | §2.3, §2.8 |

### 3.2 Decisions this raised: all adopted as recommended (2026-11-25)

Antonio's note on D-T3: incomplete-information settings will be studied later, as an extension.

**D-T1. World protocol (blocking, and relevant to Q-A).**
- *The mismatch.* Talamàs's period is **one take-it-or-leave-it offer**. After a rejection, a *new random proposer* is drawn. barnet's current spec is different: an atomic, *alternating-offers* negotiation that completes within one step. If an atomic infinite-horizon negotiation cannot be abandoned, outside options cannot affect its price. The price is then the bilateral Rubinstein split, and the network matters only through who is selected.
- *Consequence.* A `FullyRationalAgent` population would **not** reproduce the solver under the current spec.
- *Recommendation.* Make Talamàs's protocol the **baseline world step**: activated agent → chosen receiver → one TIOLI price → accept or reject. Keep within-step alternating offers as a secondary variant.
- *What this settles.* It answers Q-A: the receiver can refuse by rejecting, and there is no same-step fallback, because rejection simply ends the period. It also makes the replica, discounting and proposer conventions match the benchmark exactly.

**D-T2. Bilateral benchmark formula and discounting.**
- The benchmark-relevant bilateral price is the random-proposer $p^R_{bs}$ (§2.4), not the alternating-offers $p^*(b,s)$.
- $\delta$ discounts world periods, with $\tau=0$ for immediate trade.
- `notation.md` now records the solver symbols. Whether $p^*$ stays (for the secondary protocol) depends on D-T1.

**D-T3. Information** (§6.3 #3, confirmed).
- Talamàs is complete-information. The solver is the right $k=\infty$ benchmark only for a barnet baseline with **common-knowledge types**, where bounded rationality restricts network awareness.
- With private types, $\Delta(k)$ needs a different benchmark, and no paper supplies one.

**D-T4. Dispersion metric.**
- $\operatorname{Var}(P(G,\infty))$ should be computed on the §2.7 transaction distribution, using the **same finite $\delta$** as the simulation (primary).
- The $\delta\to1$ submarket prices should be a secondary benchmark.
- The same proposer-weighted convention must be used for simulated prices.

**D-T5. Ties.**
- Test graphs with symmetric values, or values drawn from discrete grids, violate Assumption 1.1.
- The solver will detect ties, warn, and break them by node id. Experiments should draw continuous types.

---

## 4. Implementation (Phase 2, 2026-11-25)

*Replaces the earlier `TalamasSolver` class sketch.* Package `barnet.talamas`, two pure functions of a `BuyerSellerMarket`:

| Function | Returns | Method |
|---|---|---|
| `solve(market, method="algorithm_a", arithmetic="float")` | `Equilibrium`: `rho`, `z`, `chi`, `pp` (None for dummies), `proposals` (receiver, price), `mutual_pairs`, `components`, `ties` | Algorithm A (§2.6, default) or value iteration (§2.3, an independent check), both in the role-free surplus form (D-E6); heterogeneous δ_i, q_i supported |
| `solve_limit(market, side="buyers")` | `LimitDecomposition`: `bp`, `limit_best_price`, `submarkets` (agents, price, pair; highest price first), `dummies`, `law_of_one_price`, `ties` | Algorithm B (§2.8) from the buyer side, or its seller-side mirror; requires a common δ and uniform q |

**Close comparisons (D-T5, refined after the Phase 2 review).** Deciding and reporting are kept apart (`barnet.talamas._precision`), with both margins relative to the market's type scale $T=\max_i|t_i|$:
- *Deciding.* The truly best option wins, however small its lead. Agent ids decide only among options within the **resolution** $4\cdot10^{-12}T$, which is indistinguishable at the solvers' accuracy. Not trading comes before any partner, so a gain indistinguishable from zero makes a dummy. The resolution is twice the error of a difference of two gains under value iteration (each surplus within $10^{-12}T$), doubled for rounding. Algorithm A is exact to a few ulps. It computes $1-\chi_i=(1-\delta_i)/(1-\delta_i+\delta_i q_i)$ directly, because $1-\chi$ by subtraction loses about half the digits near δ = 1.
- *Reporting.* Comparisons within the **report margin** $10^{-9}T$ are listed (`NearTie`, `LimitTie`, each once), and listing them never changes the decision.
- *Algorithm B* applies the same rule to best partners, to the agent opening a submarket and to the joining thresholds; the paper's strict inequalities count indistinguishable values as equal.
- *Limit of resolution.* Near δ = 1 the margins between options shrink like $1-\alpha\approx n(1-\delta)$. On 400 random markets of 10–24 agents, the finite-δ structure matches the limit up to δ = 1 − 10⁻¹⁰. From 1 − 10⁻¹¹ some choices fall below the resolution; they are then broken by id, and every one of them was reported.
- Value iteration refuses to run (`ValueError`) beyond 10⁶ sweeps; use Algorithm A there.

**Cutoff systems (Phase 4a).** The solver's core is public: `CutoffSystem` (sides, types, links, χ, ω = 1 − χ, optional pinned surpluses), solved by `solve_system`. `solve(market)` builds the market's system with `market_system`; depth-k agents build their local models as systems with the market's true χ (`design/03 §1.4`, D-S4). ω is stored beside χ because 1 − χ by subtraction loses its digits near δ = 1. A **pinned** agent keeps her surplus and chooses no partner. Algorithm A treats pinned agents as tied from its first step. Talamàs's Props 2.3.2–2.3.3 do not cover this extension. Each exact solve is checked against the cutoff equations, which suffices because their fixed point is unique (`tests/test_cutoff_systems.py`), but the general claim is unproven (TODO, S2). Float tie decisions in a local model use the local system's type scale, so at float near-ties a local model can break a tie differently from the whole market; exact mode has no such difference.

**Exact mode (Phase 3).** `arithmetic="exact"` runs Algorithm A and the preferred-partner choices in fractions (`barnet.exact`). Each float input is read as the simplest fraction that rounds to it (0.9 → 9/10, 1/3 → 1/3), and q is divided by its exact sum. The margins are both 0, so only exact ties are broken by id and reported. Value iteration has no exact mode. The limit decomposition stays in floats: its prices are averages of the given types.

The transaction price distribution (§2.7) is built from the agents' offers by the Phase 3 evaluator (`barnet.evaluator`), which reproduces $P(G,\infty;\delta)$ with fully rational agents.

**Validation (tests):**
- Figure 3 (Market W) and Corollary 2.1;
- Algorithm A against value iteration on random markets, including heterogeneous δ_i and q_i;
- Props 2.3–2.5 and Cor. 2.2;
- W, M′, M″ in the limit;
- buyer side against seller side;
- Cor. 3.3;
- finite-δ components at δ = 1 − 10⁻⁷ and 1 − 10⁻⁹ equal the limit submarkets, with cutoffs within the derived distance n(1−α)R of their submarket price;
- Cor. 3.2 (under the standing assumption, on random markets built to meet it) and Cor. 3.6;
- regression markets from the review: a zero-gain choice (the old crash), a true margin below the old tie tolerance near δ = 1, and the linked reading of Def. 3.3.

---

## 5. `FullyRationalAgent`: the k=∞ Agent

The solver enables an agent type that plays the equilibrium strategy (under the D-T1 protocol):
- **When activated:** if not a dummy, offer the price $\rho_{\operatorname{pp}(i)}$ to $\operatorname{pp}(i)$.
- **When receiving an offer:**
  - a buyer accepts iff $p\le\rho_i$;
  - a seller accepts iff $p\ge\rho_i$.

  The tie at exactly $p=\rho_i$ is resolved as accept, which is what makes the equilibrium offer accepted.

A population of such agents should generate exactly the §2.7 transaction distribution. This is the key validation test. In mixed-$k$ populations the agent uses the solver's output directly, which assumes others play the equilibrium. Whether a $k=\infty$ agent should instead best-respond to bounded-rational neighbors is a separate design question for `design/03`.

---

## 6. Research Use

### 6.1 Primary use: benchmark for the dispersion gap

For each configuration $(G,k,F_b,F_s,\delta)$:
1. Simulate to get $P(G,k)$, weighted by transaction.
2. Solve to get $P(G,\infty;\delta)$ (§2.7), plus the limit decomposition.
3. Compute $\Delta(k)$.
4. Plot $\Delta(k)$ against $k$, topology and type distributions.

### 6.2 Submarket structure analysis

Compare the empirical price clusters with the solver's components and submarkets. At what $k$ does the empirical structure match? Talamàs's comparative statics give sharp, testable predictions. For example, adding an edge cannot widen the price range but can add submarkets (Cor. 3.5). Does that survive at finite $k$?

### 6.3 Mixed populations

Some agents at finite $k$, others at $k=\infty$. Measure how much surplus the $k=\infty$ agents extract.

---

## 7. Relationship to Other Subprojects

- **← Subproject 1 (Bilateral Negotiation).** Under D-T1 the protocol *is* Talamàs's single-offer step. The bilateral benchmark is $p^R$ (§2.4), not the alternating-offers $p^*$.
- **← Subproject 2 (Partner Selection).** At $k=\infty$ the selection rule is $\operatorname{pp}(i)$: the neighbor with the best *cutoff* (equilibrium), not the best *type* (the local best partner). The gap between $\operatorname{bp}$ and $\operatorname{pp}$ is exactly what depth-$k$ agents may misjudge. Talamàs's Example W ($b_3$) is the canonical illustration and a natural test case.
- **← Subproject 3 (Bounded Rationality).** The solver output is the $k=\infty$ benchmark, provided the baseline is complete-information (D-T3).
- **→ Analysis module.** `dispersion_gap()` (proposer-weighted), submarket detection and `FullyRationalAgent` benchmarks.
