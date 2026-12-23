# Canonical Notation
**The canonical symbols and the code names that must match them.** barnet's code follows this file.


*Last updated: 2026-12-19*

---

## Network

| Symbol | Type | Definition |
|---|---|---|
| G = (V, E) | Graph | Bipartite network; V = B ∪ S, E ⊆ B × S |
| B | Set | Set of buyers; \|B\| = n_b |
| S | Set | Set of sellers; \|S\| = n_s |
| n | Integer | Total agents; n = n_b + n_s |
| N(i) | Set | Direct neighbors of agent i (depth 1) |
| N_k(i) | Set | k-hop neighborhood: { j : d(i,j) ≤ k } |
| diam(G) [`diameter`] | Integer | Largest distance between two agents (missing on a disconnected network); `radius`, `mean_distance` likewise |
| λ₁(A) [`spectral_radius`] | Float ≥ 0 | Largest eigenvalue of the adjacency matrix A (not ρ, which is a cutoff price); `spectral_gap` is λ₁ − λ₂ |
| cov_k(i) [`coverage_k<k>`] | Float ∈ (0, 1] | Agent i's coverage: \|N_k(i)\| / n; the network-level `coverage_k<k>` is its mean |
| — `network.` columns | Numbers (missing if undefined) | The `network` metric's network measures, prefixed: `network.diameter`, `network.spectral_radius`, ...; `network.dropped_link_share`, the share of the built network's links the sides rule dropped; and `network.erased_link_share`, the share of the topology's drawn pairs it erased |
| — agent table columns | Per run and agent | `run_id`, `reference`, `agent`, `group` (side), `type` ($v_b$ or $c_s$), `depth` (missing for k = ∞ or no depth), the agent measures' columns, then the agent outcomes': `cutoff` ($\hat\rho^{(i)}_i$, her own cutoff), `true_cutoff` ($\rho_i$, with a fully rational reference), `cutoff_error` (own − true), `proposes`, `acceptance_probability`, `proposer_trade_probability`, `trade_probability`, `mean_price`, `surplus`; in a simulated run, pooled estimates, with the table `agent_intervals` (`run_id`, `agent`, `column`, `estimate`, `low`, `high`, `half_width`, `standard_error`, `batches`, `effective_batches`, `rhat`) for the outcomes' `smooth_columns` (`AgentOutcome.smooth_columns`; all but `proposes`) |
| d(i, j) | Integer | Shortest-path distance between i and j in G |
| deg(i) | Integer | Degree of agent i = \|N(i)\| |
| A | n×n matrix | Adjacency matrix of G |
| π_link [`link_probability`] | Float ∈ [0,1] | Probability that a buyer–seller pair is linked in a random bipartite topology (not p, which is a price) |
| γ [`gamma`] | Float > 1 | Degree exponent of a scale-free topology: P(d) ∝ d^{-γ} |
| d_min [`min_degree`] | Integer ≥ 1 | Minimum degree of a scale-free topology |
| m [`m`] | Integer | Agents per side of a cycle or random regular topology (n_b = n_s = m, n = 2m) |
| d [`d`] | Integer, 1 ≤ d ≤ m | Common degree of a random regular topology; dimension of a hypercube (n = 2^d) |
| — [`dimensions`], [`periodic`] | Integers ≥ 2; bool | Points along each dimension of a lattice (agent `a<k>` at the k-th point, row-major); whether it wraps around (a torus) |
| d [`d`] | Integer | Also: the ring-lattice degree of a Watts–Strogatz small world (even; networkx's `k`, not the depth k) and the dimension of a geometric network's unit cube |
| π_link [`link_probability`], [`link_probabilities`] | Float ∈ [0,1]; matrix | Also: the link probability of an Erdős–Rényi network G(n, π); a block model's matrix of link probabilities by block pair (by buyer and seller group in `bipartite_block`) |
| π_rewire [`rewiring_probability`] | Float ∈ [0,1] | Probability that a small world rewires each lattice link (`watts_strogatz`, `bipartite_small_world`; not p, which is a price) |
| a [`attachments`] | Integer ≥ 1 | Links each new agent makes in a Barabási–Albert network (networkx's `m`, not m, the agents per side) |
| r [`connection_radius`] | Float > 0 | Distance within which a geometric network links two agents (not the network measure `radius`); [`periodic`] wraps the cube into a torus, as for a lattice |
| — [`sizes`], [`buyer_sizes`], [`seller_sizes`] | Integers ≥ 1 | Agents per block of a block model (per buyer or seller group in `bipartite_block`) |
| — [`branching`], [`height`] | Integers | A balanced tree's children per agent and depth in links from the root (not the depth k of an agent) |
| — degree laws [`law`]: [`values`], [`n`] and [`mean`], [`gamma`] | — | A configuration model's degrees: a given sequence; n agents with Poisson degrees of that mean; or power-law degrees with exponent γ |
| — transforms: [`base`], [`attempts`], [`swaps`], [`swaps_per_link`], [`target`], [`tolerance`], [`max_swaps`], [`keep_connected`] | — | A transform's base topology; redraws for `connected`; the degree-preserving swaps of `rewired` (a count, or per link); the target value of a measure for `targeted`, the distance from it accepted, the most swaps proposed, and whether swaps may split the network |
| — sides rules: [`buyer_share`], [`high`] | Float ∈ (0,1); `seller` or `buyer` | Each agent's probability of being a buyer under `random`; which side the agents ranked highest by the measure take under `by_measure` |
| α_K [`alpha`] | Float > 0 | Katz–Bonacich attenuation: centrality (I − α_K A)⁻¹ 1, defined for α_K < 1/λ₁(A); column `katz_a<α>` (not the symbolic α, [`ALPHA`]) |
| — [`damping`] | Float ∈ (0,1) | PageRank's probability of following a link, `PAGERANK_DAMPING` = 0.85 by default; column `pagerank`, or `pagerank_d<damping>` |
| — [`erased`], [`erased_links`] | Integer ≥ 0 | Drawn pairs an erased configuration model dropped (self-pairs and repeats): `CountedNetwork.erased`, from `Topology.build_counted`, and the market's `BuyerSellerMarket.erased_links`; transforms keep their base draw's count; `dropped_links` are the links the sides rule dropped |
| — [`sides`] | Component | Sides rule: how a buyer–seller market gets buyers and sellers from a role-free network (`as_built`, `random`, `max_cut`, `by_measure`, `double_cover`; `barnet.networks`) |

---

## Agents and Types

| Symbol | Type | Definition |
|---|---|---|
| b ∈ B | Agent | A buyer |
| s ∈ S | Agent | A seller |
| v_b | Float | Buyer b's valuation (drawn from F_b; complete information in baseline, private in the later extension — D-T3) |
| c_s | Float | Seller s's cost (drawn from F_s; complete information in baseline — D-T3). Not "reservation price", which is ambiguous with the cutoff price (GLOSSARY.md) |
| δ_b | Float ∈ (0,1) | Buyer b's discount factor (observable, common knowledge in baseline) |
| δ_s | Float ∈ (0,1) | Seller s's discount factor (observable, common knowledge in baseline) |
| F_b | Distribution | Population distribution of buyer valuations |
| F_s | Distribution | Population distribution of seller costs |
| [v_lo, v_hi] [`v_range`] | Pair of floats | Support of F_b under uniform type draws |
| r [`buyer_r`, `seller_r`] | Float ∈ [−1, 1] | Gaussian-copula correlation of a side's types with an agent measure (`by_measure` types); Spearman's ρ ≈ (6/π) asin(r/2) |
| [c_lo, c_hi] [`c_range`] | Pair of floats | Support of F_s under uniform type draws |

---

## Bargaining

| Symbol | Type | Definition |
|---|---|---|
| p | Float | Agreed price |
| p*(b,s) | Float | *Secondary alternating-offers variant only (D-T2):* Rubinstein SPE price for pair (b,s), seller proposing first: c_s + (v_b − c_s)·(1−δ_b)/(1−δ_b·δ_s). Baseline benchmark is $p^R_{bs}$ (Talamàs section). |
| p^N(b,s) | Float | Nash bargaining price: (c_s + v_b)/2 for equal bargaining power |
| T | Integer \| ∞ | Negotiation horizon (rounds); ∞ = infinite-horizon Rubinstein |
| τ | Integer ≥ 0 | Delay in world periods before trade (baseline, D-T2; τ = 0 is immediate). In the alternating-offers variant: round index |
| ō_i | Float | Outside option of agent i = best expected payoff from alternative partners |
| Σ(b,s) | Float | Bilateral surplus = v_b − c_s (> 0 required for gains from trade) |
| c^pro [`breakdown_cost.proposer` in configurations, `proposer_cost` on the market] | Float ≥ 0 | Breakdown cost paid by the proposer when her offer is rejected (Q-C, 2026-12-18; 0 in the baseline; > 0 whenever c^app > 0) |
| c^app [`breakdown_cost.approached`, `approached_cost` on the market and the cutoff system] | Float ≥ 0 | Breakdown cost paid by the approached agent when she rejects an offer (Q-C, 2026-12-18; 0 in the baseline) |

---

## Time and Activation

| Symbol | Type | Definition |
|---|---|---|
| t | Integer | World step / time index: t = 1, 2, 3, ... |
| a_t | Agent | Agent activated at step t; drawn ~ Uniform(B ∪ S) |
| j*(a_t) | Agent | Partner selected by a_t at step t |

---

## Bounded Rationality / Local Models

| Symbol | Type | Definition |
|---|---|---|
| k_i | Integer ≥ 0 | Depth of agent i's local model |
| k | Integer ≥ 0 | Common depth (homogeneous case) |
| L_k(i) | Object | Agent i's local model: subgraph G[N_k(i)] + beliefs over unobservables |
| $\hat\rho^{(i)}_j$ [`local_cutoffs`: `own`, `neighbors`] | Float | Agent i's local cutoff for j (her own when j = i), from solving L_k(i) with the true χ |
| — [`depth`] | Integer ≥ 1 \| None | k in configs; None is k = ∞ (the agent's component) |
| — [`DepthByMeasure`: `measure`, `bins` \| `buyers`, `sellers`] | Depth setting | Depth by an agent measure's quantile bins (`QuantileBins`: `cuts` in (0, 1), increasing; `depths`, one more); an agent's quantile is the share of her group strictly below her |
| — [`pinned`] | Agent → Float | Surpluses held fixed in a cutoff system (e.g. edge agents under the pessimistic rule) |
| — [`CutoffSystem`] | Object | Cutoff system: `sides`, `types`, `links`, `chi`, `omega`, `pinned`; solved by `solve_system`; `market_system(market)` gives a market's |
| α [`ALPHA`] | Symbol ∈ (0,1) | In symbolic mode, the common χ (common δ, $q=1/n$); `in_delta_n` substitutes $\alpha=\delta/(\delta+(1-\delta)n)$ with symbols δ [`DELTA`], $n$ [`N`] |
| $v_b$, $c_s$ [`type_symbol`] | Symbols | In symbolic mode, `v_<id>` and `c_<id>` |
| — [`region`] | `Condition`s | Inequalities (`expression >= 0`, or `> 0` when strict) keeping a structure optimal; `tight` lists those met with equality at the point (its ties) |
| — [`symbolic_evaluate`] | → `SymbolicEvaluation` | `cutoffs`, `offers` (`SymbolicOffer`), masses, `atoms` (`SymbolicAtom`), `mean`, `variance`, `region`, `point`; `at`, `in_region` |
| — [`check`] | → `Report` | A conjecture check: claim (→ `Verdict`: holds, measure, comparisons, detail) over seeded cases; `evidence_line()` |
| — [`LocalCutoffs.nodes`], [`agent_of`] | Node → value, node → agent | Every node's local cutoff and the agent it stands for |
| $\omega_i$ [`omega`] | Float ∈ (0,1) | $1-\chi_i=(1-\delta_i)/(1-\delta_i+\delta_i q_i)$, kept beside χ for its digits near δ = 1 |
| — [`LocalModel`] | Object | A local cutoff system with its `root` node, `agent_of` (real node → agent), `unseen` (edge node → unseen links; `edge` is its key set) and `stand_ins` |
| — [`unseen`] | Edge node → Integer | Links of an edge agent beyond the view: degree minus visible links (induced), degree minus 1 (tree) |
| — [`stand_ins`], [`value_range`], [`cost_range`] | Nodes; uniform bounds | Prior rule: one stand-in per edge agent with unseen links, type lo + (hi − lo)u/(u+1) (value) or lo + (hi − lo)/(u+1) (cost) |
| — [`local_network`], [`boundary`] | Components | How a local model is built (induced, tree) and how its edge agents are treated (truncation, pessimistic, prior) |
| μ_i(θ_j) | Distribution | Agent i's belief about agent j's type θ_j = (v_j or c_j) |
| LBE_k | Concept | Local Bayesian Equilibrium at depth k (Sadler 2015) |

---

## Price Dispersion

| Symbol | Type | Definition |
|---|---|---|
| p_{bs}(t) | Float | Price agreed on edge (b,s) at step t (undefined if no agreement at t) |
| P(G, k) [`transaction_prices`] | Distribution | Stationary distribution of **transaction** prices, weighted by proposer probability / realized trades (not by edges), given network G and depth k (D-T4) |
| — [`Outcome`] | Object | `of_evaluation` / `of_log`: records (proposer, receiver, price, accepted, weight); metrics `rates`, `price_mean`, `price_variance`, `welfare`, `breakdown_cost`, `agent_surplus`, `dispersion_gap`, `decompose` (→ `within`, `between`, `groups` of `PriceGroup`, `group_count`, `price_range`, `cross_share`: trades whose buyer and seller lie in different groups), `gap_decomposition` |
| — [`trade_network`], [`limit_submarkets`] | `Partition` | Submarket partitions: outcome → groups of agents; registered by name (`register_partition`, `partition_named`) |
| — [`Metric`] | Component | `columns()`, `values(outcome, reference)`; registry `metrics`; `default_metrics()` |
| W₁ [`w1_to_reference`] | Float ≥ 0 | Wasserstein-1 distance between P(G,k) and the reference run's distribution, ∫\|F − G\| (`wasserstein_1`); with `abs_dispersion_gap` (\|Δ\|), the `distance` metric |
| — metric columns | Floats (missing if undefined) | `trade_rate`, `rejection_rate`, `idle_rate`; `price_mean`, `price_variance`; `welfare` (net of breakdown costs); `breakdown_cost` (opt-in: (c^pro + c^app) × rejection share); `dispersion_gap` (Δ); `decomposition.<partition>.` `within` (W), `between` (B), `gap_within` (Δ_W), `gap_between` (Δ_B), `group_count`, `price_range`, `cross_share`; market descriptors `n_b`, `n_s`, `n`, `links`, `mean_degree`, `degree_variance` (over all agents), `delta`, `chi` (common values) |
| — [`simulate`] | → `EventLog` | A run played for `periods` periods: columns `proposer`, `receiver`, `price`, `outcome` (`PeriodEnd`: IDLE, REJECTED, TRADED); `same_history`; iterating yields `IdleEvent`, `OfferEvent`, `TradeEvent`, `ReplacementEvent` |
| — [`atoms`] | `PriceAtom` (price, weight) | The atoms of P(G, k): accepted prices in increasing order, equal prices merged, weights summing to 1 |
| — [`offers`] | Agent → Offer \| None | Each agent's stationary offer as proposer (receiver, price, accepted), None if she makes none |
| — [`trade_mass`], [`rejection_mass`], [`idle_mass`] | Floats summing to 1 | Probability that a period ends in a trade, a rejected offer, or no offer |
| Var(P) [`variance`] | Float | Price variance: primary measure of price dispersion |
| CV(P) | Float | Coefficient of variation: Var(P)^0.5 / E[P] (normalized dispersion) |
| Δ(k) | Float | Dispersion gap: Var(P(G,k)) − Var(P(G,∞;δ)), benchmark at the same δ (D-T4) — excess dispersion due to bounded rationality |
| W, B | Floats | Within- and across-submarket parts of Var(P): W the trade-share-weighted mean of submarket price variances, B the trade-share-weighted variance of submarket mean prices; Var(P) = W + B |
| Δ_W(k), Δ_B(k) | Floats | W(k) − W(∞) and B(k) − B(∞); Δ = Δ_W + Δ_B. Partition: the run's trade network (components of accepted offers) or Talamàs's limit submarkets (decided 2026-11-28) |

---

## Talamàs Benchmark (k = ∞ solver)

*Source: design/04_talamas_solver.md §2. Code names in brackets.*

| Symbol | Type | Definition |
|---|---|---|
| $q_i$ [`q`] | Float | Proposer probability of agent i; baseline $1/n$ (uniform activation) |
| $\chi_i$ [`chi`] | Float ∈ (0,1) | $\delta_i q_i/(1-\delta_i+\delta_i q_i)$; common δ, $q=1/n$: $\alpha=\delta/(\delta+(1-\delta)n)$ |
| $\rho_i$ [`rho`] | Float | Equilibrium cutoff price: buyer accepts $p\le\rho_b$, seller accepts $p\ge\rho_s$; $\rho_b=v_b-r_b$, $\rho_s=c_s+r_s$ |
| $z_i$ [`z`] | Float ≥ 0 | Equilibrium surplus; $z=r$ without breakdown costs, so $z_b=v_b-\rho_b$, $z_s=\rho_s-c_s$ |
| $r_j$ [`cutoff_surplus`] | Float ≥ 0 | Cutoff surplus under bounded prices: $\max(z_j-c^{\mathrm{app}},0)$; $r=z$ at $c^{\mathrm{app}}=0$. Always subscripted, unlike the research notes' $r=(1-\delta)n$ |
| $A_i$ [`approach`, local name in `barnet.talamas.breakdown`] | Float ∈ [0,1] | Approach probability: $\sum_\ell q_\ell$ over the agents ℓ whose target is i |
| — [`rounds`] | Integer ≥ 0 | `Equilibrium.rounds`: rounds of best responses the breakdown-cost selection took, the largest over components; 0 for Algorithm A. `LocalCutoffs.rounds`: its local model's |
| $\operatorname{pp}(i)$ [`pp`] | Agent \| None | Preferred partner: buyer's neighbor with lowest $\rho_s$, seller's with highest $\rho_b$; None ⇒ dummy (never trades). With breakdown costs, the selected target |
| $\operatorname{bp}(i)$ [`bp`] | Agent \| None | Best partner (local): buyer's lowest-cost profitable neighbor, seller's highest-value one; None if she has no profitable neighbor |
| $\bar p_i$ [`limit_best_price`] | Float | Limit best price (Def. 3.2): $p^N(i,\operatorname{bp}(i))$, or $i$'s own type if $\operatorname{bp}(i)$ is None |
| — [`proposals`] | Agent → (receiver, price) | Equilibrium proposal of each non-dummy: to $\operatorname{pp}(i)$ at $\rho_{\operatorname{pp}(i)}$ |
| — [`mutual_pairs`] | (buyer, seller) pairs | Mutually preferred pairs: $\operatorname{pp}(b)=s$ and $\operatorname{pp}(s)=b$ |
| — [`components`] | Agent tuples | Components of $\mathcal G$ (undirected), agents with no link in it left out |
| — [`ties`] | `NearTie` / `LimitTie` | Close comparisons, within $10^{-9}$ of the type scale (D-T5; `design/04 §4`) |
| $\mathcal G$, $\mathcal G^*$ [`ppn`] | DiGraph | Preferred-partner network (edge $i\to\operatorname{pp}(i)$); $\mathcal G^*$ = its δ→1 limit |
| $p^R_{bs}$, $p^R_{sb}$ | Float | Random-proposer Rubinstein cutoffs of a mutually preferred pair: $(v_b+\alpha c_s)/(1+\alpha)$, $(c_s+\alpha v_b)/(1+\alpha)$ |
| — | — | As δ→1 each submarket's price is $p^N(b,s)$ (Bargaining table) of its mutually preferred pair |

---

## Experiments

| Symbol | Type | Definition |
|---|---|---|
| — [`ExperimentConfig`] | Component | `name`, `base` (run config), `axes` (`Axis`: `path`, `values`, `labels`; `Zip` groups), `replications` (R), `seed`, `pairing` (`common` \| `independent`), `reference` (population), `metrics`, `cross_check` (`fraction`, `periods`) |
| R [`replications`] | Integer ≥ 1 | Replications per grid point: the number of independent market draws under common pairing |
| — [`run_experiment`] | → `ExperimentResults` | `table`, `cross_checks`, `computed`, `reused`, `failed_checks`, `false_failure_probability`, `replaced` (a `Replacement`: `runs`, `None` if unreadable); options `jobs`, `require_clean`, `replace`; refused with `TableReplacementError` (`check_replacement`); `load_results(store, name)` |
| — results columns | Table | `grid_point`, `replication`, `run_seed`, `reference`, `mode`, axis paths (e.g. `population.depth`), metric columns, `run_id`, `commit`, `dirty`, `code_fingerprint`, `python`, `version.<package>`, `wall_time`, `started_at` |
| — cross-check columns | Table | `run_id`, `periods`, `statistic`, `exact`, `simulated`, `threshold`, `agrees` |
| — [`check_sweeps`] | → `ClaimReport` | A per-market claim (`MarketSweep` → `Verdict` \| `Undefined`) over an experiment's sweeps along an axis (`population.depth` by default; ∞ last): `checked`, `excluded` (by reason), `comparisons`, `counterexamples` (run seeds), `worst`, `evidence_line(day, config_path)`; `table_provenance` refuses mixed fingerprints or dirty rows unless `allow_mixed` |
| — [`summarize`] | → `Summary` | A metric along a swept axis: `arms` (`ArmSummary`: `fixed`, `arm`, `mean`, `missing`) and `contrasts` against `baseline` (`Contrast`: `difference`); `Interval` (`estimate`, `low`, `high`, `units` = replications, `method` t \| paired t \| Welch \| CR1, `level` 0.95); `evidence_line(day, config_path, description)` |
| — [`covariate_summary`] | → `CovariateSummary` | A metric against a network measure (`network.` column), per arm (population-axis values): `arms` and, with `difference = (arm, baseline)` on `swept`, `differences` (`CovariateArm`: `arm`, `slope` with its CR1 interval, `units` = clusters, `observations`, `missing`, `bins` of `BinnedMean`: `low`, `high`, `x_mean`, `mean`); `cluster_ols` → `ClusteredFit` (`coefficients`, `standard_errors`, `interval(i)`) |
| — [`agent_summary`] | → `AgentSummary` | An agent outcome against an agent measure (agent-table columns), per arm, optionally for one `group` of agents (`buyer` or `seller`): `AgentArm` (`arm`, `correlation`, the mean per-market correlation with its t interval, `units` = markets; `undefined`, the markets without one; `slope`, the pooled OLS slope with its CR1 interval, clustered by market; `observations`, `missing`, `bins`; `noise_share`, in a simulated experiment the agents' mean se² over the outcome's mean variance across a market's agents, None if exact); a column with a positive half-width in `agent_intervals` is refused as the measure or a control; `market_correlation` is one market's Spearman (average ranks for ties) or Pearson correlation |
| — [`pooled`] | Axis paths | Axes of `summarize` averaged within each replication (differences formed cell by cell first), so replications stay the units; studies pool the market axes (`SummarySpec.pool_market`, `keep`) |
| — [`Study`] | Object | `claims` (`ClaimSpec`: conjecture, description, claim), `summaries` (`SummarySpec`: metric, swept, baseline, `consecutive`, pooling), `signs` (`SignSpec`); `Cell` is a swept-axis value (number, label, `None` for ∞); `NO_BASELINE` (`NoBaseline`) gives no contrasts; `ROUNDING` (1e-12 of the price-variance scale) separates ties from signs |
| x | Float ≥ 0 | k(1 − δ)n, the scale of the collapse test; χ^k ≈ e^(−x) |
| — [`collapse_test`] | → `CollapseReport` | Iso-x groups of `Combination` (k, δ, n; `x`, `chi_power` = χ^k, `exp_minus_x`); `CollapseContrast` (paired `difference`, `p_value`, Holm's `rejected`); `means` table, `rejected`, `largest_within`, `across_range`; `holm`, `paired_p_value`; differences within `ROUNDING` are ties |
| — [`compare_arithmetic`] | → `ArithmeticComparison` | A float experiment against its exact twin, run by run: `compared`, `largest` per column, `flagged` beyond `ARITHMETIC_TOLERANCE` (1e-9 relative) |
| K, K̂ [`k_hat`], τ [`tau`] | Integers; τ ∈ (0, 1) | The true number of submarkets (limit submarkets that trade), its estimate from prices (smallest K with W(K) ≤ τ Var(P)), and the threshold; `optimal_segmentation(prices, weights, clusters)`, `estimated_k`; on outcomes `price_clustering(outcome, clusters)` (→ `PriceClustering`: `labels`, `means`) and `estimated_cluster_count(outcome, tau)` |
| — `recovery.` columns | Ints, bools, floats | `true_k`, `k_hat`, `k_correct`, `level_error` (relative to the range of limit prices), `ari_limit_oracle`, `ari_limit_estimated`, `ari_network_oracle`, `ari_network_estimated`, `between_share` (B/(W + B), limit partition), `dummy_share` (trading limit dummies; left out of the limit ARIs); with one true submarket `k_correct`, `level_error` and the limit ARIs are missing, `ranges_overlap` (two trading submarkets' price ranges overlap); prefix `recovery_tau<τ>` for a non-default τ; partition `price_clusters` |
| ARI [`adjusted_rand_index`] | Float ≤ 1 | Adjusted Rand index of two partitions (1 when identical) |
| R̂ [`split_rhat`] | Float ≥ 1 | Rank-normalized split-R̂ (max of bulk and folded); `classic_rhat` the plain version |
| — [`batch_estimate`] | → `BatchEstimate` | `estimate`, `low`, `high`, `half_width`, `batches`, `effective_batches` from per-chain batch estimates; `standard_error` = `half_width` / t₀.₉₇₅ (∞ without an interval); `batch_series(series, batches)`; warm-up `mser5(series)` (periods, a multiple of 5) |
| — [`SimulationSettings`] | Component | An experiment's `simulation` block: `chains` (≥ 2), `initial_periods`, `max_periods`, `batches` (≥ 10), `warmup` (`mser5` on a `series`, or `fixed` `periods`), `target` (`PrecisionTarget`: `metric`, `half_width`, `relative`, `rhat`), `path_metrics`; results columns `sim.periods`, `sim.warmup`, `sim.rhat`, `sim.half_width`, `sim.target_met` (mode `simulate`); tables `intervals` (run, metric, estimate, low, high, half-width, batches, effective batches, R̂) and `paths` (run, chain, batch, first and last period, tracked metrics) |
| — [`SampleSettings`, `SampleParameter`] | Component | An experiment's `sample` block: `method` (`morris`, `saltelli`, `random`), `size` (Morris trajectories r, Saltelli base N, random N), `levels` (Morris), `parameters` (`path`, `low`, `high`, `integer`, `log`); results columns `sample_point` and one per sampled path; the table `sample` (per sample point, the unit coordinates `u.<path>` and the values) |
| $S_1$, $S_T$ [`S1`, `ST`] | Float | First- and total-order Sobol indices of a sampled parameter, per arm and metric (`barnet.analysis.sensitivity`, `ParameterIndex.index`) |
| $\mu^*$, $\sigma$ [`mu_star`, `sigma`] | Float | Morris: mean absolute and standard deviation of the elementary effects, per unit of the parameter's range |
| — [`noise_share`] | Float \| None | Variance across points of (even-half mean − odd-half mean), scaled to R, over the variance of the point means (`noise_share`, `ArmSensitivity.noise_share`); flagged above `NOISE_THRESHOLD` = 0.1 |
| — [`noise_variance`, `ArmSensitivity.means`, `ArmSensitivity.values`] | Float, tuples | One point mean's noise variance (split halves); the replication means and the per-replication values at each sample point, in sample order |
| — [`main_effects`, `binned_means`, `Bin`] | Function, dataclass | Main effects per arm and parameter: `BINS` = 8 equal-width bins (log space for log parameters, one per integer value), estimate and 95% t interval over replications' bin means |
| — [`MainEffectsFigure`, `SobolFigure`, `SignalNoiseFigure`] | Figure spec | Sensitivity figures declared by studies (`sensitivity`: signal against noise; `dispersion_sensitivity`: also main effects and Sobol bars of price variance, Δ, W₁ and the trade rate) |
| — [`catalog`, `connect`, `query`, `trace_evidence`, `prune`] | Function | The index over the store (`barnet.experiments.index`): the catalog; DuckDB views `experiments`, `runs`, `reference_runs`, `unique_runs`, `intervals`, `paths`, `samples`, `cross_checks`; the evidence trace (`Citation`, `EvidenceLine`, `TracedLine`, `EvidenceReport`, statuses `STATUSES`); `PruneReport` |
| — [`Metric.smooth_columns`, `smooth_columns_of`] | Function | A metric's **smooth columns** (`GLOSSARY.md`): the only ones that get batch-means intervals and can be a `PrecisionTarget`; others keep their estimate and R̂, with low, high and half-width missing |
| — [`coverage`] | → `CoverageReport` | A simulated experiment's 95% intervals against its exact twin's values, per metric (`MetricCoverage`: `compared`, `covered`, `share`, Clopper–Pearson `low`/`high` at 99.9%, `flagged` when `high` < 0.95, `missing`); the `simulation` study, whose twin `barnet analyze` loads as `<name>-exact` |
| — [`agent_coverage`] | → `CoverageReport` | The same for a simulated agent table: per smooth agent column, matched by run and `agent` (`MetricCoverage.metric` names the column); zero-width columns must equal the twin's; `without_intervals` lists the non-smooth columns |
| — [`analyze`] | → `StudyReport` | Runs the `Study` named by an experiment's `study` field (`study_named`, `register_study`): `markdown`, `evidence`; `sign_counts(experiment, metric)`; command `barnet analyze <config> [--store] [--allow-mixed]` |
| — [`bernstein_bound`] | Float ≥ 0 | t with P(\|mean of n draws − expectation\| ≥ t) ≤ `FALSE_FAILURE` (1e-6): t = (L m/3 + √((L m/3)² + 2 n L s²))/n, L = ln(2/1e-6), s² the variance, m the spread; 0 without variance. `ROUNDING` (1e-12 relative) allows for float sums |

---

## Information Regime

| Symbol | Type | Definition |
|---|---|---|
| I | Config | Information regime configuration (see design/03_bounded_rationality.md §3) |
| I^pub | Regime | Public outcomes: all agents observe all agreed prices |
| I^priv | Regime | Private outcomes: only parties to a trade observe its price |
| I^nbr | Regime | Neighborhood outcomes: parties + their k=1 neighbors observe the price |

---

## Notes on Conventions

- **Normalization:** Unless stated otherwise, v_b ∈ [0,1] and c_s ∈ [0,1] with v_b > c_s (positive surplus).
- **Stationarity:** When a (b,s) pair agrees, they are replaced by exact replicas: same type (v_b or c_s), same δ, same network edges. Types are *not* redrawn (Talamàs; design/README Decision 6).
- **Agreement payoffs:** Seller's payoff = p − c_s; Buyer's payoff = v_b − p. Both discounted by δ^τ, τ = delay in world periods (τ = 0 immediate; D-T2).
- **Disagreement payoffs:** A rejected offer gives no payoff that period, minus the breakdown costs: $c^{\mathrm{pro}}\ge0$ for the proposer and $c^{\mathrm{app}}\ge0$ for the approached agent, fixed, common to every agent in a role and common knowledge (Q-C, 2026-12-18; both 0 in the baseline; $c^{\mathrm{pro}}>0$ whenever $c^{\mathrm{app}}>0$); both agents stay in the market. Prices are bounded to $[c_s,v_b]$, so no trade leaves a trader below her type (2026-12-18).
