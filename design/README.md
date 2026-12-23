# barnet — Design Subprojects Index

## Anchor Papers

barnet's model is grounded in:

| Paper | Role |
|---|---|
| **Talamàs (2018/2019)** — "Price Dispersion in Stationary Networked Markets." *Games and Economic Behavior* 115, 247–264. [[SSRN]](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2882377) | Primary model for the market structure, strategic partner selection, and price dispersion results. Motivates the stationary market design and the decomposition into submarkets. |
| **Sadler (2015)** — "Network Games with Incomplete Information Played by 'Bayesian' Players" (NYU dissertation) + "Complex Networks and Local Bayesian Equilibrium" [[SSRN]](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2624866) | Introduces **Local Bayesian Equilibrium (LBE)**: types are prototype local decision problems with (possibly misspecified) beliefs over neighbors' types, and an LBE is a Nash equilibrium among types (existence for finite games). LBE is the foundation for barnet's depth-k agents (`03 §1.0`, instantiation in `03 §1.4`). *Sadler does not prove LBE→BNE as k→∞*; whether barnet's depth-k agents approach the $k=\infty$ benchmark as $k$ grows is an open question. |

**Note on a related paper:** de Martí & Zenou (2015) — "Network Games with Incomplete Information," *Journal of Mathematical Economics* 61, 221–240 [[SSRN]](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2535427) [[ScienceDirect]](https://www.sciencedirect.com/science/article/abs/pii/S0304406815001202) — proves a complementary result: in a network game with strategic complementarities and correlated private signals, the unique global BNE is characterized by a weighted combination of Katz-Bonacich centrality vectors. This provides a global (k=∞) reference point to complement Sadler's local (finite-k) LBE framework.

---

These documents capture the modeling and design thinking for each core element of the platform, prior to implementation. Each document includes theoretical foundations, design options, proposed class interfaces, and open questions for discussion.

| # | File | Element | Status |
|---|---|---|---|
| 1 | [01_bilateral_negotiation.md](01_bilateral_negotiation.md) | Rubinstein alternating-offers bargaining in bipartite networks | Partially resolved |
| 2 | [02_partner_selection.md](02_partner_selection.md) | Strategic partner selection (random activation, utility-maximizing choice) | Partially resolved |
| 3 | [03_bounded_rationality.md](03_bounded_rationality.md) | Depth-k local models, information architecture, belief systems | Partially resolved; Sadler reading + proposal D-S1–D-S5 (2026-11-25) |
| 4 | [04_talamas_solver.md](04_talamas_solver.md) | Talamàs solver: cutoff prices, preferred-partner network, submarkets (Algorithms A and B) — the k=∞ benchmark oracle | Algorithm extracted; D-T1–D-T5 decided 2026-11-25 |
| 5 | [05_simulation_engine.md](05_simulation_engine.md) | Simulation engine: NegMAS and alternatives evaluated; custom core with two protocol layers, NegMAS as an optional adapter | D-E1–D-E5 decided 2026-11-25 |
| 6 | [06_engineering_practice.md](06_engineering_practice.md) | Engineering practice: agent skills (Pocock, Addy Osmani, others) evaluated; coding standards, quality gates, scientific-code practices | D-P1–D-P6 decided and implemented 2026-11-25 |

## Decisions D-T1–D-T5 — RESOLVED (2026-11-25, Antonio)

These came out of extracting the Talamàs algorithm (`04_talamas_solver.md §3.2`). Where they conflict with the 2026-03-23 decisions below, they take precedence.

| # | Question | Decision |
|---|---|---|
| D-T1 | World protocol | **Talamàs's protocol is the baseline world step.** (1) Draw a proposer $a_t$ uniformly from $B\cup S$. (2) $a_t$ chooses one neighbor $j$, the receiver. (3) $a_t$ makes **one take-it-or-leave-it price offer** $p$. (4) $j$ accepts, in which case they trade at $p$, both exit and exact replicas enter; or $j$ rejects, in which case both stay and the step ends. There is no fallback to another neighbor in the same step. **This resolves Q-A**: the receiver "refuses" by rejecting the offer. Within-step Rubinstein alternating offers (finite or infinite $T$) is kept only as a **secondary protocol variant**. Decisions 1 (atomic) and 5 (no concurrency) hold trivially. Decision 3 (horizon) now applies only to the secondary variant. |
| D-T2 | Bilateral benchmark and discounting | The baseline bilateral benchmark is the **random-proposer Rubinstein price** $p^R_{bs}$ (`04 §2.4`). The alternating-offers $p^*(b,s)$ belongs to the secondary variant. $\delta_i$ discounts **world periods**: trade after a delay of $\tau$ periods is worth $\delta^\tau\times$ surplus, with $\tau=0$ for immediate trade. |
| D-T3 | Information | The **baseline is complete information**: types are not private. Bounded rationality limits how much of the market (network and types) an agent models, not what it privately knows. The exact formalization follows the Sadler LBE reading (`03`). **Incomplete information (private $v_b,c_s$) is a planned later extension.** It will need its own $k=\infty$ benchmark (a BNE, not Talamàs). |
| D-T4 | Dispersion metric | $P(G,k)$ is the stationary distribution of **transaction prices, weighted by proposer probability** (equivalently, by realized trades over time), not a distribution over edges. The benchmark $P(G,\infty;\delta)$ uses the **same finite $\delta$** as the simulation (primary). The $\delta\to1$ submarket prices are a secondary benchmark. |
| D-T5 | Ties | The solver detects near-ties, warns, and breaks them deterministically by node id. Experiments draw types from continuous distributions, so that Talamàs's Assumption 1.1 holds a.s. |

## Decisions D-P1–D-P6 — engineering practice (2026-11-25, Antonio)

Analysis: `06_engineering_practice.md`. Implemented the same day; see its §6.

| # | Question | Decision |
|---|---|---|
| D-P1 | Base process | **A subset of Matt Pocock's skills**, adapted to Python and barnet (grilling, domain modeling, codebase design, TDD, two-axis review, debugging, architecture survey, spec → tickets → implement, retro, writing for agents, handoff). |
| D-P2 | Installation | **Copied into the repo (`.claude/skills/`)**, with MIT attribution (`THIRD_PARTY_NOTICES.md`), adapted, and synced from upstream deliberately. `code-review` is renamed `two-axis-review`. |
| D-P3 | From Addy Osmani | **`constraint-driven-development` and `doubt-driven-development`**, adapted; the floor guard is reimplemented in Python (`scripts/floor_guard.py`). |
| D-P4 | Tracker | **Local markdown**, versioned with the code, during private development (`docs/agents/issue-tracker.md`). Superseded at the launch by GitHub Issues (D-W9). |
| D-P5 | Our own standards | **`CODING_STANDARDS.md`, `CONSTRAINTS.md`, `GLOSSARY.md`, the `scientific-code` skill and the dev tooling** (ruff extended rules, pyright strict, pytest with hypothesis and coverage, `make check-fast` / `make check`), in place before Phase 0. |
| D-P6 | Scientific library skills | **Per phase**, as needed (K-Dense); none yet. |
| D-P7 | Language (2026-11-28) | **US English throughout the platform**: code, configuration fields, docs, specs and reports. Cited titles and proper names keep their spelling. |

## Project organization: decisions D-W1–D-W9 (2026-11-30, Antonio; D-W9 2026-12-23)

barnet is developed in this public repository. Research that uses barnet lives in a separate, private research repository, which depends on barnet like any other project; that repository records its own decisions, including D-W7 and D-W8.

| # | Question | Decision |
|---|---|---|
| D-W1 | Repository layout | **Two repositories:** the platform (this one) and a private research repository. barnet was developed privately until its tutorials were done, then published (D-W9); PyPI and Read the Docs came with that launch. |
| D-W2 | License | **MIT** (BSD-3-Clause was equally acceptable). |
| D-W3 | Docs toolchain | Sphinx, pydata-sphinx-theme, numpydoc, myst-nb; Read the Docs at the launch. |
| D-W4 | Tracker | GitHub Issues for feature requests and bugs; a pull request for every change. Since the launch specs and tickets are GitHub issues too (D-W9). |
| D-W5 | Versions and support | SemVer 0.x; one minor release of deprecation warnings; Python 3.12 to 3.14 per SPEC 0. |
| D-W6 | Public API | Re-exported names are public; research-only code lives in the research repository; `barnet evidence` paths are configurable. |
| D-W7, D-W8 | The research repository's notebooks and evidence lines | Recorded in the research repository. |
| D-W9 | Going public (2026-12-23) | **A fresh public repository under the same name.** The development repository is kept private as an archive, with its history, issues and pull requests. The public repository starts from **one initial commit** of a cleaned tree, tagged v0.1.0: the package, tests, docs, scripts, project files, this design record and the developer guide (CONSTRAINTS, CODING_STANDARDS, GLOSSARY, CLAUDE.md, the vendored skills with their notices). **After the launch barnet is developed in its public repository like any other package:** every issue, pull request, feature and release goes through it, and a feature a research project needs is filed as an ordinary feature request that states what the platform should do. Amends D-W1 and D-W4. |

## Decisions D-E1–D-E5 — simulation engine (2026-11-25, Antonio)

Analysis and details: `05_simulation_engine.md`.

| # | Question | Decision |
|---|---|---|
| D-E1 | Engine foundation | **Custom core.** *Condition (Antonio):* together with D-E2 and the experiment layer, it must be a **modular, extensible platform** that can later accommodate other bargaining protocols, information sets, etc. without rebuilding the simulator. This is implemented through the extensibility contract in `05 §3.1`: interfaces, registries, config models and contract tests per extension point. |
| D-E2 | NegMAS | **Optional adapter** for bilateral protocols and negotiators. Pinned, in an optional extra, never imported by the core. |
| D-E3 | Evaluation | **Exact evaluator** (history-independent strategies) **and simulator**, kept in agreement by tests. |
| D-E4 | Other frameworks, experiments, visualization | No framework in the core. **The experiment layer is very important:** borrow AgentPy's design and extend it (`05 §3.2`), using SALib and joblib directly. **Visualization:** ad-hoc figures at first; **later a GUI** for experiment and network configuration and for results visualization. The core prepares for it now via schema-exportable configs, networks as data, and pure plotting functions (`05 §3.3`). |
| D-E5 | Protocol abstraction | **Two layers:** market protocol × bilateral protocol. |
| D-E6 | Generality beyond buyers and sellers (2026-11-25) | **The platform must be able to accommodate markets whose agents are not just buyers and sellers**: multi-party bargaining, symmetric roles. Talamàs's coalitional framework (dissertation ch. 2: coalitions with worth $v(T)$; buyer–seller is the pair case $v(\{b,s\})=v_b-c_s$) is the anticipated general model. *For now, without building speculative abstractions:* (1) the concrete type is `BuyerSellerMarket`, and "market" stays the general concept (`GLOSSARY.md`); (2) market configurations carry `kind: "buyer_seller"` from the start, so stored configurations survive new market kinds; (3) markets expose role-free queries (agents, neighbors, discount factors, proposer probabilities, the surplus of a pair) next to the role-specific ones, and later components (solver in surplus form, protocols, agents) use the role-free ones wherever the theory allows. |

## Decisions D-S1–D-S5 — depth-k agents (2026-11-25, Antonio)

These came out of the Sadler reading (`03_bounded_rationality.md §1.4`).

| # | Question | Decision |
|---|---|---|
| D-S1 | Local network | **Induced subgraph $G[N_k(i)]$ is the baseline.** Sadler's **tree unravelling** is a **secondary option**: a config switch, and a candidate object for analysis, where its value may show (trees make the cutoff recursion one-directional). |
| D-S2 | Boundary rule for agents at distance exactly $k$ | **Truncation is the baseline.** **Prior** and **pessimistic** rules are implemented as config variants, and **comparisons across rules** are part of the experimental program. The properties of each rule (bias direction, dependence on $k$, limits) are **objects of study**, not assumptions. Edge-agent degree visibility goes with the prior variant. |
| D-S3 | Agent model | **L1 (local Talamàs) first** in the simulator. **L2 (LBE proper)** is an analytical object for later. |
| D-S4 | Is $n$ known? | **Yes, public**, like $\delta$. *Note (Antonio):* for large markets (many nodes, large diameter), limit results may be available. The natural scaling keeps $(1-\delta)n$ fixed. *Extended 2026-12-19 (breakdown costs):* with breakdown costs a local model also carries the market's approached cost and its true $q$ and $\delta$, not renormalized over the nodes the agent sees, as it carries the true $\chi$. |
| D-S5 | Memory | **Stationary, history-independent strategies** in the baseline. Learning from history is an extension. |

## Cross-Cutting Decisions — RESOLVED (2026-03-23)

| # | Question | Decision |
|---|---|---|
| 1 | Negotiation timing | **Atomic.** Each negotiation completes fully within one world step. No interleaving; eliminates concurrency complications. |
| 2 | Information regime | *(Baseline is complete information, per D-T3.)* **Incremental design.** Baseline: structural info and δ are public/observable (see SP3). Information and beliefs architecture extended in later phases. |
| 3 | Horizon | *(Secondary alternating-offers variant only, per D-T1.)* **Both**, as a configuration parameter. Infinite horizon (discount-driven) for the clean Rubinstein SPE; finite T for deadline/last-mover effects. For finite T, multiple time-limiting mechanisms will be explored. |
| 4 | Issue space | **Both**, but **price-only is primary focus** (supports price dispersion analysis). Multi-issue (price + quantity) as a secondary configuration. |
| 5 | Concurrency | **No concurrency.** One active negotiation per agent at a time. Concurrency deferred as a future extension. |
| 6 | Market exit / stationarity | **Stationary market.** When two agents reach an agreement they exit, but are immediately replaced by exact replicas (same type, same valuation/cost/δ). This models a stationary steady state and keeps the market population constant. |
| 7 | Breakdown cost | *(2026-12-19: implemented: the market's `proposer_cost` and `approached_cost`, configured as `breakdown_cost.proposer` and `.approached`; the `BreakdownCostConfig` sketch below and in `design/01` §8 is superseded by these two fixed amounts. 2026-12-18, decided by Antonio: two fixed costs paid on a rejection, $c^{\mathrm{pro}}$ by the proposer and $c^{\mathrm{app}}$ by the approached agent, the same for every agent in a role; common knowledge and anticipated in the $k=\infty$ benchmark and every local model; prices bounded to $[c_s,v_b]$, $c^{\mathrm{pro}}>0$ whenever $c^{\mathrm{app}}>0$, and one equilibrium selected by best responses from Talamàs's profile (`design/01` §8); proportional and per-agent costs later. The baseline stays `none`. Under the take-it-or-leave-it protocol the proposer cost is a payoff channel only, and the approached cost changes Talamàs's equilibrium, whose extension was derived before barnet computed it. Earlier, 2026-11-25: deferred.)* **Configurable.** On negotiation failure, both parties may incur an explicit utility penalty in addition to the implicit opportunity cost. `BreakdownCostConfig` supports: `none`, `fixed`, `proportional`, `asymmetric`. Affects both the negotiation protocol (SP1) and partner selection incentives (SP2). |

### Implications of Stationarity (Decision 6)

- The market population size (|B|, |S|) is constant throughout the simulation.
- Replacement agents inherit the same parameters as the departing agents (same role, reservation value, discount factor), preserving the type distribution.
- The bipartite network structure is preserved: replacement agents inherit the same edges as the departed agents.
- This allows the simulation to reach a **stationary distribution** over outcomes, making it directly comparable to the analytical steady-state analysis.
- It also means there is no "market thinning" over time — the bargaining environment remains statistically identical across steps.
