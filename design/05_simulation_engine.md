# Design Subproject 5: Simulation Engine
**What runs the market, and how it extends to other protocols and settings**

*Status: decided 2026-11-25 (D-E1 to D-E5 adopted, §5; recorded in `design/README.md`). §3.1 to §3.3 (extensibility contract, experiment layer, GUI path) were added to meet Antonio's conditions.*

*Measurements below are from throwaway scripts run in the `barnet` cloud environment, single core, on 2026-11-25. The numbers are indicative, not precise benchmarks.*

---

## 1. Requirements

### 1.1 The baseline (decided)

- **World step** (D-T1): a random proposer ($q_i=1/n$) picks one neighbor and makes one take-it-or-leave-it price offer. The receiver accepts (both exit and are replaced by exact replicas) or rejects (both stay).
- **Agents:**
  - `FullyRationalAgent` (Talamàs solver, `design/04`);
  - the L1 local-Talamàs agent (`design/03 §1.4`), with options for depth $k$ (homogeneous or heterogeneous), local network (induced subgraph or tree unravelling, D-S1) and boundary rule (truncation, prior or pessimistic, D-S2);
  - stationary strategies (D-S5).
- **Output:** the proposer-weighted transaction price distribution $P(G,k)$ and $\Delta(k)$ against $P(G,\infty;\delta)$ (D-T4).
- **Validation:** a population of $k=\infty$ agents reproduces the solver.
- **Experiments:** sweeps over topology × $k$ × $\delta$ × $n$ × boundary rule × replications. For example, 6 × 5 × 3 × 5 × 3 × 30 ≈ 40,000 market instances.

### 1.2 A structural fact that shapes the engine

In the baseline, **every period is independent and identically distributed.** Replicas are exact, strategies do not depend on history, and nothing else changes. Each period:
- draws proposer $i$ with probability $q_i$;
- $i$'s (stationary) choice of receiver and offer is fixed;
- the receiver's acceptance rule is fixed.

So $P(G,k)$ is **exactly** the $q$-weighted mixture of accepted offers over proposers, computable in $O(n)$ after the agents' local solves. **No Monte Carlo is needed for the baseline.** Simulation adds only sampling noise.

**Local models do not change this, provided they are fixed.** (This came up in the review of this doc, 2026-11-25.) Each L1 agent's local model is built once from her view ($k$, graph mode, boundary rule). It shapes *which* stationary strategy she plays, and so it drives $P(G,k)$. The evaluator simply takes the $n$ local solves as input. For each agent $i$, let:
- $r_i$ be the receiver she chooses;
- $p_i$ be the price she offers $r_i$;
- $a_i\in\{0,1\}$ indicate whether $r_i$ accepts $p_i$ under **$r_i$'s own** local model.

All three come from local solves, $i$'s for $r_i$ and $p_i$ and $r_i$'s for $a_i$. Then each period ends in

$$\Pr(\text{trade at price } p)=\sum_{i\,:\,a_i=1,\ p_i=p} q_i,\qquad \Pr(\text{rejection})=\sum_{i\,:\,a_i=0} q_i,$$

and the transaction-price distribution of D-T4 is the trade part, renormalized:

$$P(G,k)(p)=\frac{\sum_{i\,:\,a_i=1,\ p_i=p} q_i}{\sum_{i\,:\,a_i=1} q_i}.$$

*Check (Market W, L1, truncation, $\delta=0.98$):*
- At $k=1$: four outcomes at 39.03, 40.97, 47.57 and 52.43, with probability 0.2 each, plus a **0.2 rejection mass** ($b_3$ offers to $s_1$, which rejects).
- At $k=2$: no rejections, and 39.03 has probability 0.4.
- The exact evaluator and a 200,000-step simulation agree to within ±0.002 in every cell.

The research focus, the effect of agents' local models, is therefore fully visible to the evaluator. What the evaluator cannot handle is local models that **change over time**. These two regimes are the ones in §3.4: fixed local models are the analytical benchmark, while updating local models are the main extension and are studied mainly by simulation.

Simulation becomes necessary as soon as anything depends on history:
- local models that are **updated** from experience, such as learning from observed prices or rejections, revising boundary priors, or Sadler's memory-dependent locality (D-S5 extension). This is a natural next axis for the central research question;
- beliefs under incomplete information (D-T3 extension);
- fresh type draws instead of replicas;
- concurrency, or time-varying networks.

*Status:* this is an elementary observation, but it shapes the architecture.

### 1.3 Extensions to keep open (from Antonio: "other bargaining protocols and settings")

| Axis | Examples |
|---|---|
| Market protocol (who acts, and when) | random proposer (Talamàs); random *pair* matching (Manea 2011); simultaneous offers; posted prices; double auctions; asynchronous/continuous time |
| Bilateral protocol (what happens in an encounter) | TIOLI; within-encounter alternating offers (finite or infinite $T$, deadlines); random-proposer Rubinstein; multi-issue (price + quantity, attributes); mediated or multilateral |
| Information | complete; private types with beliefs (Bayesian or heuristic); noisy, delayed or public outcomes (information regime $I$) |
| Agents | L1, L2 (LBE best-response iteration), heuristic/ZI, learning (bandits, RL), human-like ANAC negotiators |
| Market dynamics | replicas; fresh draws; entry and exit; endogenous links |

---

## 2. Options considered

### 2.1 NegMAS (in `pyproject.toml` and the plan when this was written)

**What it is.** A mature Python library for automated negotiation: mechanisms, negotiators, outcome spaces and utility functions, plus a "situated" layer (`World`/`Agent`) for negotiation embedded in simulated environments, used by ANAC/SCML.
- Latest release 0.17.0 (2026-11-07); 0.15.4 is installed.
- License: **AGPL-3.0-or-later**.

**Strengths, for the future extensions:**
- **Bilateral and multilateral protocols out of the box:** `SAOMechanism` (stacked alternating offers, with time and round limits), GB/TAU mechanisms, and single-text mechanisms (`VetoSTMechanism`, `HillClimbingSTMechanism`).
- **Outcome spaces and preferences:** multi-issue (discrete and continuous), linear-additive and general utility functions, reserved values. Multi-issue extensions come almost for free.
- **42 SAO negotiators** (time-based Boulware/Conceder, aspiration, MiCRO, tit-for-tat-like, …), plus opponent-modeling infrastructure and a Genius bridge (Java, via py4j) to the ANAC agent ecosystem. These are a ready-made population of "realistic" heuristic negotiators for incomplete-information experiments.
- Actively maintained, with tournament tooling.

**Weaknesses, for barnet:**
1. **The world layer does not fit.**
   - `negmas.situated.World` has **11 abstract methods**, almost all about *contracts*: execution, breaches, ordering, records. `World.__init__` takes **56 parameters**. `Agent` has another 11 abstract methods.
   - It is built for supply-chain-style worlds (SCML). Our world has no contracts to execute, replicas instead of inventories, and one encounter per period.
   - We would be implementing a large interface mostly with no-ops, and fighting its scheduling model (concurrent negotiations requested by agents) to obtain "one random proposer per period".
2. **Protocol semantics need care.**
   - Mapping a single TIOLI offer onto `SAOMechanism` is not obvious. With `n_steps=1, one_offer_per_step=True`, *no* offer is ever answered: 0 agreements where 1,012 were expected.
   - `n_steps=1` (default stepping) behaves as TIOLI.
   - This kind of silent mismatch is exactly what would corrupt the $k=\infty$ validation.
3. **Overhead.** One TIOLI encounter through `SAOMechanism` costs about **0.58 ms**. A complete hand-written world step (proposer draw, lookup, offer, accept or reject, record) costs about **0.65 µs**, roughly **900× less**. For the §1.1 sweep at $10^5$ periods per instance (if simulated rather than evaluated exactly, §1.2), that is about **650 CPU-hours** with NegMAS against **about 45 CPU-minutes** hand-written.
4. **Footprint and churn.**
   - Heavy dependencies (pandas, pyarrow, plotly, kaleido, matplotlib, scikit-learn, py4j, …): the current venv is 582 MB, mostly NegMAS's.
   - Pre-1.0 versioning: three minor releases in 2026 so far, so the API will move.
5. **AGPL.** No problem for open research code, but it propagates to anything distributed that links it. That is a reason to keep it **optional**, not a blocker.

**Verdict:** an excellent library of *bilateral negotiation protocols and negotiators*, and the wrong *market engine* for barnet.

### 2.2 AgentPy (0.1.5, BSD-3-Clause), suggested by Antonio

**What it is.** A lightweight framework for *scientific* agent-based modeling. It provides:
- `Model`, `Agent` and `AgentList`;
- a NetworkX-backed `Network` environment;
- the strongest part, its **experiment layer**: `Sample` (parameter grids and ranges, Saltelli sampling via SALib), `Experiment` (repetitions, per-run seeds, parallel runs via joblib), `DataDict` (structured results with save/load) and built-in sensitivity analysis;
- Jupyter animations.

**Tested here (2026-11-25, isolated venv).**
- `pip install agentpy` works on Python 3.12 with NumPy 2.5.5, pandas 3.1.1, NetworkX 3.7 and SALib 1.6.0.
- A barnet-like model (bipartite network, random proposer, single offer) and a 3 × 3 `Experiment` ran correctly.
- About **9.2 µs per step**. That is ≈14× a plain loop and ≈60× faster than routing through NegMAS. The overhead comes from object-based agent lists, and it is fine for most experiments.

**Concerns.**
- **Unmaintained:** the last release was 2021-12-21, almost 5 years ago.
- **Already shows rot:** pandas 3.1 emits deprecation warnings for an argument AgentPy uses (`DataFrame.drop(..., inplace=True)`, scheduled for removal). A future pandas will break it, and then we would have to **fork or vendor** it.
- **Little value in the world layer.** Its `Model.step()` loop and `Network` are thin wrappers over what our core needs anyway (§3).
- **The exact evaluator (§1.2) is not a time-stepped simulation**, so it would sit outside AgentPy's `Model` regardless.

**Verdict:** the experiment-management design is the valuable part, and it is worth **copying as a pattern**: typed parameter samples, repetitions with recorded seeds, parallel execution, a tidy results container, sensitivity analysis. Its maintained ingredients (**SALib**, **joblib**) can be used directly. AgentPy is not recommended as a dependency, because of the maintenance risk and because its value to us is concentrated in a layer we can reproduce in about 200 lines. It is more viable than NegMAS as a foundation, and if you prefer it, the fallback would be to **vendor a pinned copy** into the repo (BSD-3 allows this) and patch it as needed.

### 2.3 Mesa (3.5.3, Apache-2.0)

- General agent-based modeling: agents and `AgentSet`, network spaces, `DataCollector`, `batch_run`, browser visualization (Solara).
- **Provides no bargaining.** Its scheduling helpers add little over our one-line proposer draw.
- Mesa 3 broke the Mesa 2 API, so it also churns.
- *Possible later use:* interactive visualization of a running market. **Not needed for the engine.**

### 2.4 SimPy (4.1.2, MIT)

- Discrete-event, process-based simulation.
- Relevant only for the **asynchronous / continuous-time / concurrent-negotiation** extension. An add-on there, not a core.

### 2.5 PettingZoo (1.27.0, MIT) and OpenSpiel (2.0.2, Apache-2.0)

- **PettingZoo** is the standard *interface* for multi-agent RL. Wrap the barnet market as a PettingZoo environment if and when learning agents are studied.
- **OpenSpiel** has equilibrium algorithms (CFR, sequence-form LP, …) for extensive-form games, including bargaining games. It is useful for computing equilibria of small incomplete-information or L2 instances. It is not a market engine.

### 2.6 Custom core (NetworkX + NumPy, our own code)

- Exactly the baseline semantics, about 900× faster per step than routing through NegMAS, and directly testable against the solver.
- It allows the exact evaluator of §1.2.
- **Cost:** we write and test the world loop, protocols and configs ourselves. The baseline is small (a few hundred lines). The *cost of extensions* depends on getting the protocol interfaces right (§3).

---

## 3. Recommended architecture

**A small custom core, with two protocol layers and adapters.** NegMAS becomes an *optional plug-in* for rich bilateral protocols, not the foundation.

```
src/barnet/
  rng.py               named random streams from the run seed (Phase 0; scientific-code RNG policy)
  market.py            Market: graph G, sides, types (v, c), δ_i, q_i, replica policy
  protocols/
    base.py            MarketProtocol (who meets whom, when) / BilateralProtocol (what happens in an encounter)
    market_random_proposer.py   Talamàs: draw proposer ~ q, proposer picks receiver      [baseline]
    bilateral_tioli.py          one take-it-or-leave-it offer                             [baseline]
    bilateral_alternating.py    within-encounter alternating offers, finite/∞ T            [secondary, native]
    negmas_adapter.py           BilateralProtocol backed by any NegMAS mechanism            [optional extra]
  agents/
    base.py            Agent: choose_receiver(view, rng) / offer(...) / respond(...) / observe(event)
    fully_rational.py  k = ∞ (solver output)
    local_talamas.py   L1: k, graph_mode {induced, tree}, boundary {truncation, prior, pessimistic}
  solvers/talamas.py   design/04 (Algorithm A, value iteration, Algorithm B)
  evaluate.py          exact stationary P(G,k) for history-independent strategies (§1.2)
  simulate.py          Monte Carlo world loop, event log, information-regime hooks; required for history dependence
  registry.py          extension-point registries (§3.1)
  information/         ViewBuilder (locality + information regime), BeliefModel, BoundaryRule
  dynamics/            ReplacementPolicy, NetworkDynamics
  config.py            Pydantic ExperimentConfig (all decisions above as typed options, JSON-Schema exportable)
  experiments/         AgentPy-style Sample/Experiment/results layer: parameter samples, repetitions with seeds,
                       parallel runs (joblib), Parquet storage, sensitivity analysis (SALib)
  analysis/            metrics from events/results; plots.py: pure results → figure functions (§3.3)
  gui/                 later (§3.3)
```

**Design rules:**
- **Two protocol layers.** Market protocols and bilateral protocols are separate interfaces. "Random-pair matching + alternating offers" (Manea-style), or "random proposer + NegMAS multi-issue SAO", are then *compositions*, not rewrites. This is the main hedge for "other protocols and settings".
- **Agents see the market only through a `view`** built by the engine from $k$, the graph mode and the information regime. Locality (D-S1, D-S2) and information (D-T3, $I$) are then enforced in one place, not trusted to each agent.
- **Evaluator and simulator share agents and protocols.** A standing test checks that the simulator converges to the evaluator in the baseline. A second checks that both match the Talamàs solver at $k=\infty$.
- **The NegMAS adapter is a dependency group/extra** (`uv sync --extra negmas` or similar), with the version pinned. The core never imports it. This isolates AGPL, footprint and churn.
- **Speed later, if needed.** NumPy-vectorized evaluators first; Numba or Rust only on measured bottlenecks.

### 3.1 Extensibility contract (Antonio's condition for D-E1)

*Requirement:* adding a bargaining protocol, an information setting, an agent type or a market dynamic must **not** require rebuilding the simulator. Concretely, the core is written against a fixed set of **extension points**. Each one is:
- an abstract interface (a `Protocol` class with typed methods and docstrings);
- a **registry**, so implementations are selected by name from config;
- a **Pydantic config model**, so options are validated, serializable and GUI-renderable (§3.3);
- a **contract test suite** that every implementation must pass. For example, every `BilateralProtocol` must conserve the pair's surplus and respect individual rationality, and every `ViewBuilder` must never expose anything beyond what its rules allow.

| Extension point | Interface (sketch) | Baseline implementation | Planned or likely additions |
|---|---|---|---|
| Market protocol | `MarketProtocol.next_encounter(state, rng) -> Encounter` | random proposer (Talamàs) | random pair matching (Manea), simultaneous offers, posted prices, auctions, asynchronous/continuous time |
| Bilateral protocol | `BilateralProtocol.run(encounter, agents, rng) -> Outcome` | single TIOLI offer | alternating offers (finite/∞ $T$), random-proposer Rubinstein, multi-issue, NegMAS adapter (any NegMAS mechanism) |
| Outcome space | `OutcomeSpace` (issues, bounds) | price only | price + quantity, multi-attribute |
| Local network (Phase 4a) | `LocalNetwork.build(system, agent, depth) -> LocalModel` (from the market's cutoff system, so the true χ) | induced subgraph, tree unravelling (D-S1) | further local models |
| Information regime / view | `ViewBuilder.build(agent, state, history) -> View` | complete information within $k$ hops, no history (D-S5); in Phase 4a implicit in the local network | private types, noisy/delayed/public outcomes ($I$), memory windows |
| Beliefs | `BeliefModel` (prior + update) | none (complete information) | Bayesian and heuristic updates (Q-B, incomplete-information extension) |
| Agent (built by a population) | `Agent.choose_receiver / offer / accepts` (Phase 3); `observe` with the simulator | `FullyRationalAgent`, L1 `LocalTalamasAgent` | L2 best-response, heuristic/ZI, ANAC negotiators (via NegMAS), learning agents |
| Boundary rule | `BoundaryRule.apply(local_model) -> LocalModel` (changes edge agents only) | truncation, pessimistic (Phase 4a) | prior (D-S2, own spec) |
| Market dynamics | `ReplacementPolicy`, `NetworkDynamics` | exact replicas, static $G$ | fresh type draws, entry/exit, endogenous links |
| Topology | `TopologyGenerator(config, rng) -> G` | complete, random bipartite, star, path, $K_{m,n}$, scale-free, from file | spatial, empirical networks |
| Metrics (Phase 6a) | `Metric.columns()`, `Metric.values(outcome, reference) -> {column: value}`; submarket partitions registered by name | rates, price moments, welfare, $\Delta(k)$, the W/B decomposition per partition, market descriptors | submarket recovery, surplus by $k$ |
| Evaluator | `Evaluator.evaluate(market, agents) -> PriceDistribution` | exact i.i.d. mixture (§1.2) | Markov-chain evaluators for small stateful models |

**Rules that keep it extensible:**
- **The core depends only on interfaces.** Implementations live in their own modules and register themselves. Optional ones (NegMAS, RL) live in optional extras.
- **A run is fully described by its config.** `ExperimentConfig` is a tree of the component configs above, plus seeds. The same config drives the evaluator, the simulator and the GUI, and it is stored alongside every result.
- **Events, not hard-wired metrics.** The simulator emits a typed event stream (encounter, offer, response, trade, replacement), and metrics are computed from events. New protocols therefore get the analysis layer for free.
- **Versioned schemas.** Configs and results carry a schema version, so old runs stay readable as the platform grows.

### 3.2 Experiment layer (D-E4: borrowed from AgentPy and extended)

From AgentPy, take:
- `Sample`: parameter grids, ranges and random/Saltelli samples, via SALib;
- `Experiment`: repetitions with recorded per-run seeds, parallel runs via joblib;
- a results container with save and load;
- sensitivity analysis via SALib.

Additions for barnet:
- **Typed and validated.** Samples range over `ExperimentConfig` fields (Pydantic), and invalid combinations fail before running.
- **Mode-aware.** Each run uses the exact evaluator when every component is history-independent, otherwise the simulator, with the choice recorded. Sampled cross-checks between the two are run automatically.
- **Paired designs.** Common random numbers across arms (the same $G$, types and seeds while varying only $k$ or the boundary rule), for sharper comparisons such as D-S2's rule comparisons.
- **Provenance.** Every run stores its config, seed, git commit, package versions and wall time.
- **Storage.** Parquet (runs × metrics, plus optional event logs) in an `experiments/` results tree, with a small index for querying.
- **Resumable and cacheable.** A run's ID is the hash of its config, so completed runs are skipped on rerun.

*Built in Phase 6a (2026-11-28):* grids and zipped axes over run-config fields (`barnet.experiments`); replications with common or independent seed pairing; a reference run per market and seed for the gap metrics; metrics as registered components; every run exact, its mode recorded (simulator-mode runs come with the first history-dependent agent and Phase 5b); run ids from config, seed, reference, metrics and a fingerprint of barnet's source; provenance per row; a run cache with resume; joblib groups by reference run; sampled cross-checks by simulation; Parquet tables; the `barnet run` command. SALib samples, sensitivity analysis and plots were Phase 6b; an index across experiments is Phase 6c.

*Built in Phase 6c (2026-11-29):* the "small index for querying".
- **Catalog and queries:** a derived catalog of stored experiments (`barnet index`), and DuckDB views over the stored Parquet tables in place (`barnet query`).
- **Evidence trace:** linking evidence lines to stored experiments with graded statuses (`barnet evidence`).
- **Prune:** pruning unreferenced run-cache records (`barnet prune`).
- **Docs:** the how-to guides `docs/how-to/query-the-store.md` and `docs/how-to/replace-and-restore.md` (they replaced `docs/store.md`).
- **Rerun guard** (addendum): `barnet run` refuses to replace a stored results table whose run ids it would change (other code, another configuration under the same name, added runs) unless `--replace` is given. The check runs before anything is computed.

*Built in Phase 6b (2026-11-29):*
- **Samples:** an experiment's `sample` block of continuous, integer or log-uniform fields (Morris, Saltelli or random, drawn by SALib from a named stream); every arm runs at every sample point with common seeds, and the sample is stored.
- **Sensitivity:** Sobol S₁ and S_T (Saltelli) or Morris μ* and σ per arm, on replication means, with bootstrap intervals; a split-half noise share, flagged above 0.1; the `sensitivity` study.
- **Figures:** pure `results → figure` functions in `barnet.analysis.plots` and `barnet.analysis.networks` (sweeps, per-market sweeps, network drawings colored by limit submarket, cutoff or depth-k cutoff error), one validated colorblind-safe style (`figure_style`), figure specs in studies, and `barnet analyze --figures` writing PDF and PNG with provenance metadata, byte-identical when regenerated.

### 3.3 Visualization and GUI path (D-E4)

- **Now:** ad-hoc figures (Matplotlib/Plotly) from pure functions `results → figure` in `analysis/plots.py`. Network drawings (NetworkX layouts, tikz-network export for papers) color nodes by submarket, cutoff and $k$-error. *(Built in Phase 6b with Matplotlib, in `analysis/plots.py` and `analysis/networks.py`; Plotly waits for the GUI, and tikz-network export is not built.)*
- **Later, a GUI for experiment and network configuration and results visualization.** The core is prepared for it by three choices made now:
  1. **Config as schema.** Pydantic models export JSON Schema, so configuration forms (protocol, $k$, boundary rule, topology generator, sweep ranges) can be generated, not hand-built.
  2. **Networks as data.** A generator spec plus seed, or an edge-list file, so a GUI network editor only has to read and write this format.
  3. **Results as tidy tables, plus pure plotting functions** that a GUI can call unchanged.
- **GUI stack:** to be chosen when we get there. Candidates are Solara (Mesa uses it), Panel/HoloViz, NiceGUI and Streamlit. All are Python-native and can consume the schema, network and results formats above.

### 3.4 Two regimes and what they ask of the engine (Antonio, 2026-11-25)

1. **Fixed local models**, where closed-form expressions are within reach. The exact evaluator serves them.
2. **Local models that change with history** (belief updating, learning, incomplete information), where analytical results are expected to be hard, so **sound, robust simulation is the main tool**.

**Engine support for (1): help find and check closed forms.**
- **Exact and symbolic evaluation.**
  - On a fixed preferred-partner structure, every cutoff is affine in the values and costs, with coefficients rational in $\chi$. *(This follows from the linear equations of `04 §2.3`; status: sketch.)*
  - The evaluator can therefore offer, besides floating point, an **exact rational mode** (Python `fractions`, which also gives exact tie detection) and a **symbolic mode** (SymPy, small markets) that returns $\rho_i$, prices and $\Delta(k)$ as expressions in $v,c,\delta,n$.
  - That lets analysis *see* candidate closed forms and simulation *verify* proposed ones over many instances.
- **Structure as output.** The evaluator also returns each agent's local preferred-partner structure, which components it sees, and where its errors come from. Closed forms are typically stated per structure.
- **Conjecture checking as a workflow.** A small utility evaluates a proposed formula against the evaluator over a sampled family of markets and reports counterexamples. Its output is an evidence line for a project's conjecture register.

**Engine support for (2): sound, robust simulation.**

| Concern | Built-in support |
|---|---|
| Correctness | A validation ladder: contract tests per extension point → simulator ≡ evaluator for fixed models → simulator vs known analytical special cases (e.g. degenerate beliefs reduce to complete information; single-pair Bayesian bargaining results from the literature) → cross-implementation checks where feasible (NegMAS adapter vs native alternating offers). |
| Transients vs steady state | Learning and belief dynamics may not settle, or may settle slowly. The simulator records **time paths**, not just end states. A stationary-distribution summary is reported only after **warm-up detection** and **convergence diagnostics**: several independent chains, an $\hat R$-type statistic, and batch means for autocorrelated series. Otherwise results are reported as dynamics. |
| Statistical precision | Confidence intervals on every reported metric. The number of replications is set from a **target precision**, not fixed. Variance reduction: common random numbers across compared arms, and antithetic draws where valid. |
| Robustness | Results are checked across topology families, sizes and seeds, and against **global sensitivity analysis** (SALib) over the nuisance parameters. A finding is labeled robust only if it survives these checks; the report says which ones it passed. |
| Reproducibility | Config, seed, git commit and package versions stored per run (§3.2). Any figure can be regenerated from its run IDs. |
| Cost | History-dependent runs are where compute goes. The hot loop is kept lean; there is an option to batch replications as arrays; Numba/compiled kernels come only after profiling. |
| Agent state | Beliefs, memory and learning state live in agent state updated through `Agent.observe(event)`. **What** each agent observes is decided only by the `ViewBuilder`/information regime, so information leaks are impossible by construction and testable. |

**Built in Phase 5b (2026-11-29).** An experiment's `simulation` block makes every run other than the reference runs a simulation:
- **Chains:** at least 2 (default 4) chains per run on the run's market, each on its own named stream (`proposers/chain-j`).
- **Warm-up:** MSER-5 on a per-period indicator (largest over the chains), or a fixed number of periods.
- **Estimates:** from the pooled post-warm-up periods. The batch means (20 per chain) give the 95% half-width, the effective number of batches and rank-normalized split-R̂.
- **Precision target:** a smooth column's half-width (absolute or relative) and R̂ ≤ 1.1, met in doubling stages up to a maximum; runs that miss it are flagged.
- **Tables:** simulation intervals and time paths (batch estimates per chain), stored beside the results.
- **Coverage:** the `simulation` study checks interval coverage against an exact twin.

Only **smooth columns** get intervals: distances and absolute values do not (found when validating them). Validated on stationary populations: every smooth column covers within its 99.9% binomial bound on random markets and Market W. Still open: replication counts set from a target precision, antithetic draws, global sensitivity analysis (Phase 6b), and agent state with `Agent.observe`.

---

## 4. What changes elsewhere (done 2026-11-25, except where noted)

- `pyproject.toml`: move `negmas` from core dependencies to an optional extra. Add `networkx`, `numpy`, `pydantic`, and for experiments `pandas`/`pyarrow` (or `polars`).
- The development plan: phases rewritten around §3 (skeleton and config, market and topologies, the solver, the evaluator with fully rational validation, depth-k agents and boundary rules, the simulator with equivalence tests, experiments; later alternating-offers and NegMAS adapters, incomplete information, learning). The generic SCML-style scope (inventories, multiple goods) is dropped unless reintroduced deliberately.
- `design/01` §4 ("Mapping to NegMAS"), `design/02` §6 and `design/03` §2–3 code sketches: revise to the agent interface above.

---

## 5. Decisions (adopted 2026-11-25)

| # | Question | Decision |
|---|---|---|
| D-E1 | Engine foundation | **Custom core** (§3), not NegMAS `World`. |
| D-E2 | Role of NegMAS | **Optional adapter** for bilateral protocols and negotiators (alternating offers, multi-issue, ANAC agents). Pinned, in an extra, never imported by the core. |
| D-E3 | Evaluation mode | **Both:** an exact evaluator for history-independent strategies (baseline), and a simulator for everything else, kept in agreement by tests. |
| D-E4 | Other frameworks | **None in the core.** AgentPy: borrow its experiment-layer design and use SALib + joblib directly; vendor a pinned copy only if Antonio prefers it as the base. Mesa: maybe later for visualization. SimPy: if asynchronous/concurrent extensions come. PettingZoo: if RL agents. OpenSpiel: as an analysis tool. |
| D-E5 | Protocol abstraction | **Two layers** (market protocol × bilateral protocol), as the main provision for future protocols and settings. |
