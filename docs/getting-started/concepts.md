# Concepts in five minutes

**A market.** Buyers and sellers sit on the two sides of a bipartite network, and only linked pairs can trade. Each buyer has a valuation and each seller a cost (their *types*), and every agent discounts the future by a factor δ. The market is stationary: when a pair trades, both leave and are replaced by exact copies, so the market never thins out. A market is described by a validated configuration (`MarketConfig`): a topology, a type assignment and δ.

**A period.** Each period one agent is drawn to propose, picks one neighbor, and makes a single take-it-or-leave-it price offer. The neighbor accepts (both trade and are replaced) or rejects (both stay).

**The benchmark.** With full rationality, the market has an equilibrium (Talamàs, 2019): every agent has a *cutoff* price, the threshold at which it stops accepting offers (the most a buyer pays, the least a seller takes), and trades only with its preferred partners. barnet solves it exactly. Its stationary distribution of transaction prices, P(G, ∞; δ), is the benchmark.

**Depth-*k* agents.** A boundedly rational agent models the market only to depth *k* around itself: the agents within *k* links. It solves its local model as if it were the whole market, so its cutoffs, and the prices it offers and accepts, can differ from the benchmark. A *boundary rule* (truncation, pessimistic or prior) says how it treats the agents at the edge of its view.

**Dispersion.** P(G, k) is the distribution of transaction prices when agents have depth *k*. The *dispersion gap* Δ(k) compares its variance with the benchmark's; the Wasserstein-1 distance compares the distributions themselves.

**Evaluation.** For agents whose strategies do not depend on history, barnet computes the stationary outcome exactly (in floats, exact fractions, or symbolic closed forms). The simulator plays the market period by period, and reports intervals for what it estimates.

**An experiment.** An experiment configuration (`ExperimentConfig`) crosses a base market and population with axes (a grid) or a sample of parameters, repeats each point over replications with recorded seeds, and names the metrics to compute. `barnet run` stores the results with their provenance: the code fingerprint, the commit and whether the tree was clean.

**The store.** Stored experiments are reused when the code and configuration are unchanged, refused when a run would replace them silently, and can be queried, cataloged and traced to the claims that cite them.

The {doc}`../explanation/index` pages say more about each; the {doc}`glossary <../reference/glossary>` defines every term.
