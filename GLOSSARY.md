# barnet

Bargaining agents in networked markets: how boundedly rational buyers and sellers, trading only along the links of a network, set prices, and how far those prices disperse from the fully rational benchmark. Symbols and code names for these terms are in `docs/notation.md`.

## Market

**Market**:
Agents who can bargain with one another along the links of a **network**, with their **types**, discount factors and **proposer probabilities**. The baseline is the **buyer–seller market**; other kinds (multi-party, symmetric roles) are anticipated (D-E6).
_Avoid_: economy, world

**Buyer–seller market**:
A **market** whose agents are **buyers** and **sellers** and whose **network** is bipartite (Talamàs 2019).

**Network**:
The graph of who can bargain with whom: agents, undirected links and named **groups**. It is role-free; in a **buyer–seller market** every link joins one **buyer** and one **seller** (a bipartite network).
_Avoid_: graph (in domain prose)

**Group**:
A named set of a **network**'s agents. A **market** kind gives groups their meaning: a **buyer–seller market**'s sides are its `buyer` and `seller` groups; other groups (blocks, communities) are carried along.

**Topology**:
The shape family of a **network** (explicit, path, star, complete bipartite, random bipartite, scale-free, lattice, hypercube, small world, Erdős–Rényi, preferential attachment, configuration model, block model, geometric, tree, and two-sided small world, configuration, block and geometric, ...), from which a network is built. Two-sided topologies build buyers and sellers; role-free ones build a network that a **sides rule** gives sides.

**Network transform**:
A **topology** that changes the network of a base topology: making it connected, rewiring it by degree-preserving swaps, or moving a **network measure** toward a target. Its parameters never change the base network, so a sweep over them compares networks that differ only by the transform.

**Sides rule**:
How a **buyer–seller market** gets its **buyers** and **sellers** from a **network**. The default, as built, keeps a two-sided network's sides or 2-colors a bipartite one, and refuses a network with an odd cycle; opt-in rules convert any network, changing it: random sides, a local maximum cut, sides by an agent-level **network measure**, or the **double cover**. The first three drop the links within a side.

**Double cover**:
The two-sided network in which every agent of a **network** is both a buyer and a seller: agent i becomes buyer i.b and seller i.s, and each link i–j becomes i.b–j.s and j.b–i.s. No link is dropped; its adjacency spectrum is the network's and its negatives.

**Network measure**:
A number describing a **network**: network-level (its diameter, spectral radius, clustering, ...) or agent-level (an agent's degree, betweenness, Katz–Bonacich centrality, ...). Measures see only the role-free network; a value undefined for a network (the diameter of a disconnected one) is missing.

**Coverage**:
The share of a **network** within k links of an agent, herself included: what a depth-k agent sees. The network-level coverage is its mean over agents.

**Market configuration**:
Everything needed to build a **market** from a **run seed**: its kind, **topology**, **sides rule**, **type assignment** and discount factor.

**Type assignment**:
How **buyers** get values and **sellers** get costs: given explicitly or drawn from a distribution.

**Buyer**:
An agent who values one unit of the good at her **value**.

**Seller**:
An agent who can supply one unit of the good at her **cost**.
_Avoid_: producer

**Type**:
A buyer's **value** or a seller's **cost**, together with her links.

**Cost**:
What supplying the unit costs a **seller**.
_Avoid_: reservation price (ambiguous with **cutoff price**)

**Replica**:
The agent who replaces a trader after she trades: same **type**, same discount factor, same links. Replicas keep the **market** stationary.
_Avoid_: entrant, newcomer

**Period**:
One step of market time, in which exactly one **encounter** happens.
_Avoid_: round (reserved for alternating-offers bargaining inside an encounter, and the qualified **best-response round**), tick

## Bargaining

**Proposer**:
The agent drawn, with her **proposer probability**, to act in a **period**.

**Proposer probability**:
The chance that a given agent is the **proposer** in a **period**; uniform by default.

**Receiver**:
The neighbor the **proposer** chooses to make her **offer** to.
_Avoid_: partner (ambiguous), responder

**Offer**:
A take-it-or-leave-it price from the **proposer** to the **receiver**, who accepts (both trade and are replaced by **replicas**) or rejects (both stay).
_Avoid_: bid, ask, proposal

**Strategy**:
What an agent does as **proposer** (her **receiver** and **offer**, or no offer) and as receiver (which offers she accepts). Baseline strategies are stationary: they do not depend on history (D-S5).

**Idle period**:
A **period** in which the **proposer** makes no **offer**, as a **dummy** does.
_Avoid_: no-trade period (a rejection is also a period without trade)

**Encounter**:
What happens in one **period** between the **proposer** and her **receiver**: under the baseline **bilateral protocol**, one **offer** and its answer.
_Avoid_: negotiation (implies several rounds), match

**Market protocol**:
The rule deciding who acts and when (for example, a random **proposer** each **period**).

**Bilateral protocol**:
The rule deciding what happens inside an **encounter** (for example, one take-it-or-leave-it **offer**).
_Avoid_: mechanism (NegMAS's term, used only inside the NegMAS adapter)

## Fully rational benchmark

**Cutoff system**:
The cutoff equations of a set of agents, with their types, links and weights χ, and possibly some agents whose surplus is fixed (pinned). A **market** gives one; an agent's **local model** gives another.

**Cutoff price**:
The price that decides whether an agent accepts an **offer**: a buyer accepts any offer at or below hers, a seller any at or above hers. Without a **breakdown cost** it is the price at which she is indifferent between trading now and waiting. With one, rejecting costs her $c^{\mathrm{app}}$, so she accepts an offer worth up to $c^{\mathrm{app}}$ less than her surplus $z_i$, but none below her own type: her cutoff is her type minus (a buyer) or plus (a seller) her **cutoff surplus** $\max(z_i - c^{\mathrm{app}}, 0)$.
_Avoid_: reservation price, threshold, reservation value

**Preferred partner**:
The neighbor an agent makes her **offer** to in equilibrium: for a buyer, the neighboring seller with the lowest **cutoff price**. With a **breakdown cost** it is her **target** in the **selected equilibrium**, which need not have the lowest cutoff.

**Cutoff surplus**:
The surplus $r_j$ an agent gives up to accept an **offer** at her **cutoff price**: $z_j$ without a **breakdown cost**, $\max(z_j - c^{\mathrm{app}}, 0)$ with one (prices bounded to $[c_s, v_b]$).

**Target**:
The neighbor an agent proposes to in a pure profile, or none (no **offer**). An offer to a neighbor is *available* when the pair's gains cover the neighbor's **cutoff surplus**.
_Avoid_: choice, partner (alone)

**Approach probability**:
The probability $A_i$ that agent $i$ receives an **offer** in a **period**: the proposer probabilities of the agents whose **target** she is.

**Selected equilibrium**:
The equilibrium barnet reports when a **breakdown cost** makes equilibria non-unique: from Algorithm A's **preferred partners**, simultaneous best responses until no agent changes **target** (Q-C, 2026-12-18). Convergence is not proved; barnet raises on a cycle.

**Best-response round**:
One simultaneous update of every agent's **target** in the search for the **selected equilibrium**; `Equilibrium.rounds` counts them. Neither a **period** nor a bargaining round.

**Best partner**:
The neighbor with the most favorable **type** (for a buyer, the lowest-**cost** seller); a local notion that can differ from the **preferred partner**.

**Equilibrium proposal**:
What a non-**dummy** agent offers in equilibrium: to her **preferred partner**, at that partner's **cutoff price**.

**Limit best price**:
The **Nash price** an agent would get with her **best partner** among a set of agents, or her own type if she has no profitable one there (Talamàs Def. 3.2); it drives the decomposition into **submarkets**.

**Mutually preferred pair**:
A buyer and seller who are each other's **preferred partner**; its bilateral bargaining pins down the prices of its whole **component**.

**Preferred-partner network**:
The directed network linking each agent to her **preferred partner**.

**Submarket**:
A component of the **preferred-partner network** as frictions vanish; prices converge to one value within it but differ across submarkets.

**Nash price**:
The price (v_b + c_s) / 2 that splits a buyer–seller pair's surplus equally; the limit of their bilateral bargaining as frictions vanish.

**Genericity report**:
The list of ties in a **market** that break Talamàs's Assumption 1.1 (equal values, equal costs, equal **Nash prices**, a Nash price equal to a type), plus isolated agents.

**Dummy**:
An agent with no profitable **preferred partner** in the finite-δ equilibrium; she never trades.

**Limit dummy**:
An agent in none of Talamàs's δ → 1 **submarkets**. Unlike a **dummy**, she may still trade at finite δ; recovery scores against the limit submarkets leave her out.

## Bounded rationality

**Depth**:
How many links away an agent's **local model** reaches.

**Local model**:
An agent's picture of the **market** within her **depth**, completed at its edge by the **boundary rule**; she reasons as if it were the whole market.
_Avoid_: belief network, horizon (for the model itself)

**Local cutoff**:
An agent's estimate of a cutoff price (her own or a neighbor's), from solving her **local model**; ρ̂⁽ⁱ⁾ in `docs/notation.md`.

**Edge agent**:
An agent at distance exactly **depth** k from the agent whose **local model** it is: she sees the edge agent's type but not the edge agent's links beyond her view.

**Induced subgraph**:
The baseline **local model** network (D-S1): everyone within k links of the agent and every link among them.

**Tree unravelling**:
Sadler's alternative **local model** network (D-S1): one node per path that leaves the agent and never steps straight back, up to k links long, so that the model is a tree.
_Avoid_: universal cover (the unbounded object it approximates)

**Type prior**:
What an agent assumes about types she cannot see: uniform bounds for values and for costs, used by the prior **boundary rule**.

**Stand-in**:
A node a **boundary rule** adds to a **local model** for an **edge agent**'s best unseen partner; it stands for no market agent.

**View**:
What the engine lets an agent observe: the raw material of her **local model**, set by her **depth** and the **information regime**.

**Boundary rule**:
What an agent assumes about the unseen partners of agents at the edge of her **local model**: truncation, prior or pessimistic.

**Information regime**:
What agents observe about types and outcomes (complete information in the baseline).

## Outcomes and analysis

**Transaction price distribution**:
The long-run distribution of the prices at which **offers** are accepted, weighted by how often each **proposer** acts.
_Avoid_: price distribution over edges

**Period outcome distribution**:
The exact probabilities with which a **period** ends in a trade (at each price), a rejection or an **idle period**, together with each agent's **offer**; computed by the **evaluator**.

**Rejection rate**:
The share of **periods** whose **offer** is rejected.

**Dispersion gap**:
The excess variance of the **transaction price distribution** at a given **depth** over the fully rational benchmark at the same discount factor.

**Evaluator**:
The exact calculation of the **transaction price distribution** when strategies do not depend on history.

**Event**:
One recorded step of a simulated **period**: an **idle period**, an **offer** with its answer, a trade, or a replacement by a **replica**.

**Event log**:
The **events** of a simulated **run**, in order, with the period each belongs to.

**Outcome**:
What happens in the **periods** of a **run**, proposer by proposer, with the share of periods each takes: exact for an evaluation, empirical for an **event log**. Every metric is computed from one.

**Welfare**:
The gains from trade per **period** net of the **breakdown costs** paid: the mean of $v_b - c_s$ over periods, counting periods without a trade as 0, minus $(c^{\mathrm{pro}} + c^{\mathrm{app}})$ times the share of periods with a rejected **offer**. Without breakdown costs, the gains from trade.

**Agent surplus**:
An agent's gain from trade per **period**, $v - p$ for a **buyer** and $p - c$ for a **seller**, net of the **breakdown costs** she paid. The agents' surpluses sum to **welfare**.

**Breakdown cost**:
A fixed cost paid when an **offer** is rejected: $c^{\mathrm{pro}}$ by the **proposer**, $c^{\mathrm{app}}$ by the **receiver** who rejects it. Common to every agent in the role, common knowledge and anticipated; 0 in the baseline, and $c^{\mathrm{pro}} > 0$ whenever $c^{\mathrm{app}} > 0$ (Q-C, 2026-12-18).
_Avoid_: rejection penalty, disagreement cost

**Agent table**:
An optional table of an **experiment**, one row per **run** and agent (**reference runs** included, flagged): her group, type and **depth**, her agent-level network measures and her **agent outcomes**.

**Agent outcome**:
A per-agent quantity of a **run**, computed from its **outcome**, its **reference run** and the agents as built: her own cutoff and its error against the fully rational cutoff, whether she proposes, her trade probability, her mean transaction price, her **agent surplus**, or a project's own.

**Wasserstein-1 distance**:
The distance between two price distributions on the line: the integral of the absolute difference of their CDFs. Between a run and its **reference run** it measures how far P(G,k) is from P(G,∞) even when their variances agree.

**Submarket partition**:
A grouping of a **market**'s agents into **submarkets** for measuring dispersion across them: the run's **trade network** (components of who trades with whom) or Talamàs's limit **submarkets** (decided 2026-11-28).

**Regular network**:
A **network** in which every agent has the same degree: the **cycle** (degree 2) and random d-regular networks, drawn uniformly among simple ones (the pairing model).

**Cycle**:
A ring of m buyers and m sellers in which buyer i links seller i and seller i + 1 (mod m).

**Trade network**:
The network of accepted **offers** in a **run**: who trades with whom.

**Experiment**:
A declared set of **runs**: a base run configuration, **axes** over its fields, a number of **replications**, an experiment seed, a reference population and the **metrics** to record. Running it gives a **results table**.

**Axis**:
A field of the run configuration, named by its path (e.g. `population.depth`), and the values an **experiment** gives it. Separate axes combine into a full grid; the axes of a zip group vary together.

**Grid point**:
One combination of **axis** values: the base run configuration with those fields overridden.

**Arm**:
The runs of one **grid point**, across replications; arms are compared with each other.

**Replication**:
One draw of an **experiment**'s randomness: a run seed per **grid point**. Under common pairing every grid point of a replication shares its run seed, so **arms** see the same markets (common random numbers); under independent pairing each grid point gets its own.

**Reference run**:
The run of an **experiment**'s reference population (fully rational by default) on a run's market configuration, arithmetic and seed: the benchmark of the gap **metrics** (Δ, Δ_W, Δ_B).

**Run id**:
The SHA-256 of everything that determines a **run**'s results: its configuration, run seed, the reference population, the **metrics**, the **code fingerprint** and the results schema version. Finished runs are cached by run id and not recomputed.

**Code fingerprint**:
The SHA-256 of barnet's source files. Any change to the package's code changes it, and so every **run id**; docs and tests do not.

**Cross-check**:
A run of an **experiment** that is also simulated and compared with its evaluation, both in floating point: trade, rejection and idle frequencies and the mean price, each within a Bernstein bound whose false-failure probability is at most 1e-6, whatever the sample size. A failure points to a disagreement between the evaluator and the **simulator**.

**Market instance**:
The rows of one **replication** of an **experiment** that share the values of every non-population **axis**: under common pairing they play one market, whatever the population.

**Per-market claim**:
A claim checked on every **market instance** of an experiment along a swept axis (say depth), returning a verdict per market; the report keeps each counterexample with the run seed that rebuilds its market. One counterexample refutes a claim stated for every network.

**Paired summary**:
An **arm**'s mean of a **metric** across **replications** with a 95% t interval, and its mean difference from a baseline arm, formed per **market instance** and then averaged (paired t, clustered by replication); under independent pairing, Welch's interval. The replications are the independent units.

**Covariate**:
A network measure used as a continuous explanatory variable: a metric is related to it across markets by binned means and an OLS slope with intervals clustered by market instance (replication, and sample point), rather than by arm means.

**Per-market correlation**:
The correlation, across one market's agents, of an agent outcome and an agent measure (Spearman's by default). Markets are independent and agents within a market are not, so the correlations are summarized by their mean over markets with a t interval, the market being the unit.

**Study**:
A named set of **per-market claims**, **paired summaries** and sign counts that `barnet analyze` runs on a stored **experiment** whose configuration names it, giving a markdown report with evidence lines.

**Pooled summary**:
A **paired summary** whose market axes are averaged within each **replication** before the interval is formed (differences cell by cell), so the replication remains the independent unit.

**Iso-x group**:
The runs of an **experiment** whose (k, δ, n) combinations share x = k(1 − δ)n, the candidate scale on which a metric might depend on k, δ and n only through x.

**Collapse test**:
The test that a metric depends on (k, δ, n) only through x: within each **iso-x group**, every pair of combinations is compared by a paired t over **replications**, with Holm's correction over all contrasts, and the within-group differences are reported against the variation across x.

**Price cluster**:
A group of transaction prices found by exact one-dimensional k-means: an optimal contiguous segmentation of the sorted prices. The number of clusters is either the true number of submarkets (oracle) or estimated as the smallest K whose within-cluster variance is at most a share τ of the total.

**Price-cluster partition**:
A **submarket partition** recovered from prices: each trading agent belongs to the **price cluster** holding most of her trade weight (ties to the lower-priced cluster), every other agent alone. Registered as `price_clusters`, with K̂ at τ = 0.05.

**Adjusted Rand index**:
The agreement of two partitions of the same items, corrected for chance: 1 for identical partitions, about 0 for independent ones (Hubert and Arabie 1985).

**Chain**:
One of several independent simulations of a run on the same market, each drawing proposers from its own named stream (`proposers/chain-j`); several chains let convergence be judged by **R̂**.

**Warm-up**:
The start of a simulated run discarded before metrics are estimated, so that transients do not bias them; chosen by MSER-5 (the truncation that minimizes the standard error of the remaining mean) or fixed.

**Batch means**:
An estimate of a metric from equal consecutive batches of a run's post-warm-up periods: batches long against the correlation time are nearly independent, so a t interval over the batch estimates is honest for autocorrelated periods.

**Exact twin**:
An experiment with the same design, seeds and markets as another, evaluated exactly (in exact arithmetic) where the other is in floating point or simulated. Its values are the truth the other is checked against, run by run. By default it is named `<name>-exact`.

**Interval coverage**:
The share of a simulated experiment's runs (or, for an **agent table**, its runs' agents) whose 95% batch-means interval contains the **exact twin**'s value, per smooth column. It should be about 0.95; a share below 0.95 beyond its binomial bound means the intervals are too narrow.

**Catalog**:
The derived table of the stored experiments: one row per experiment, with its study, the committed configuration that defines it and whether it still matches, its design, sizes and disk use, and its provenance. `barnet index`; never committed.

**Evidence trace**:
Every evidence line that cites `barnet run <config>`, linked to its stored experiment, with a status: current, code changed (valid as recorded, but a rerun recomputes), config changed, dirty, mismatch, missing, or unreadable (a citation the trace cannot read). Lines citing no experiment are listed apart. `barnet evidence`.

**Replacement** (of a stored experiment):
Writing a results table over a stored one whose run ids differ (other code, another configuration under the same name, or added runs). `barnet run` refuses it unless `--replace` is given (the rerun guard); the replaced table's run-cache records stay until pruned, so it can be restored from its commit.
_Avoid_: overwrite (for a deliberate replacement)

**Sample**:
The points at which an experiment takes its continuous nuisance parameters: each sampled field (a dotted path, like an axis) has a range, and a method (Morris, Saltelli or random) places the points in the unit cube. Every arm is run at every point, with the same seeds.
_Avoid_: design (for the points), sweep

**Sample point**:
One point of a **sample**: a value for every sampled field. Runs are arms × sample points × replications; the results table records each run's `sample_point`.

**Sobol index**:
The share of a quantity's variance over a **sample** due to one parameter: alone (first order, S1) or with all its interactions (total order, ST). Computed per arm on replication means from a Saltelli sample, with bootstrap intervals.

**Elementary effect**:
The change in a quantity when one parameter moves by one level along a Morris trajectory, per unit of its range. Their mean absolute value (μ*) ranks parameters by influence; their spread (σ) shows nonlinearity or interaction.

**Main effect**:
How a metric's replication mean moves with one sampled parameter, averaged over the others: binned means of the sample points against that parameter (E[Y | x_i in bin]), with 95% intervals over replications. Unlike a **Sobol index**, it shows direction and shape.

**Noise band**:
In a main-effect plot, the arm's overall mean ± 2 point-to-point noise SDs of one sample point's mean (split-half estimate, net of the market draws a replication shares across points): how far the dots scatter through noise alone. It is not an interval for the binned means, which have their own.

**Noise share**:
How much of the variation of replication means across **sample points** the market draws alone would produce, as a share of that variation. Estimated by split halves (even against odd replications), so that a replication's market draw, shared by every point under common seeds, cancels. Above 0.1, or unknown with one replication, an arm's sensitivity indices are flagged.

In the analysis of a simulated **agent table**, the same idea per arm: the agents' mean squared standard error over the mean variance of an **agent outcome** across a market's agents. Noise shrinks the per-market correlations by a factor of about √(1 − share); the pooled slope is unbiased.

**Figure spec**:
A figure a study declares beside its claims and summaries: a sweep of a metric, per-market sweeps against one of the study's claims, or the network of a claim's counterexample. `barnet analyze --figures DIR` writes each as PDF and PNG (and PGF, for LaTeX, with `--pgf`), with the run's provenance in each file.

**Trade frequency**:
The share of periods in which a link carries a trade, in either direction. Network drawings draw links by it.

**Cutoff error**:
An agent's own cutoff in her local model at her depth minus her full-information cutoff ρ. Zero at full rationality; network drawings can color nodes by it.

**Smooth column**:
A metric column that is a differentiable function of a run's period frequencies at its value: rates, price moments, welfare, signed gaps, a decomposition under a partition the market fixes. Only smooth columns get a **batch means** interval. Distances, absolute values and quantities built on partitions read from the outcome do not: near a kink their estimates are biased upward and their batch values folded, so batch spread understates the error.
_Avoid_: regular metric

**R̂**:
The rank-normalized split potential scale reduction factor of several chains: near 1 when the chains agree, larger when they do not (Vehtari et al. 2021). Computed over a fixed number of batch estimates, so its noise does not shrink with run length; the default threshold is 1.1 (Gelman and Rubin 1992).

**Precision target**:
When a simulated run is long enough: the batch-means 95% half-width of a named **smooth column** (absolute, or relative to its estimate) and its **R̂** must be below stated values. Runs double their periods until the target is met or a maximum is reached; runs that miss it are flagged.

**Time path**:
The batch estimates of chosen metrics, per **chain** and batch, of a simulated run: its dynamics, not just its end values.

**Results table**:
An **experiment**'s output: one row per **run** (reference runs flagged), with its axis values, **replication**, run seed, mode and **metric** columns.

**Metric**:
A named quantity of a **run**, computed from its outcome and, for gaps, its **reference run**'s: rates, price moments, **welfare**, the dispersion gap, the decomposition within and across a **submarket partition**, and market descriptors. Experiments record metrics as columns, missing where undefined.

**Simulator**:
The period-by-period run of the **market**, needed once strategies or **local models** depend on history.

**Population**:
Which kind of agent plays a **market**, built for that market (for example, fully rational agents).

**Run configuration**:
Everything needed to evaluate one **run** from a **run seed**: a **market configuration**, a **population** and the arithmetic.

**Exact mode**:
Arithmetic in exact fractions instead of floating point, with ties detected exactly; inputs are read as the simplest fraction that rounds to the given number.

**Run**:
One evaluation or simulation of one fully specified configuration and **run seed**.

**Run seed**:
The single non-negative integer from which every random draw of a **run** derives.
_Avoid_: random state, global seed

**Random stream**:
The sequence of random draws for one named purpose in a **run** (for example "types" or "proposers"), derived from the **run seed** and the stream's name, so that streams are independent and reproducible.
_Avoid_: RNG (for the concept; fine for the object in code)

**Symbolic mode**:
An evaluation returned as closed forms in the types and α (common δ, uniform q), valid on a **region** around the configured market.

**Structure**:
The choices an evaluation rests on: every agent's chosen option in every **cutoff system** solved, and every acceptance. On a fixed structure the cutoff equations are linear, with a unique solution.

**Region**:
The inequalities on the symbols under which a **structure** stays optimal; inside it, the closed forms of **symbolic mode** are the equilibrium.

**Conjecture check**:
A claim tested over a seeded, reproducible sample of cases, reporting every counterexample and the evidence line for a project's conjecture register. Evidence, not proof.

**Experiment**:
A designed set of **runs** (a sample of configurations, with repetitions) and their results.

**Project settings**:
The `[tool.barnet]` table in the `pyproject.toml` of a project that uses barnet: its **plugins**, the directory of its committed configurations, and the files its **evidence trace** reads. The commands read it from `--repo`.

**Plugin**:
A module a project lists in its **project settings**, imported before every command, so that the project registers its own studies and components without them living in barnet.

**Contract check**:
A check, in `barnet.testing`, that a component meets the contract of its extension point: the clauses every built-in component passes (registered, surviving JSON unchanged, immutable, plus the extension point's own, such as a reproducible build or values for every column). A failing check names the broken clause. A project runs them on its own components.

**Build record**:
The commit a built barnet came from and whether its tree was dirty, written into the package at build time (`barnet._build`). A release installed from an index reads its provenance from it.
