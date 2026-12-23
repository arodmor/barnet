# Reproducibility and provenance

A research result from barnet should be citable: anyone should be able to tell which
configuration and which code produced it, and rerun it to the same numbers. barnet
builds this in at four levels: seeds, run ids, provenance per row, and the store's
guards.

## Seeds

An experiment has one seed. Each replication's run seed is drawn from it through NumPy's
`SeedSequence`, keyed by the replication (and, under independent pairing, by the grid
point's run configuration), so adding replications, axes or values never changes the
seeds of the runs already there. Within a run, every stochastic component draws from
its own **named stream** (`"topology"`, `"types"`, `"proposers"`, ...), so the draws
do not depend on the order in which components ask for them, and adding a stream never
changes another's. The exact and float versions of a run share its seeds.

## Run ids and the run cache

A run's **run id** is a SHA-256 of everything that determines its numbers: its run
configuration, its run seed, the reference population, the metrics, the **code
fingerprint** (a SHA-256 of barnet's source files) and the results schema version, plus
the simulation settings of a simulated run. An experiment's name, axes and labels are
not part of it: the same run in two experiments has the same id.

The store's run cache is keyed by run ids. A run is computed once; an interrupted
experiment resumes; a rerun under the same code computes nothing. Any change to
barnet's code changes the fingerprint and so every run id, which is deliberate: barnet
cannot tell which code changes matter to which results.

## Provenance per row

Every row of a results table records its run id, its code fingerprint, the **commit**
barnet came from and whether its tree was **dirty**, the start time and wall time, and
the versions of Python and the main dependencies. The commit is barnet's own:

- an editable checkout reports its own state;
- an install from git reports the commit it was installed from;
- a built release reports the commit it was built from, recorded at build time.

A research project that pins barnet records barnet's commit, not its own; the project
commits its configurations before it runs them.

`barnet run --require-clean` refuses to run, before writing anything, if barnet's
source has uncommitted changes, for results meant to be published.

## Guards on the store

- **The rerun guard.** `barnet run` refuses to replace a stored results table whose
  run ids it would change (other code, another configuration under the same name, or
  added runs) unless given `--replace`. Evidence that cites a table cannot be
  overwritten by accident.
- **Mixed provenance.** The analyses refuse a table whose rows come from more than one
  code fingerprint, or from a dirty or unknown tree, unless told to accept it
  (`--allow-mixed`), and their reports then say so.
- **Pruning.** Replaced runs stay in the cache until `barnet prune --apply`, so a
  replaced table can be restored from a checkout of its commit.

## From an experiment to a claim

`barnet analyze` prints **evidence lines**: a dated statement of what an experiment
shows, ending in a citation of the experiment (its configuration file, R, seed, commit,
tree state and versions). A research note pastes the line unchanged. `barnet evidence`
then traces every cited line back to the store and grades it: `current`, `code
changed`, `config changed`, `dirty`, `mismatch` or `missing`. A claim stays tied to the
runs behind it, and a rerun under new code shows up as a changed status rather than a
silent change in the numbers.

## In the design record

- [The simulation engine](https://github.com/arodmor/barnet/blob/main/design/05_simulation_engine.md),
  §3.2: the experiment layer, run ids and provenance.
- [Engineering practice](https://github.com/arodmor/barnet/blob/main/design/06_engineering_practice.md):
  seeds, reproducibility and how evidence is recorded.
