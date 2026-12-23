# barnet

**Bargaining agents in networked markets.** barnet simulates price formation in stationary bipartite buyer–seller networks whose agents bargain with only a partial view of the market: each models the network to depth *k*. It measures how far their prices disperse from the fully rational benchmark of Talamàs (2019), and why.

- **Markets:** buyer–seller networks (random, scale-free, regular and others) with stationary replacement, built from validated configurations.
- **The benchmark:** a solver for Talamàs's equilibrium cutoff prices, submarkets and limit decomposition.
- **Bounded rationality:** depth-*k* agents with truncation, pessimistic or prior boundary rules.
- **Evaluation:** an exact evaluator (floats, exact fractions or symbolic closed forms), and a simulator with validated batch-means intervals.
- **Experiments:** grids and sampled designs, a run cache with provenance (every row records the commit and code that produced it), sensitivity analysis (Sobol, Morris) and figures.
- **Store tools:** a catalog of stored experiments, SQL queries across them, and an evidence trace that links written claims to the experiments behind them.

## Install

Python 3.12 or later.

```bash
pip install barnet
```

The documentation is at [barnet.readthedocs.io](https://barnet.readthedocs.io): getting started, tutorials, how-to guides, explanations and the API reference.

## Quickstart

<!-- quickstart-start -->
```python
from pathlib import Path

from barnet.examples import talamas_w
from barnet.experiments import ExperimentConfig, run_experiment

# Talamàs's Market W, played by depth-k agents at k = 1, 2, 3 and fully rational (None).
config = ExperimentConfig.model_validate({
    "name": "quickstart",
    "base": {
        "market": talamas_w(delta=0.95).model_dump(mode="json"),
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{"path": "population.depth", "values": [1, 2, 3, None]}],
    "seed": 1,
})
results = run_experiment(config, Path("experiments"))
arms = results.table[~results.table["reference"]]
print(arms[["population.depth", "trade_rate", "price_variance", "dispersion_gap"]])
```

The results table stores the fully rational depth, k = infinity (`None` in the configuration), as a missing value, so the depth column prints it as `<NA>`; the reports of `barnet analyze` print it as `infinity`.

In this run, at depth 1 some offers are rejected and prices disperse more than under full rationality (a positive dispersion gap). At depths 2 and 3 the gap is zero, as at the benchmark.

<!-- quickstart-end -->

The same experiment from the command line, with its configuration in a JSON file:

```bash
barnet run quickstart.json
```

`barnet analyze`, `barnet index`, `barnet query`, `barnet evidence` and `barnet prune` work on the stored results; see [Query the store](https://github.com/arodmor/barnet/blob/main/docs/how-to/query-the-store.md).

## Tutorials

Eleven notebooks teach barnet in order, each in under a minute; each can be downloaded as a Jupyter notebook from the [documentation site](https://barnet.readthedocs.io).

1. [A first market](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t1-first-market.md): a market from its configuration, the benchmark, prices and submarkets.
2. [Depth-k agents](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t2-depth-k-agents.md): local models, boundary rules, the exact evaluator, the dispersion gap.
3. [Exact, symbolic and float](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t3-exact-symbolic-float.md): one market in three arithmetics, closed forms and their region.
4. [The simulator](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t4-simulator.md): event logs, batch-means intervals, checking them against exact values.
5. [Experiments](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t5-experiments.md): a project, `barnet run`, the store, `barnet analyze`, provenance and reruns.
6. [Sensitivity analysis](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t6-sensitivity.md): Morris and Sobol indices, noise shares, figures.
7. [Across experiments](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t7-across-experiments.md): the catalog, SQL, the evidence trace, pruning.
8. [Extending barnet](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t8-extending.md): your own topology and metric, and their contract checks.
9. [A paper figure](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t9-paper-figure.md): figures with provenance, as PDF, PNG and PGF for LaTeX.
10. [A network study](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t10-network-study.md): an outcome against network measures across small worlds, then a controlled design at fixed degrees.
11. [Agents and their place in the network](https://github.com/arodmor/barnet/blob/main/docs/tutorials/t11-agents.md): the agent table, centrality against price, depths by place.

## Citing

If you use barnet in your research, please cite it; [`CITATION.cff`](https://github.com/arodmor/barnet/blob/main/CITATION.cff) has the details.

## Contributing

See [`CONTRIBUTING.md`](https://github.com/arodmor/barnet/blob/main/CONTRIBUTING.md). The project follows the [code of conduct](https://github.com/arodmor/barnet/blob/main/CODE_OF_CONDUCT.md).

## Links

- Documentation: https://barnet.readthedocs.io
- Source: https://github.com/arodmor/barnet
- Issues: https://github.com/arodmor/barnet/issues
- Changelog: https://github.com/arodmor/barnet/blob/main/CHANGELOG.md

## License

MIT; see [`LICENSE`](https://github.com/arodmor/barnet/blob/main/LICENSE).
