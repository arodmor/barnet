# Tutorials

Eleven notebooks that teach barnet in order, from a first market to a network study. Each runs in under a minute, and each can be downloaded as a Jupyter notebook to run and change.

- **T1–T4** learn the model and how barnet evaluates it, on Talamàs's Market W and small random markets.
- **T5–T9** grow a small research project: experiments, sensitivity, the store, an extension of barnet, and a paper figure.
- **T10–T11** study networks: an outcome against network measures, a controlled design, and agents' outcomes against their place in the network.

The tutorials are Jupyter notebooks. A cell that starts with `!` runs a shell command
(`!barnet run ...` is `barnet run ...` in a terminal), and one that starts with
`%%writefile NAME` writes the rest of the cell to the file `NAME`; outside Jupyter, do
the same by hand.

For a single task, the {doc}`../how-to/index` are shorter; for the reasons behind the model, see {doc}`../explanation/index`.

```{toctree}
:maxdepth: 1

t1-first-market
t2-depth-k-agents
t3-exact-symbolic-float
t4-simulator
t5-experiments
t6-sensitivity
t7-across-experiments
t8-extending
t9-paper-figure
t10-network-study
t11-agents
```
