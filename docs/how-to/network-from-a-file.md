---
file_format: mystnb
kernelspec:
  name: python3
---

# Import a network from a file

A network observed in data enters barnet through the `file` topology: an edge list or a
GraphML file in your project, checked against its SHA-256 digest so that a run cannot
silently use a changed file.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

## An edge list

An edge list has one link per line: two node names separated by whitespace, `#`
starting a comment. Put it under the project root (the nearest directory upward with a
`pyproject.toml`; here, the working directory):

```{code-cell} python
from pathlib import Path

Path("data").mkdir(exist_ok=True)
Path("data/trades.edges").write_text(
    "# who traded with whom\n"
    "alice bob\nalice carol\ndave bob\ndave erin\nfrank carol\nfrank erin\n"
)
print(Path("data/trades.edges").read_text())
```

Its digest is what `sha256sum data/trades.edges` prints, or:

```{code-cell} python
import hashlib

digest = hashlib.sha256(Path("data/trades.edges").read_bytes()).hexdigest()
digest
```

The configuration names the file by its path relative to the project root, its format
and its digest. This network is bipartite, so the default sides rule 2-colors it into
buyers and sellers:

```{code-cell} python
from barnet import MarketConfig

config = MarketConfig.model_validate({
    "topology": {
        "kind": "file",
        "path": "data/trades.edges",
        "format": "edgelist",
        "sha256": digest,
    },
    "types": {"kind": "uniform"},
    "delta": 0.95,
})
market = config.build(1)
market.buyers, market.sellers
```

Which side is "buyer" is the 2-coloring's choice. To say it yourself, name the sides in
the file, as below.

## A changed file fails the run

The digest is part of the configuration, hence of the run id and the provenance. If
the file changes, building fails and says so:

```{code-cell} python
Path("data/trades.edges").write_text("alice bob\n")
try:
    config.build(1)
except ValueError as error:
    print(error)
```

## GraphML, with sides

GraphML carries node attributes. With `groups`, the nodes are grouped by that
attribute's values; values `buyer` and `seller` give the sides:

```{code-cell} python
import networkx as nx

graph = nx.Graph()
graph.add_nodes_from(["b1", "b2", "b3"], role="buyer")
graph.add_nodes_from(["s1", "s2"], role="seller")
graph.add_edges_from([("b1", "s1"), ("b2", "s1"), ("b2", "s2"), ("b3", "s2")])
nx.write_graphml(graph, "data/market.graphml")

config = MarketConfig.model_validate({
    "topology": {
        "kind": "file",
        "path": "data/market.graphml",
        "format": "graphml",
        "sha256": hashlib.sha256(Path("data/market.graphml").read_bytes()).hexdigest(),
        "groups": "role",
    },
    "types": {"kind": "uniform"},
    "delta": 0.95,
})
config.build(1).buyers
```

A network with an odd cycle (a network of firms, say, rather than of buyers and
sellers) needs a sides rule: see [Convert a non-bipartite network](convert-a-network.md).

## See also

- {class}`barnet.FileTopology` and the
  [configuration reference](../reference/configuration.md).
- [Use a networkx generator](use-a-networkx-generator.md).
