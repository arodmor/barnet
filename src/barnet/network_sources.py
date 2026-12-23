"""Networks from outside barnet: any networkx generator, and networks from files.

The ``networkx`` topology calls a networkx generator by name with JSON parameters; the
``file`` topology reads an edge list or a GraphML file, checked against its SHA-256
digest. Both build a role-free :class:`~barnet.market.Network`, which a buyer-seller
market gives sides through its sides rule; a network whose nodes carry sides (a
networkx bipartite generator's ``bipartite`` attribute, or a file's group attribute
with values ``buyer`` and ``seller``) becomes a market as built.

A generator's output can change across networkx versions; each run records the
installed networkx version in its provenance.
"""

import functools
import hashlib
import inspect
import json
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self, cast, override

import networkx
import networkx.algorithms.bipartite.generators as bipartite_generators
import networkx.generators as general_generators
import numpy as np
from networkx.classes.graph import Graph
from networkx.exception import NetworkXException
from pydantic import AfterValidator, Field, JsonValue, PlainSerializer, model_validator

from barnet.market import Network
from barnet.topologies import Topology, topologies

#: The prefix that selects networkx's bipartite generators (``bipartite.random_graph``).
BIPARTITE_PREFIX = "bipartite."
#: Parameters barnet sets or forbids: the seed is drawn from the topology stream, and
#: the output is always an undirected simple graph.
RESERVED_PARAMETERS = ("seed", "create_using", "backend", "directed")
#: The seeds drawn for a networkx generator lie in [0, SEED_BOUND).
SEED_BOUND = 2**32

_nx: Any = networkx


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        items = cast("Mapping[str, object]", value)
        return MappingProxyType({k: _freeze(v) for k, v in items.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(v) for v in cast("Sequence[object]", value))
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        items = cast("Mapping[str, object]", value)
        return {k: _thaw(v) for k, v in items.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in cast("tuple[object, ...]", value)]
    return value


type Parameters = Annotated[
    Mapping[str, JsonValue],
    AfterValidator(_freeze),
    PlainSerializer(_thaw, return_type=dict[str, JsonValue]),
]


def resolve_generator(name: str) -> Callable[..., Any]:
    """Return the public networkx generator called ``name``.

    A name is looked up in ``networkx.generators``; with the prefix ``bipartite.``, in
    ``networkx.algorithms.bipartite.generators``. Only functions defined there count, not
    helpers those modules import.

    Parameters
    ----------
    name
        The generator's name, such as ``"watts_strogatz_graph"`` or
        ``"bipartite.random_graph"``.

    Returns
    -------
    callable
        The generator.

    Raises
    ------
    ValueError
        If no public generator has that name.
    """
    bipartite = name.startswith(BIPARTITE_PREFIX)
    module: Any = bipartite_generators if bipartite else general_generators
    package = "networkx.algorithms.bipartite" if bipartite else "networkx.generators"
    attribute = name.removeprefix(BIPARTITE_PREFIX)
    found: object = getattr(module, attribute, None)
    if (
        attribute.startswith("_")
        or not inspect.isfunction(found)
        or not found.__module__.startswith(package)
    ):
        raise ValueError(
            f"{name!r} is not a public networkx generator: name a function of "
            "networkx.generators, or of networkx.algorithms.bipartite.generators with the "
            f"prefix {BIPARTITE_PREFIX!r}"
        )
    return found


def _takes_seed(generator: Callable[..., Any]) -> bool:
    return "seed" in inspect.signature(generator).parameters


@functools.lru_cache(maxsize=256)
def _check_call(name: str, parameters: str) -> None:
    """Bind ``parameters`` to the generator and check one draw is a simple undirected graph.

    Cached by name and parameters (as canonical JSON): the check calls the generator once.
    """
    generator = resolve_generator(name)
    arguments: dict[str, Any] = json.loads(parameters)
    reserved = sorted(set(arguments) & set(RESERVED_PARAMETERS))
    if reserved:
        raise ValueError(
            f"parameter {reserved[0]!r} is set by barnet: the seed comes from the topology "
            "stream, and the network is always an undirected simple graph"
        )
    if _takes_seed(generator):
        arguments["seed"] = 0
    try:
        inspect.signature(generator).bind(**arguments)
    except TypeError as error:
        raise ValueError(
            f"the parameters do not fit networkx's {name}{inspect.signature(generator)}: {error}"
        ) from error
    try:
        graph = generator(**arguments)
    # What networkx raises for parameters it refuses; anything else is a bug and propagates.
    except (NetworkXException, ValueError, TypeError) as error:
        raise ValueError(f"networkx's {name} refused the parameters: {error}") from error
    _check_graph(graph, f"networkx's {name}")


def _check_graph(graph: "Graph[Hashable]", source: str) -> None:
    if graph.is_directed():
        raise ValueError(f"{source} gives a directed graph; barnet's networks are undirected")
    if graph.is_multigraph():
        raise ValueError(f"{source} gives a multigraph; barnet's networks have no repeated links")
    if any(u == v for u, v in graph.edges()):
        raise ValueError(
            f"{source} gives a graph with a self-loop; barnet's links join two agents"
        )


def _node_name(node: object) -> str:
    if isinstance(node, bool):
        return str(node)
    if isinstance(node, int):
        return f"i{node}"
    if isinstance(node, np.integer):
        return f"i{int(cast('np.int64', node))}"
    return str(node)


def network_from_graph(graph: "Graph[Hashable]", groups_attribute: str | None = None) -> Network:
    """Return the network of a simple undirected networkx graph.

    Integer nodes become ``i<k>``; other nodes their string form. Nodes keep the graph's
    order. With ``groups_attribute``, the nodes carrying it are grouped by its value
    (each group named by the value's string form).

    Parameters
    ----------
    graph
        A networkx graph, undirected and without repeated links or self-loops.
    groups_attribute
        A node attribute that names groups, or None.

    Returns
    -------
    Network
        The network.

    Raises
    ------
    ValueError
        If the graph is directed, a multigraph or has a self-loop, or two nodes have the
        same name.
    """
    _check_graph(graph, "the graph")
    names = {node: _node_name(node) for node in graph.nodes()}
    if len(set(names.values())) != len(names):
        raise ValueError("two of the graph's nodes have the same name as strings")
    groups: dict[str, list[str]] = {}
    if groups_attribute is not None:
        for node, data in graph.nodes(data=True):
            if groups_attribute in data:
                groups.setdefault(str(data[groups_attribute]), []).append(names[node])
    links = [(names[u], names[v]) for u, v in graph.edges()]
    return Network(
        tuple(names.values()), links, {name: tuple(members) for name, members in groups.items()}
    )


_SIDES = {"0": "buyer", "1": "seller"}


@topologies.register
class NetworkxTopology(Topology):
    """A network from any networkx generator, called by name with JSON parameters.

    The name must be a public generator of ``networkx.generators`` (``"grid_2d_graph"``,
    ``"watts_strogatz_graph"``, ...), or of ``networkx.algorithms.bipartite.generators``
    with the prefix ``bipartite.`` (``"bipartite.random_graph"``). The parameters must bind
    to its signature, and one draw must be a simple undirected graph: both are checked at
    validation. A generator with a ``seed`` parameter gets an integer drawn from the
    topology stream. Integer nodes become ``i<k>``, other nodes their string form; a
    bipartite generator's ``bipartite`` node attribute (0 and 1) gives the ``buyer`` and
    ``seller`` groups, so the network becomes a market as built.

    Parameters
    ----------
    kind
        The component's registered name, ``"networkx"``.
    generator
        The generator's name.
    parameters
        Its arguments, as a JSON object (``seed``, ``create_using``, ``backend`` and
        ``directed`` are barnet's).

    Raises
    ------
    ValueError
        If the generator is unknown, the parameters do not bind or are refused, or the
        output is directed, a multigraph or has a self-loop.

    Examples
    --------
    >>> import numpy as np
    >>> from barnet import NetworkxTopology
    >>> topology = NetworkxTopology(generator="cycle_graph", parameters={"n": 4})
    >>> topology.build(np.random.default_rng(0)).links
    (('i0', 'i1'), ('i0', 'i3'), ('i1', 'i2'), ('i2', 'i3'))
    """

    kind: Literal["networkx"] = "networkx"
    generator: str
    parameters: Parameters = Field(default_factory=lambda: MappingProxyType({}))

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_call(self.generator, self._canonical_parameters())
        return self

    def _canonical_parameters(self) -> str:
        return json.dumps(_thaw(self.parameters), sort_keys=True)

    @override
    def build(self, rng: np.random.Generator) -> Network:
        generator = resolve_generator(self.generator)
        arguments = cast("dict[str, Any]", _thaw(self.parameters))
        if _takes_seed(generator):
            arguments["seed"] = int(rng.integers(SEED_BOUND))
        network = network_from_graph(generator(**arguments), "bipartite")
        sides = {_SIDES.get(name, name): members for name, members in network.groups.items()}
        return Network(network.agents, network.links, sides)


def project_root() -> Path:
    """Return the project root: the nearest directory with a ``pyproject.toml``, upward.

    Returns
    -------
    Path
        That directory, or the working directory if none has a ``pyproject.toml``.
    """
    here = Path.cwd()
    return next((d for d in (here, *here.parents) if (d / "pyproject.toml").is_file()), here)


@topologies.register
class FileTopology(Topology):
    """A network read from a file: an edge list or GraphML, checked against its digest.

    The path is relative to the project root (:func:`project_root`); it must exist when
    the configuration is validated, and building fails if the file's SHA-256 digest is
    not ``sha256``, so a run cannot silently use a changed file. The path and digest are
    part of the configuration, hence of the run id and the provenance. An edge list has
    one link per line, two node names separated by whitespace (``#`` starts a comment);
    GraphML is read by networkx. With ``groups``, the nodes are grouped by that node
    attribute's value; values ``buyer`` and ``seller`` give the sides, so the network
    becomes a market as built.

    Parameters
    ----------
    kind
        The component's registered name, ``"file"``.
    path
        The file, relative to the project root.
    format
        ``"edgelist"`` or ``"graphml"``.
    sha256
        The file's SHA-256 digest, 64 hexadecimal digits (``sha256sum`` prints it).
    groups
        A node attribute that names groups (GraphML only), or None.

    Raises
    ------
    ValueError
        If the path is absolute or missing, or ``groups`` is given for an edge list; from
        :meth:`build`, if the digest differs or the graph is not simple and undirected.
    """

    kind: Literal["file"] = "file"
    path: str
    format: Literal["edgelist", "graphml"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    groups: str | None = None

    @model_validator(mode="after")
    def _check_path(self) -> Self:
        if Path(self.path).is_absolute():
            raise ValueError("the path must be relative to the project root, not absolute")
        if not (project_root() / self.path).is_file():
            raise ValueError(f"no file {self.path!r} under the project root {project_root()}")
        if self.groups is not None and self.format == "edgelist":
            raise ValueError("an edge list has no node attributes: groups needs GraphML")
        return self

    @override
    def build(self, rng: np.random.Generator) -> Network:
        file = project_root() / self.path
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise ValueError(
                f"the file {self.path!r} has SHA-256 digest {digest}, not the configured "
                f"{self.sha256}: it changed since the configuration was written"
            )
        if self.format == "edgelist":
            graph = _nx.read_edgelist(file, nodetype=str, data=False)
        else:
            graph = _nx.read_graphml(file)
        return network_from_graph(graph, self.groups)
