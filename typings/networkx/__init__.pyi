# Minimal, hand-written stubs for the part of NetworkX that barnet uses (spring layouts
# of market networks, barnet.analysis.networks). NetworkX ships no type information;
# these stubs keep pyright strict without exceptions. Keep them small and accurate: add a
# name only when code needs it.

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

__version__: str

class Graph:
    def __init__(self) -> None: ...
    def add_nodes_from(self, nodes: Iterable[str], /) -> None: ...
    def add_edges_from(self, edges: Iterable[tuple[str, str]], /) -> None: ...

def spring_layout(
    graph: Graph,
    /,
    k: float | None = None,
    *,
    iterations: int = 50,
    seed: int | None = None,
) -> dict[str, npt.NDArray[np.float64]]: ...
