"""The component registries: where configurations look up a component by its ``kind``.

A project adds a component by subclassing the base of an extension point (for example
:class:`barnet.Topology`), giving it a ``kind`` default, and registering it in that
point's registry from a plugin module (``[tool.barnet] plugins``)::

    from typing import Literal

    from barnet import Topology
    from barnet.registries import topologies

    @topologies.register
    class Ladder(Topology):
        kind: Literal["ladder"] = "ladder"
        ...

Configurations then name it as ``{"kind": "ladder", ...}``.
"""

from barnet.agent_table import agent_outcomes
from barnet.agents import populations
from barnet.local_models import boundary_rules, local_networks
from barnet.metric_columns import metrics
from barnet.network_measures import agent_measures, network_measures
from barnet.sides import sides_rules
from barnet.topologies import topologies
from barnet.type_assignments import type_assignments

__all__ = [
    "agent_measures",
    "agent_outcomes",
    "boundary_rules",
    "local_networks",
    "metrics",
    "network_measures",
    "populations",
    "sides_rules",
    "topologies",
    "type_assignments",
]
