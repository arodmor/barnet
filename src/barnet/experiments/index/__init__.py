"""An index over the experiment store.

Derived from the store (``experiments/``) and the project (its committed
configurations, where its ``[tool.barnet]`` settings say) on every call, and never written
anywhere: the committed configurations and ``barnet run`` remain the way to recreate any
experiment. Four parts, one module each:

- :mod:`.catalog`: one row per stored experiment (``barnet index``);
- :mod:`.queries`: SQL over the stored tables through DuckDB (``barnet query``);
- :mod:`.evidence`: evidence lines linked to the experiments they cite
  (``barnet evidence``);
- :mod:`.prune`: unreferenced run-cache records (``barnet prune``).
"""

from barnet.experiments.index.catalog import (
    CatalogRow,
    StoreIndexError,
    catalog,
    committed_configs,
    stored_names,
)
from barnet.experiments.index.evidence import (
    STATUSES,
    Citation,
    Condition,
    EvidenceLine,
    EvidenceReport,
    TracedLine,
    evidence_files,
    parse_evidence,
    trace_evidence,
)
from barnet.experiments.index.prune import PruneEntry, PruneReport, prune
from barnet.experiments.index.queries import connect, query

__all__ = [
    "STATUSES",
    "CatalogRow",
    "Citation",
    "Condition",
    "EvidenceLine",
    "EvidenceReport",
    "PruneEntry",
    "PruneReport",
    "StoreIndexError",
    "TracedLine",
    "catalog",
    "committed_configs",
    "connect",
    "evidence_files",
    "parse_evidence",
    "prune",
    "query",
    "stored_names",
    "trace_evidence",
]
