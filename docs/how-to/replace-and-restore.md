---
file_format: mystnb
kernelspec:
  name: python3
---

# Replace and restore a stored experiment

A stored results table backs the evidence that cites it, so `barnet run` does not
write over it by accident. This guide shows the refusal, how to replace a table
deliberately, and how to restore the one it replaced.

```{code-cell} python
:tags: [remove-cell]
import os
import tempfile

_directory = tempfile.TemporaryDirectory()
os.chdir(_directory.name)
%matplotlib inline
```

```{code-cell} python
import json
from pathlib import Path

from barnet import talamas_w

config = {
    "name": "w-depth",
    "base": {
        "market": talamas_w(delta=0.95).model_dump(mode="json"),
        "population": {"kind": "local_talamas", "depth": 1},
    },
    "axes": [{"path": "population.depth", "values": [1, 2, None]}],
    "replications": 2,
    "seed": 1,
    "metrics": [{"kind": "rates"}],
}
Path("w-depth.json").write_text(json.dumps(config, indent=2))
```

```{code-cell} python
!barnet run w-depth.json
```

## When `barnet run` refuses

`barnet run` refuses to write over a stored results table that the run would change,
that is, when the stored table's run ids differ from the new run's. That happens when
the code changed (the code fingerprint is part of every run id), when the
configuration changed under the same name, or when runs are added (more replications
or values). Here the configuration asks for a third replication:

```{code-cell} python
config["replications"] = 3
Path("w-depth.json").write_text(json.dumps(config, indent=2))
!barnet run w-depth.json; echo "exit code: $?"
```

The refusal comes before anything is computed, leaves the store unchanged and exits 1.
It says how many stored runs the new run drops, how many it would compute, and whether
the code or the configuration changed.

A rerun that changes nothing passes: it reuses every run and rewrites an identical
table. An interrupted first run has no table yet, so it resumes freely. An interrupted
`--replace` run has left the old table in place, so it resumes only with `--replace`
again. A stored table that cannot be read is refused too.

## Replace the table

To replace the table deliberately, pass `--replace`:

```{code-cell} python
!barnet run w-depth.json --replace
```

Only the new runs are computed; the others come from the run cache. The evidence the
old table backed now traces as `mismatch` (another R, or another commit), so update or
re-cite it.

To keep the stored experiment and run the new one beside it, give the configuration a
new name instead.

## Restore a replaced table

A replaced table's runs stay in the run cache until `barnet prune --apply` removes
them, so it can be restored before pruning: run its configuration from a checkout of
the commit its evidence cites, against the same store, with `--replace`. For example,
with a `git worktree` of barnet at that commit:

```bash
git worktree add ../barnet-at-cited a1b2c3d
cd ../barnet-at-cited
uv run barnet run /path/to/project/configs/w-depth.json --store /path/to/project/experiments --replace
```

Every run is reused from the cache, with its original provenance. Checkouts from
before the guard have no `--replace` flag and replace without it.

## See also

- [Query the store](query-the-store.md): `barnet prune` and the evidence trace.
- {func}`barnet.experiments.run_experiment` (its `replace` argument) and
  {class}`barnet.experiments.TableReplacementError`.
