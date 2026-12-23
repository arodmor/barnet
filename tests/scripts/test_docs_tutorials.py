"""The tutorials' downloads and time budget."""

import json
from pathlib import Path

from tests.script_support import load_script

docs_tutorials = load_script("docs_tutorials")

TUTORIAL = """---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# A tutorial

Some text.

```{code-cell} python
:tags: [remove-cell]
import os
```

```{code-cell} python
print(1 + 1)
```
"""


def test_each_tutorial_becomes_a_notebook_with_its_code_cells_and_no_outputs(tmp_path: Path):
    sources = tmp_path / "tutorials"
    sources.mkdir()
    (sources / "t1-a-tutorial.md").write_text(TUTORIAL)
    (sources / "index.md").write_text("# Tutorials\n")
    written = docs_tutorials.write_notebooks(sources, tmp_path / "out")
    assert [p.name for p in written] == ["t1-a-tutorial.ipynb"]
    notebook = json.loads(written[0].read_text())
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert ["".join(c["source"]) for c in code] == ["import os", "print(1 + 1)"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)


def test_only_tutorials_over_the_budget_are_reported():
    runtimes = {"tutorials/t1": 12.0, "tutorials/t2": 61.5, "how-to/x": 90.0, "tutorials/t3": None}
    assert docs_tutorials.over_budget(runtimes, budget=60) == [
        "tutorials/t2 took 61.5 s to execute; the budget is 60 s"
    ]
