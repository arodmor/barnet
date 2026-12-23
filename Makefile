# Quality gates. CONSTRAINTS.md is the canonical source for what runs where and why;
# these targets mirror it.
#   make check-fast   after every edit (seconds): format, lint, types
#   make check        before claiming a task done: check-fast + tests (+ coverage) + floor guard
#   make dist-check   build, install the wheel cleanly, run the quickstart, check provenance
#   make docs         build the documentation (warnings are errors); docs-linkcheck checks its links
#   make public-content  check the tree is fit to publish (scripts/public_content.py)
#   make bench        the scale benchmark, run at review (not in CI): runs at 1,000 agents
# Conjecture checks live in the research projects that declare them (`make conjectures` there).

BASE ?= origin/main
COV := $(if $(wildcard src/barnet),--cov --cov-report=term-missing --cov-fail-under=90,)

.PHONY: check-fast check test floor-guard dist-check docs docs-linkcheck public-content bench

check-fast:
	uv run ruff format --check .
	uv run ruff check .
	uv run pyright

test:
	uv run pytest -m "not conjecture_check" -n 4 $(COV)

floor-guard:
	uv run python scripts/floor_guard.py --base $(BASE)

check: check-fast test floor-guard

dist-check:
	uv run python scripts/dist_check.py

docs:
	uv run --group docs sphinx-build -E -W --keep-going -b html docs docs/_build/html

docs-linkcheck:
	uv run --group docs sphinx-build -W --keep-going -b linkcheck docs docs/_build/linkcheck

public-content:
	uv run python scripts/public_content.py check .

bench:
	uv run python scripts/bench.py $(BENCH_ARGS)
