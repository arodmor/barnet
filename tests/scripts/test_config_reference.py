"""The configuration reference is generated from the models and the registries.

Every registered component and every field of every configuration
model appears, with its type, constraints, default and description.
"""

import json
from pathlib import Path

from pydantic import BaseModel

from barnet import CompleteBipartiteTopology, DepthBySide, RunConfig
from barnet.experiments import Axis, ExperimentConfig
from barnet.registries import (
    boundary_rules,
    local_networks,
    metrics,
    populations,
    topologies,
    type_assignments,
)
from tests.script_support import load_script

config_reference = load_script("config_reference")


def test_every_registered_component_has_a_section_under_its_kind():
    page = config_reference.page()
    for registry in (
        topologies,
        type_assignments,
        populations,
        local_networks,
        boundary_rules,
        metrics,
    ):
        for kind, cls in registry.classes().items():
            assert f'`"{kind}"`' in page
            assert f"(config-{cls.__name__.lower()})=" in page


def test_every_field_of_the_experiment_and_its_nested_models_is_listed():
    page = config_reference.page()
    for model in (ExperimentConfig, RunConfig, DepthBySide):
        assert f"(config-{model.__name__.lower()})=" in page
        for field in model.model_fields:
            assert f"| `{field}` |" in page, f"{model.__name__}.{field}"


def test_a_row_gives_the_type_with_its_constraints_the_default_and_the_description():
    section = config_reference.model_section(CompleteBipartiteTopology)
    row = next(line for line in section.splitlines() if line.startswith("| `n_b` |"))
    assert row == "| `n_b` | integer, ≥ 1 | required | The number of buyers, at least 1. |"
    kind = next(line for line in section.splitlines() if line.startswith("| `kind` |"))
    assert '`"complete_bipartite"`' in kind


def test_a_component_field_links_to_the_components_it_accepts():
    section = config_reference.model_section(RunConfig)
    row = next(line for line in section.splitlines() if line.startswith("| `population` |"))
    assert "[a population](#config-populations)" in row


def test_the_page_and_the_schema_are_written_into_the_directory(tmp_path: Path):
    config_reference.write(tmp_path)
    assert (tmp_path / "configuration.md").read_text() == config_reference.page()
    schema = json.loads((tmp_path / "experiment-config.schema.json").read_text())
    assert schema == ExperimentConfig.model_json_schema()


def test_a_field_that_takes_any_json_value_says_so():
    section = config_reference.model_section(Axis)
    row = next(line for line in section.splitlines() if line.startswith("| `values` |"))
    assert "list of (any JSON value), at least 1 long" in row


class _Probe(BaseModel):
    """A model whose docstring uses reST roles and has a section after Parameters.

    Parameters
    ----------
    size
        As :func:`barnet.evaluate` counts it.

    Raises
    ------
    ValueError
        Never.
    """

    size: int


def test_descriptions_read_as_myst_and_stop_at_the_next_section():
    section = config_reference.model_section(_Probe)
    row = next(line for line in section.splitlines() if line.startswith("| `size` |"))
    assert row.endswith("| As {func}`barnet.evaluate` counts it. |")
    assert "Raises" not in section
    assert "Never" not in section
