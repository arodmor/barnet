"""Generate the configuration reference: every configuration model and component, as JSON.

The docs build calls :func:`write` (``docs/conf.py``), which writes
``docs/reference/configuration.md`` and the JSON Schema of ``ExperimentConfig`` beside
it. Both are generated, never committed (``.gitignore``), so a new field or a newly
registered component appears without editing the page.

Each model gets a table of its fields: the JSON type with its constraints, the default
(or "required"), and the description from the model's numpydoc Parameters section.
"""

import inspect
import itertools
import json
import re
import types
import typing
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAliasType, Union, get_args, get_origin

import annotated_types
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from barnet import MarketConfig, RunConfig
from barnet.components import Registry
from barnet.experiments import (
    AgentTableConfig,
    Axis,
    CrossCheck,
    ExperimentConfig,
    FixedWarmup,
    MserWarmup,
    PrecisionTarget,
    SampleParameter,
    SampleSettings,
    SimulationSettings,
    Zip,
)
from barnet.registries import (
    agent_measures,
    agent_outcomes,
    boundary_rules,
    local_networks,
    metrics,
    network_measures,
    populations,
    sides_rules,
    topologies,
    type_assignments,
)

#: The generated page and schema, relative to the directory :func:`write` is given.
PAGE = "configuration.md"
SCHEMA = "experiment-config.schema.json"

#: The models of an experiment configuration, in reading order.
EXPERIMENT_MODELS: tuple[type[BaseModel], ...] = (
    ExperimentConfig,
    Axis,
    Zip,
    CrossCheck,
    SampleSettings,
    SampleParameter,
    SimulationSettings,
    MserWarmup,
    FixedWarmup,
    PrecisionTarget,
    AgentTableConfig,
)
RUN_MODELS: tuple[type[BaseModel], ...] = (RunConfig, MarketConfig)


@dataclass(frozen=True)
class RegistrySection:
    """A registry's section of the page: where it is linked from, and how it is named."""

    registry: Registry[Any]
    anchor: str
    title: str
    singular: str  # what a field of this kind is called: "a topology"
    used_in: str  # where configurations name its components


REGISTRIES: tuple[RegistrySection, ...] = (
    RegistrySection(topologies, "topologies", "Topologies", "a topology", "`market.topology`"),
    RegistrySection(
        type_assignments,
        "type-assignments",
        "Type assignments",
        "a type assignment",
        "`market.types`",
    ),
    RegistrySection(sides_rules, "sides-rules", "Sides rules", "a sides rule", "`market.sides`"),
    RegistrySection(
        populations, "populations", "Populations", "a population", "`population`, `reference`"
    ),
    RegistrySection(
        local_networks, "local-networks", "Local networks", "a local network", "`local_network`"
    ),
    RegistrySection(
        boundary_rules, "boundary-rules", "Boundary rules", "a boundary rule", "`boundary`"
    ),
    RegistrySection(metrics, "metrics", "Metrics", "a metric", "`metrics`"),
    RegistrySection(
        network_measures,
        "network-measures",
        "Network measures",
        "a network measure",
        "the `network` metric's `measures`",
    ),
    RegistrySection(
        agent_measures, "agent-measures", "Agent measures", "an agent measure", "`agents.measures`"
    ),
    RegistrySection(
        agent_outcomes, "agent-outcomes", "Agent outcomes", "an agent outcome", "`agents.outcomes`"
    ),
)

#: Defaults longer than this are described rather than printed.
LONGEST_DEFAULT = 40
#: How deep a type is unfolded before it is called "any JSON value".
MAX_DEPTH = 6

_ARITY = {2: "pair", 3: "triple"}

_SCALARS: dict[object, str] = {
    int: "integer",
    float: "number",
    str: "string",
    bool: "boolean",
    type(None): "null",
    Path: "path (string)",
}


def _registry_link(registry: object) -> str | None:
    for section in REGISTRIES:
        if section.registry is registry:
            return f"[{section.singular}](#config-{section.anchor})"
    return None


_BOUNDS = (
    (annotated_types.Ge, "ge", "≥"),
    (annotated_types.Gt, "gt", ">"),
    (annotated_types.Le, "le", "≤"),
    (annotated_types.Lt, "lt", "<"),
)


def _constraint(item: object) -> str | None:
    for cls, attribute, symbol in _BOUNDS:
        if isinstance(item, cls):
            return f"{symbol} {getattr(item, attribute)}"
    if isinstance(item, annotated_types.MinLen):
        return f"at least {item.min_length} long"
    if getattr(item, "allow_inf_nan", True) is False:
        return "finite"
    pattern: object = getattr(item, "pattern", None)
    return f"matching `{pattern}`" if isinstance(pattern, str) else None


def _with_metadata(described: str, metadata: typing.Iterable[object]) -> str:
    """Return a type's description with its metadata: a registry link or constraints."""
    items = list(metadata)
    for item in items:
        link = _registry_link(item)
        if link is not None:
            return link
    constraints = [c for c in map(_constraint, items) if c is not None]
    return ", ".join([described, *constraints])


def _describe_generic(origin: object, args: tuple[Any, ...], depth: int) -> str | None:
    """Return a parameterized type's description, or ``None`` for another origin."""
    inner = [describe(a, depth + 1) for a in args if a is not Ellipsis]
    if origin is typing.Annotated:
        return _with_metadata(inner[0], args[1:])
    if origin is Literal:
        return " or ".join(f"`{json.dumps(a)}`" for a in args)
    if origin is Union or origin is types.UnionType:
        return " or ".join(inner)
    if origin is tuple:
        homogeneous = args[-1] is Ellipsis
        name = "list" if homogeneous else _ARITY.get(len(inner), "tuple")
        return f"{name} of ({', '.join(inner)})"
    if origin is dict or origin is Mapping:
        return f"object of {inner[1]} by {inner[0]}"
    return None


def describe(annotation: object, depth: int = 0) -> str:
    """Return a field's type as a reader of a JSON configuration sees it."""
    # pydantic's JsonValue is recursive; a recursive alias also ends at MAX_DEPTH.
    if depth > MAX_DEPTH or getattr(annotation, "__name__", None) == "JsonValue":
        return "any JSON value"
    if isinstance(annotation, TypeAliasType):
        return describe(annotation.__value__, depth + 1)
    if annotation in _SCALARS:
        return _SCALARS[annotation]
    generic = _describe_generic(get_origin(annotation), get_args(annotation), depth)
    if generic is not None:
        return generic
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        return f"[`{annotation.__name__}`](#config-{annotation.__name__.lower()})"
    return f"`{annotation!r}`"


def _default(model: type[BaseModel], name: str) -> str:
    field = model.model_fields[name]
    if field.default is PydanticUndefined and field.default_factory is None:
        return "required"
    value: object = field.get_default(call_default_factory=True)
    items = typing.cast(tuple[object, ...], value) if isinstance(value, tuple) else ()
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    elif items and all(isinstance(v, BaseModel) for v in items):
        value = [typing.cast(BaseModel, v).model_dump(mode="json") for v in items]
    text = json.dumps(value, default=str)
    return "see the description" if len(text) > LONGEST_DEFAULT else f"`{text}`"


def _myst(text: str) -> str:
    """Return docstring text (reST) as MyST: roles such as ``:func:`f``` become ``{func}`f```."""
    return re.sub(r":(\w+):`", r"{\1}`", text)


def _docstring_parts(model: type[BaseModel]) -> tuple[str, dict[str, str]]:
    """Return a numpydoc docstring's summary and its Parameters' descriptions by name."""
    lines = (inspect.getdoc(model) or "").splitlines()
    summary = " ".join(itertools.takewhile(str.strip, lines))
    descriptions: dict[str, list[str]] = {}
    if "Parameters" in lines:
        start = lines.index("Parameters") + 2  # past the underline
        name = ""
        for index in range(start, len(lines)):
            line = lines[index]
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if following and set(following) == {"-"}:
                break  # the next section's title, over its underline
            if line and not line.startswith(" "):
                name = line
                descriptions[name] = []
            elif name and line.strip():
                descriptions[name].append(line.strip())
    parameters = {key: _myst(" ".join(words)) for key, words in descriptions.items()}
    return _myst(summary), parameters


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def model_section(model: type[BaseModel], heading: str = "###") -> str:
    """Return a model's section: a target, its name, summary and table of fields."""
    summary, descriptions = _docstring_parts(model)
    lines = [
        f"(config-{model.__name__.lower()})=",
        f"{heading} `{model.__name__}`",
        "",
        summary,
        "",
        "| Field | Type | Default | Description |",
        "| --- | --- | --- | --- |",
    ]
    for name, field in model.model_fields.items():
        described = _with_metadata(describe(field.annotation), field.metadata)
        row = [f"`{name}`", described, _default(model, name), descriptions.get(name, "")]
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return "\n".join(lines) + "\n"


def _nested(model: type[BaseModel]) -> Iterator[type[BaseModel]]:
    def walk(annotation: object) -> Iterator[type[BaseModel]]:
        if isinstance(annotation, TypeAliasType) and annotation.__name__ != "JsonValue":
            yield from walk(annotation.__value__)
        # An extension point's base is abstract; its registered kinds have sections.
        if (
            inspect.isclass(annotation)
            and issubclass(annotation, BaseModel)
            and not inspect.isabstract(annotation)
        ):
            yield annotation
        for arg in get_args(annotation):
            yield from walk(arg)

    for field in model.model_fields.values():
        yield from walk(field.annotation)


def page() -> str:
    """Return the configuration reference page (MyST Markdown)."""
    documented: list[type[BaseModel]] = [*EXPERIMENT_MODELS, *RUN_MODELS]
    parts = [
        "# Configurations\n",
        "Experiments are configured in JSON (or Python dictionaries) and validated by "
        "pydantic models. An experiment configuration nests a run configuration, which "
        "nests a market configuration; components (topologies, sides rules, type assignments, "
        "populations, local networks, boundary rules and metrics) are chosen by their "
        '`"kind"` from a registry, so a project can add its own '
        "(`barnet.registries`). This page is generated from the models and the "
        "registries.\n",
        f"The JSON Schema of an experiment configuration: {{download}}`{SCHEMA}`.\n",
        "## Experiments\n",
        *(model_section(m) for m in EXPERIMENT_MODELS),
        "## Runs and markets\n",
        *(model_section(m) for m in RUN_MODELS),
    ]
    for section in REGISTRIES:
        registry = section.registry
        parts += [
            f"(config-{section.anchor})=",
            f"## {section.title}\n",
            f"Chosen by `kind` in {section.used_in}. Registered kinds: "
            + ", ".join(f'`"{k}"`' for k in registry.kinds())
            + ".\n",
        ]
        for cls in registry.classes().values():
            parts.append(model_section(cls))
            documented.append(cls)
    nested: list[type[BaseModel]] = []
    for model in documented:
        for inner in _nested(model):
            if inner not in documented and inner not in nested:
                nested.append(inner)
                documented.append(inner)
    if nested:
        parts += ["## Nested models\n", *(model_section(m) for m in nested)]
    return "\n".join(parts)


def write(directory: Path) -> None:
    """Write the page and the JSON Schema of ``ExperimentConfig`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / PAGE).write_text(page())
    schema = ExperimentConfig.model_json_schema()
    (directory / SCHEMA).write_text(json.dumps(schema, indent=2) + "\n")
