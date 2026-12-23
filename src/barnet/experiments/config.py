"""Experiment configurations: a base run, axes over its fields, replications and seeds.

An experiment's **grid points** are the base run configuration with the fields named by
its axes overridden: separate axes (and zip groups) combine as a Cartesian product, the
last varying fastest; the axes of a zip group vary together. With a ``sample`` block,
every grid point (an arm) is also taken at every **sample point**
(``barnet.experiments.sampling``), with the sampled fields overridden too. Every
resulting run configuration is validated when the experiment configuration is, so an
invalid experiment fails before anything runs.
"""

import copy
import itertools
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

from pydantic import Field, JsonValue, ValidationError, model_validator

from barnet.agent_table import AgentTableConfig
from barnet.agents import FullyRational, Population, populations
from barnet.components import Component
from barnet.experiments.provenance import PACKAGES
from barnet.experiments.sampling import SampledValue, SampleSettings, paths_overlap
from barnet.experiments.simulation import SimulationSettings
from barnet.metric_columns import Metric, columns_of, default_metrics, smooth_columns_of
from barnet.metric_columns import metrics as metric_kinds
from barnet.run_config import RunConfig

#: Columns every results table has besides its axes and metrics: identity and
#: provenance.
FIXED_COLUMNS = (
    "grid_point",
    "sample_point",
    "replication",
    "run_seed",
    "reference",
    "mode",
    "run_id",
    "commit",
    "dirty",
    "code_fingerprint",
    "python",
    *(f"version.{package}" for package in PACKAGES),
    "wall_time",
    "started_at",
    "sim.periods",
    "sim.warmup",
    "sim.rhat",
    "sim.half_width",
    "sim.target_met",
)


class Axis(Component):
    """One field of the run configuration, by dotted path, and the values it takes.

    Parameters
    ----------
    path
        The field's dotted path in the run configuration, e.g. ``"population.depth"``.
    values
        The values it takes, in order.
    labels
        Names for the values in the results table, one per value; by default the values
        themselves.
    """

    path: str = Field(min_length=1)
    values: tuple[JsonValue, ...] = Field(min_length=1)
    labels: tuple[str, ...] | None = None

    @property
    def segments(self) -> tuple[str, ...]:
        """The path's field names, outermost first."""
        return tuple(self.path.split("."))

    @property
    def on_population(self) -> bool:
        """Whether the axis sets the population or one of its fields."""
        return self.segments[0] == "population"

    def overlaps(self, other: "Axis") -> bool:
        """Return whether the two axes set the same field, or one sets a part of the other's.

        Parameters
        ----------
        other
            Another axis.

        Returns
        -------
        bool
            Whether their paths overlap.
        """
        return paths_overlap(self.path, other.path)

    @model_validator(mode="after")
    def _check_labels(self) -> Self:
        if self.labels is not None and len(self.labels) != len(self.values):
            raise ValueError(f"axis {self.path!r} needs one label per value")
        return self


class Zip(Component):
    """Axes that vary together: the i-th grid point takes the i-th value of each.

    Parameters
    ----------
    zip
        The axes, all with the same number of values.
    """

    zip: tuple[Axis, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_lengths(self) -> Self:
        if len({len(axis.values) for axis in self.zip}) != 1:
            paths = [axis.path for axis in self.zip]
            raise ValueError(f"the axes of a zip group need equal lengths: {paths}")
        return self


@dataclass(frozen=True)
class Assignment:
    """One axis's value at a grid point, with its label (if the axis has labels)."""

    axis: Axis
    index: int

    @property
    def value(self) -> JsonValue:
        """The value the axis takes."""
        return self.axis.values[self.index]

    @property
    def label(self) -> str | None:
        """The value's label, if the axis has labels."""
        return None if self.axis.labels is None else self.axis.labels[self.index]


@dataclass(frozen=True)
class GridPoint:
    """A grid point: its position, the axis values it takes, and its run configuration.

    Parameters
    ----------
    index
        The point's position in the grid, from 0.
    assignments
        The axis values it takes.
    run
        Its run configuration, with every value set.
    sample_point
        In a sampled experiment, the index of its sample point; otherwise ``None``.
    sampled
        The sampled fields' values at that point, as (path, value) pairs.
    """

    index: int
    assignments: tuple[Assignment, ...]
    run: RunConfig
    sample_point: int | None = None
    sampled: tuple[tuple[str, SampledValue], ...] = ()


def _describe(index: int, assignments: tuple[Assignment, ...]) -> str:
    values = ", ".join(f"{a.axis.path}={json.dumps(a.value)}" for a in assignments)
    return f"grid point {index} ({values})"


class CrossCheck(Component):
    """Which share of runs to cross-check by simulation, and for how many periods.

    Parameters
    ----------
    fraction
        The share of runs to cross-check, in [0, 1].
    periods
        The periods each cross-check simulates.
    """

    fraction: float = Field(ge=0, le=1)
    periods: int = Field(ge=1)


class ExperimentConfig(Component):
    """An experiment: what to run, how often, with which seeds, and what to measure.

    Parameters
    ----------
    kind
        ``"experiment"``, so stored configurations name what they describe.
    schema_version
        The configuration schema's version.
    name
        The experiment's name, also the name of its directory in the store.
    base
        The run configuration that the axes and the sample vary.
    axes
        The grid: each axis, or zip of axes, multiplies the runs.
    replications
        The number of replications (run seeds) per grid point.
    seed
        The experiment seed, from which every run seed is drawn.
    pairing
        ``"common"``: every grid point of a replication shares its run seed (common
        random numbers); ``"independent"``: each grid point gets its own seeds.
    reference
        The population of the reference runs, which play each run's market and seed and
        are the benchmark of the gap metrics.
    metrics
        The metrics to record; by default every built-in metric but ``network`` and
        ``breakdown_cost``.
    cross_check
        If given, that share of runs is also simulated and compared with its exact
        values (``barnet.experiments.cross_checks``). Refused when a grid or sample
        point has a positive breakdown cost.
    simulation
        If given, every run other than the reference runs is simulated in chains to a
        precision target instead of evaluated exactly. Refused when a grid or sample
        point has a positive breakdown cost.
    sample
        If given, every grid point is taken at every sample point of the sampled fields,
        with common seeds.
    study
        The study that ``barnet analyze`` runs on the results; it changes no run.
    agents
        If given, the agent table is recorded too: one row per run and agent, with the
        agent-level measures and agent outcomes it names (``barnet.agent_table``). With
        ``simulation``, a simulated run's rows hold pooled estimates, and the agents'
        intervals are stored beside them (``agent_intervals.parquet``).

    Examples
    --------
    Market W at depths 1, 2 and infinity (``None``), two replications each:

    >>> from barnet import talamas_w
    >>> from barnet.experiments import ExperimentConfig, experiment_size
    >>> config = ExperimentConfig.model_validate({
    ...     "name": "w-depth",
    ...     "base": {
    ...         "market": talamas_w(delta=0.95).model_dump(mode="json"),
    ...         "population": {"kind": "local_talamas", "depth": 1},
    ...     },
    ...     "axes": [{"path": "population.depth", "values": [1, 2, None]}],
    ...     "replications": 2,
    ...     "seed": 1,
    ...     "metrics": [{"kind": "rates"}],
    ... })
    >>> [point.run.population.depth for point in config.grid()]
    [1, 2, None]
    >>> experiment_size(config)  # population runs, reference runs
    (6, 2)
    """

    kind: Literal["experiment"] = "experiment"
    schema_version: Literal[1] = 1
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    base: RunConfig
    axes: tuple[Axis | Zip, ...] = ()
    replications: int = Field(default=1, ge=1)
    seed: int = Field(ge=0)
    pairing: Literal["common", "independent"] = "common"
    reference: Annotated[Population, populations] = FullyRational()
    metrics: tuple[Annotated[Metric, metric_kinds], ...] = default_metrics()
    cross_check: CrossCheck | None = None
    simulation: SimulationSettings | None = None
    sample: SampleSettings | None = None
    study: str | None = None
    agents: AgentTableConfig | None = None

    @property
    def axis_list(self) -> tuple[Axis, ...]:
        """Every axis, zip groups flattened, in the order of ``axes``."""
        return tuple(a for group in self.axes for a in _members(group))

    @model_validator(mode="after")
    def _check(self) -> Self:
        for a, b in itertools.combinations(self.axis_list, 2):
            if a.overlaps(b):
                raise ValueError(f"axis paths overlap: {a.path!r} and {b.path!r}")
        paths = [axis.path for axis in self.axis_list]
        if self.sample is not None:
            if self.pairing != "common":
                raise ValueError("a sample needs common pairing: one seed per replication")
            for parameter in self.sample.parameters:
                for axis in self.axis_list:
                    if paths_overlap(axis.path, parameter.path):
                        raise ValueError(
                            f"a sample path and an axis overlap: {parameter.path!r} and "
                            f"{axis.path!r}"
                        )
            paths += self.sample_paths
        columns = [*FIXED_COLUMNS, *paths, *columns_of(self.metrics)]
        repeated = sorted({c for c in columns if columns.count(c) > 1})
        if repeated:
            raise ValueError(f"columns would repeat: {repeated}")
        if self.simulation is not None:
            self._check_simulation(self.simulation)
        for point in self.grid():
            self._check_costs(point)
        return self

    def _check_costs(self, point: GridPoint) -> None:
        """Refuse simulating a point with breakdown costs: only exact evaluation has them."""
        if not point.run.market.breakdown_cost.positive:
            return
        for name, block in (("simulation", self.simulation), ("cross_check", self.cross_check)):
            if block is not None:
                where = _describe(point.index, point.assignments)
                if point.sample_point is not None:
                    where += f", sample point {point.sample_point}"
                raise ValueError(
                    f"{where}: a {name} block cannot simulate breakdown costs; runs with "
                    "a positive cost are evaluated in exact mode only"
                )

    def _check_simulation(self, simulation: SimulationSettings) -> None:
        known = set(columns_of(self.metrics))
        unknown = [c for c in simulation.tracked(known) if c not in known]
        if unknown:
            raise ValueError(f"simulation metrics are not metric columns: {unknown}")
        target = simulation.target.metric
        if target not in smooth_columns_of(self.metrics):
            raise ValueError(f"the precision target {target!r} is not smooth: it gets no interval")

    @property
    def sample_paths(self) -> tuple[str, ...]:
        """The sampled fields' paths (none without a sample)."""
        return () if self.sample is None else tuple(p.path for p in self.sample.parameters)

    def sample_points(self) -> tuple[dict[str, SampledValue], ...]:
        """Return the sampled fields' values at each sample point (none without a sample).

        Returns
        -------
        tuple of dict
            Each sample point's values, by path.
        """
        return () if self.sample is None else self.sample.draw(self.seed).values

    def grid(self) -> Iterator[GridPoint]:
        """Yield the grid points in order, each validated as a run configuration.

        In a sampled experiment each grid point is yielded once per sample point, sample
        points varying fastest.

        Yields
        ------
        GridPoint
            Each grid point, in order.

        Raises
        ------
        ValueError
            If a grid point sets a field the base run configuration lacks, or is not a
            valid run configuration; the message names the grid point (and the sample
            point).
        """
        samples = self.sample_points()
        for point in self._arms():
            if not samples:
                yield point
                continue
            data = point.run.model_dump(mode="json")
            for s, values in enumerate(samples):
                sampled = copy.deepcopy(data)
                where = f"{_describe(point.index, point.assignments)}, sample point {s}"
                for path, value in values.items():
                    segments = tuple(path.split("."))
                    if not _has_path(sampled, segments):
                        raise ValueError(
                            f"{where}: unknown path {path!r} in the base run configuration"
                        )
                    _set(sampled, segments, value)
                try:
                    run = RunConfig.model_validate(sampled)
                except ValidationError as error:
                    raise ValueError(f"{where}: {error}") from None
                yield GridPoint(point.index, point.assignments, run, s, tuple(values.items()))

    def _arms(self) -> Iterator[GridPoint]:
        """Yield the grid points of the axes alone, each validated as a run configuration."""
        base = self.base.model_dump(mode="json")
        ranges = [range(len(_members(group)[0].values)) for group in self.axes]
        for index, choice in enumerate(itertools.product(*ranges)):
            assignments = tuple(
                Assignment(axis, i)
                for group, i in zip(self.axes, choice, strict=True)
                for axis in _members(group)
            )
            data = copy.deepcopy(base)
            for assignment in assignments:
                if not _has_path(data, assignment.axis.segments):
                    raise ValueError(
                        f"{_describe(index, assignments)}: unknown path "
                        f"{assignment.axis.path!r} in the base run configuration"
                    )
                _set(data, assignment.axis.segments, assignment.value)
            try:
                run = RunConfig.model_validate(data)
            except ValidationError as error:
                raise ValueError(f"{_describe(index, assignments)}: {error}") from None
            yield GridPoint(index, assignments, run)


def _members(group: Axis | Zip) -> tuple[Axis, ...]:
    return group.zip if isinstance(group, Zip) else (group,)


def _has_path(data: dict[str, Any], segments: tuple[str, ...]) -> bool:
    node: Any = data
    for key in segments:
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]  # pyright: ignore[reportUnknownVariableType]  reason: JSON data
    return True


def _set(data: dict[str, Any], segments: tuple[str, ...], value: JsonValue | SampledValue) -> None:
    *parents, last = segments
    node = data
    for key in parents:
        node = node[key]
    node[last] = value
