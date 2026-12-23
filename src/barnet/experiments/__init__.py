"""The experiment layer (``design/05 §3.2``): declared experiments, run and stored."""

from barnet.agent_table import AgentTableConfig
from barnet.experiments.config import Axis, CrossCheck, ExperimentConfig, GridPoint, Zip
from barnet.experiments.cross_checks import CrossCheckResult, check_against_simulation
from barnet.experiments.project import (
    ProjectError,
    ProjectSettings,
    load_plugins,
    project_settings,
)
from barnet.experiments.provenance import ProvenanceError, code_fingerprint
from barnet.experiments.runner import (
    ExperimentResults,
    experiment_size,
    run_experiment,
    run_id,
    run_seed,
)
from barnet.experiments.sampling import Sample, SampleParameter, SampleSettings
from barnet.experiments.simulation import (
    FixedWarmup,
    MserWarmup,
    PrecisionTarget,
    SimulatedRun,
    SimulationSettings,
    simulate_run,
)
from barnet.experiments.store import (
    Replacement,
    StoredExperiment,
    TableReplacementError,
    load_results,
)

__all__ = [
    "AgentTableConfig",
    "Axis",
    "CrossCheck",
    "CrossCheckResult",
    "ExperimentConfig",
    "ExperimentResults",
    "FixedWarmup",
    "GridPoint",
    "MserWarmup",
    "PrecisionTarget",
    "ProjectError",
    "ProjectSettings",
    "ProvenanceError",
    "Replacement",
    "Sample",
    "SampleParameter",
    "SampleSettings",
    "SimulatedRun",
    "SimulationSettings",
    "StoredExperiment",
    "TableReplacementError",
    "Zip",
    "check_against_simulation",
    "code_fingerprint",
    "experiment_size",
    "load_plugins",
    "load_results",
    "project_settings",
    "run_experiment",
    "run_id",
    "run_seed",
    "simulate_run",
]
