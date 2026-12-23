"""The scale benchmark (``make bench``): runs at 1,000 agents, each with its reference run.

Each workload is one ``run_experiment`` of one replication (the population run and its
fully rational reference run, with the usual metrics) on a market of 1,000 agents: a
random regular market (d = 4) and a two-sided small-world market (d = 4, p = 0.1), at
depths 1 to 4 and unbounded. It runs at review, not in CI, where timing is noisy. The
time of each workload is the best of ``--repeat`` runs.

With ``--target SECONDS``, it fails if a workload takes longer (CONSTRAINTS, "Scale").
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from barnet.experiments import ExperimentConfig, run_experiment

TOPOLOGIES: dict[str, dict[str, Any]] = {
    "random regular, d = 4": {"kind": "random_regular", "m": 500, "d": 4},
    "small world, d = 4, rewiring 0.1": {
        "kind": "bipartite_small_world",
        "m": 500,
        "d": 4,
        "rewiring_probability": 0.1,
    },
}
DEPTHS: tuple[int | None, ...] = (1, 2, 3, 4, None)
METRICS = ("rates", "welfare", "price_moments", "dispersion_gap", "decomposition", "market")


def _config(topology: dict[str, Any], depth: int | None) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "bench",
            "seed": 1,
            "base": {
                "market": {"topology": topology, "types": {"kind": "uniform"}, "delta": 0.9},
                "population": {"kind": "local_talamas", "depth": depth},
            },
            "replications": 1,
            "metrics": [{"kind": kind} for kind in METRICS],
        }
    )


def _seconds(config: ExperimentConfig, repeat: int) -> float:
    times: list[float] = []
    for _ in range(repeat):
        with tempfile.TemporaryDirectory() as store:
            start = time.perf_counter()
            run_experiment(config, Path(store))
            times.append(time.perf_counter() - start)
    return min(times)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and print one line per workload.

    Parameters
    ----------
    argv
        The command-line arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        0, or 1 if a workload exceeds ``--target``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=None, help="seconds per workload")
    parser.add_argument("--repeat", type=int, default=3, help="runs per workload (best)")
    args = parser.parse_args(argv)
    slowest = 0.0
    for name, topology in TOPOLOGIES.items():
        for depth in DEPTHS:
            seconds = _seconds(_config(topology, depth), args.repeat)
            slowest = max(slowest, seconds)
            k = "∞" if depth is None else str(depth)
            sys.stdout.write(f"{name:28s} k = {k}: {seconds:6.2f} s\n")
            sys.stdout.flush()
    if args.target is not None and slowest > args.target:
        sys.stdout.write(
            f"FAIL: the slowest workload took {slowest:.2f} s, over {args.target} s\n"
        )
        return 1
    sys.stdout.write(f"slowest: {slowest:.2f} s\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
