# See ../__init__.pyi.
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

def sample(
    problem: Mapping[str, object],
    n: int,
    /,
    num_levels: int = 4,
    optimal_trajectories: int | None = None,
    local_optimization: bool = True,
    seed: int | np.random.Generator | None = None,
) -> npt.NDArray[np.float64]: ...
