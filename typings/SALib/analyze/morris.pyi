# See ../__init__.pyi. The result maps mu, mu_star, sigma and mu_star_conf to arrays
# (and names to the parameter names).
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

def analyze(
    problem: Mapping[str, object],
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    /,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    scaled: bool = False,
    print_to_console: bool = False,
    num_levels: int = 4,
    seed: int | None = None,
) -> Mapping[str, npt.NDArray[np.float64]]: ...
