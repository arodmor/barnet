# See ../__init__.pyi. The result maps S1, S1_conf, ST and ST_conf to arrays.
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

def analyze(
    problem: Mapping[str, object],
    y: npt.NDArray[np.float64],
    /,
    calc_second_order: bool = True,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    print_to_console: bool = False,
    parallel: bool = False,
    n_processors: int | None = None,
    keep_resamples: bool = False,
    seed: int | None = None,
) -> Mapping[str, npt.NDArray[np.float64]]: ...
