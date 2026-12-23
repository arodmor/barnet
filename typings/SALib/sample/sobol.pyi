# See ../__init__.pyi.
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

def sample(
    problem: Mapping[str, object],
    n: int,
    /,
    *,
    calc_second_order: bool = True,
    scramble: bool = True,
    skip_values: int = 0,
    seed: int | np.random.Generator | None = None,
) -> npt.NDArray[np.float64]: ...
