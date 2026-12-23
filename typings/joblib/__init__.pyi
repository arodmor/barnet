# Minimal, hand-written stubs for the part of joblib that barnet uses (parallel runs,
# barnet.experiments). joblib ships no type information; these stubs keep pyright strict
# without exceptions. Keep them small and accurate: add a name only when code needs it.

from collections.abc import Callable, Iterable
from typing import Any, Literal

type Task = tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]

class Parallel:
    def __init__(
        self,
        n_jobs: int | None = None,
        *,
        return_as: Literal["list", "generator", "generator_unordered"] = "list",
    ) -> None: ...
    def __call__(self, iterable: Iterable[Task]) -> Iterable[Any]: ...

def delayed[**P](function: Callable[P, Any]) -> Callable[P, Task]: ...
