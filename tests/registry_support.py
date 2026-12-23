"""The kinds barnet itself registers, apart from those tests and plugins add."""

from typing import Any

from barnet.components import Registry


def built_in_kinds(registry: Registry[Any]) -> set[str]:
    """Return the kinds in ``registry`` whose classes are defined in barnet's package.

    Tests register components of their own (broken ones for ``barnet.testing``, a
    plugin's), and registries are global, so a test about barnet's own kinds compares
    these rather than every registered kind.
    """
    return {k for k, c in registry.classes().items() if c.__module__.startswith("barnet.")}
