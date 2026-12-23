"""Named, reproducible random streams derived from a run's seed.

Every stochastic component of a run draws from its own named stream. The name is
hashed to a stable key (independent of Python's per-process hash randomization) and
combined with the run seed through NumPy's ``SeedSequence``, whose distinct spawn
keys give independent streams. Streams are therefore reproducible from the run seed
alone, unaffected by the order in which they are requested, and adding a new named
stream never changes the draws of existing ones.
"""

import hashlib
import operator
from typing import Any

import numpy as np


def stream(seed: int | np.integer[Any], name: str) -> np.random.Generator:
    """Return the random stream called ``name`` of the run with seed ``seed``.

    Parameters
    ----------
    seed
        The run seed, a non-negative integer (Python or NumPy integer type).
    name
        The stream's name, e.g. ``"types"`` or ``"proposers"``; non-empty.

    Returns
    -------
    numpy.random.Generator
        A fresh generator; equal ``(seed, name)`` pairs give identical draws.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer (``bool`` is rejected) or ``name`` is not a ``str``.
    ValueError
        If ``seed`` is negative or ``name`` is empty.
    """
    if isinstance(seed, bool | np.bool_):
        raise TypeError(f"seed must be an int, got bool: {seed!r}")
    try:
        value = operator.index(seed)
    except TypeError:
        raise TypeError(f"seed must be an int, got {type(seed).__name__}: {seed!r}") from None
    if value < 0:
        raise ValueError(f"seed must be non-negative, got {value}")
    if type(name) is not str:
        raise TypeError(f"stream name must be a str, got {type(name).__name__}: {name!r}")
    if not name:
        raise ValueError("stream name must be non-empty")
    sequence = np.random.SeedSequence(value, spawn_key=_key(name))
    return np.random.Generator(np.random.PCG64(sequence))


def child(rng: np.random.Generator, name: str) -> np.random.Generator:
    """Return the child stream called ``name`` of the generator ``rng``.

    The child extends ``rng``'s seed sequence by the name's key, as :func:`stream` does
    for a run seed, so it depends only on how ``rng`` was seeded and on ``name``: not on
    what ``rng`` has drawn, nor on other children. Drawing from it never advances
    ``rng``.

    Parameters
    ----------
    rng
        A generator seeded from a ``SeedSequence`` (any :func:`stream`, or
        ``numpy.random.default_rng(seed)``).
    name
        The child's name; non-empty.

    Returns
    -------
    numpy.random.Generator
        A fresh generator; equal parent seeding and ``name`` give identical draws.

    Raises
    ------
    TypeError
        If ``rng`` was not seeded from a ``SeedSequence``.
    ValueError
        If ``name`` is empty.

    Examples
    --------
    >>> from barnet.rng import child, stream
    >>> parent = stream(1, "topology")
    >>> first = child(parent, "rewired").random()
    >>> _ = parent.random()  # the parent's draws do not move the child
    >>> child(parent, "rewired").random() == first
    True
    """
    sequence = rng.bit_generator.seed_seq
    if not isinstance(sequence, np.random.SeedSequence):
        raise TypeError(f"the generator was not seeded from a SeedSequence: {sequence!r}")
    if not name:
        raise ValueError("stream name must be non-empty")
    spawned = np.random.SeedSequence(
        sequence.entropy,
        spawn_key=(*sequence.spawn_key, *_key(name)),
        pool_size=sequence.pool_size,
    )
    return np.random.Generator(np.random.PCG64(spawned))


def _key(name: str) -> tuple[int, ...]:
    """Return the stable spawn key of ``name``: its SHA-256 digest as 32-bit words."""
    digest = hashlib.sha256(name.encode()).digest()
    return tuple(int.from_bytes(digest[i : i + 4], "little") for i in range(0, len(digest), 4))
