"""Exact, vectorised elementary cellular automata.

An elementary cellular automaton (ECA) is a one-dimensional binary automaton
with radius-one neighbourhoods.  Rule ``r`` is an 8-bit number whose bit ``i``
is the next state for neighbourhood ``i = (left << 2) | (centre << 1) | right``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rule_table(rule: int) -> np.ndarray:
    """Truth table of an ECA rule, indexed by the 3-bit neighbourhood."""

    rule = int(rule) & 0xFF
    return ((rule >> np.arange(8, dtype=np.int64)) & 1).astype(np.uint8)


def rule_tables(rules: Sequence[int] | np.ndarray) -> np.ndarray:
    """Truth tables for a batch of rules, shape ``(len(rules), 8)``."""

    arr = np.asarray(rules, dtype=np.int64).reshape(-1) & 0xFF
    return ((arr[:, None] >> np.arange(8, dtype=np.int64)[None, :]) & 1).astype(
        np.uint8
    )


def _pad(state: np.ndarray, radius: int, boundary: str) -> np.ndarray:
    if boundary == "periodic":
        return np.pad(state, ((0, 0), (radius, radius)), mode="wrap")
    if boundary == "null":
        return np.pad(
            state, ((0, 0), (radius, radius)), mode="constant", constant_values=0
        )
    raise ValueError(f"unknown boundary condition: {boundary!r}")


def neighborhood_index(
    state: np.ndarray, radius: int = 1, boundary: str = "periodic"
) -> np.ndarray:
    """Encode each cell's radius-``r`` neighbourhood as an integer.

    The leftmost cell is the most significant bit, so for ``radius=1`` the
    encoding is exactly the ECA rule-table index.
    """

    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 1
    if single:
        state = state[None, :]
    if state.ndim != 2:
        raise ValueError("state must have shape (width,) or (batch, width)")
    radius = int(radius)
    if radius < 0:
        raise ValueError("radius must be non-negative")

    width = state.shape[1]
    padded = _pad(state, radius, boundary)
    idx = np.zeros_like(state, dtype=np.uint16)
    for offset in range(-radius, radius + 1):
        start = radius + offset
        idx = (idx << 1) | padded[:, start : start + width]
    return idx[0] if single else idx


def step(
    state: np.ndarray,
    rules: int | Sequence[int] | np.ndarray,
    boundary: str = "periodic",
) -> np.ndarray:
    """Advance one ECA step.

    ``state`` may be ``(width,)`` or ``(batch, width)``.  ``rules`` may be a
    scalar or one rule per batch row.
    """

    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 1
    batch = state[None, :] if single else state
    if batch.ndim != 2:
        raise ValueError("state must have shape (width,) or (batch, width)")
    batch_size = batch.shape[0]

    idx = neighborhood_index(batch, radius=1, boundary=boundary).astype(np.intp)
    if np.isscalar(rules):
        nxt = rule_table(int(rules))[idx]
    else:
        arr = np.asarray(rules, dtype=np.int64).reshape(-1)
        if arr.size == 1:
            nxt = rule_table(int(arr[0]))[idx]
        elif arr.size == batch_size:
            nxt = np.take_along_axis(rule_tables(arr), idx, axis=1)
        else:
            raise ValueError(
                "rules must be scalar, length one, or match the batch size"
            )
    return nxt[0] if single else nxt


def evolve(
    state: np.ndarray,
    rules: int | Sequence[int] | np.ndarray,
    steps: int,
    boundary: str = "periodic",
) -> np.ndarray:
    """Run an ECA for ``steps`` steps and return the full trajectory.

    Returns ``(steps + 1, width)`` for a single state and
    ``(steps + 1, batch, width)`` for a batch.  The output includes the initial
    condition at index 0.
    """

    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 1
    batch = state[None, :] if single else state
    if batch.ndim != 2:
        raise ValueError("state must have shape (width,) or (batch, width)")
    if steps < 0:
        raise ValueError("steps must be non-negative")

    batch_size, width = batch.shape
    if np.isscalar(rules):
        tables = rule_table(int(rules))
        per_row = False
    else:
        arr = np.asarray(rules, dtype=np.int64).reshape(-1)
        if arr.size == 1:
            tables = rule_table(int(arr[0]))
            per_row = False
        elif arr.size == batch_size:
            tables = rule_tables(arr)
            per_row = True
        else:
            raise ValueError(
                "rules must be scalar, length one, or match the batch size"
            )

    out = np.empty((steps + 1, batch_size, width), dtype=np.uint8)
    out[0] = batch
    current = batch
    for t in range(steps):
        idx = neighborhood_index(current, radius=1, boundary=boundary).astype(np.intp)
        if per_row:
            current = np.take_along_axis(tables, idx, axis=1)
        else:
            current = tables[idx]
        out[t + 1] = current
    return out[:, 0, :] if single else out


def random_states(
    n: int,
    width: int,
    density: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample ``n`` Bernoulli initial conditions of a given width."""

    rng = np.random.default_rng() if rng is None else rng
    return (rng.random((int(n), int(width))) < float(density)).astype(np.uint8)
