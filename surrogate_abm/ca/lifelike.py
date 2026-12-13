"""Exact two-dimensional Life-like cellular automata."""

from __future__ import annotations

import numpy as np


LIFELIKE_RULES: dict[str, str] = {
    "life": "B3/S23",
    "highlife": "B36/S23",
    "seeds": "B2/S",
    "daynight": "B3678/S34678",
    "lifewithoutdeath": "B3/S012345678",
    "maze": "B3/S12345",
    "coral": "B3/S45678",
    "anneal": "B4678/S35678",
    "replicator": "B1357/S1357",
    "move": "B368/S245",
}


def rule_from_string(spec: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Parse a rule such as ``"B3/S23"`` into (birth, survival) tuples."""

    text = spec.upper().replace(" ", "")
    if "/" not in text:
        raise ValueError(f"invalid Life-like rule: {spec!r}")
    birth_text, survive_text = text.split("/", 1)
    birth_text = birth_text.lstrip("B")
    survive_text = survive_text.lstrip("S")
    birth = tuple(sorted({int(ch) for ch in birth_text if ch.isdigit()}))
    survive = tuple(sorted({int(ch) for ch in survive_text if ch.isdigit()}))
    if any(b < 0 or b > 8 for b in birth + survive):
        raise ValueError("neighbour counts must be in 0..8")
    return birth, survive


def _as_batch(grid: np.ndarray) -> tuple[np.ndarray, bool]:
    grid = np.asarray(grid, dtype=np.uint8)
    single = grid.ndim == 2
    if single:
        grid = grid[None, ...]
    if grid.ndim != 3:
        raise ValueError("grid must have shape (height, width) or (batch, height, width)")
    return grid, single


def neighbour_count(grid: np.ndarray, boundary: str = "periodic") -> np.ndarray:
    grid, single = _as_batch(grid)
    if boundary in {"periodic", "wrap"}:
        mode = "wrap"
    elif boundary in {"fixed", "null"}:
        mode = "constant"
    else:
        raise ValueError(f"unknown boundary condition: {boundary!r}")
    if mode == "constant":
        padded = np.pad(grid, ((0, 0), (1, 1), (1, 1)), mode=mode, constant_values=0)
    else:
        padded = np.pad(grid, ((0, 0), (1, 1), (1, 1)), mode=mode)
    _, height, width = grid.shape
    count = np.zeros_like(grid, dtype=np.uint8)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            count += padded[
                :, 1 + di : 1 + di + height, 1 + dj : 1 + dj + width
            ]
    return count[0] if single else count


def step(
    grid: np.ndarray,
    rule: str | tuple[tuple[int, ...], tuple[int, ...]],
    boundary: str = "periodic",
) -> np.ndarray:
    """Advance a Life-like automaton one step."""

    grid, single = _as_batch(grid)
    birth, survive = rule_from_string(rule) if isinstance(rule, str) else rule
    count = neighbour_count(grid, boundary=boundary)
    alive = grid.astype(bool)
    birth_mask = np.isin(count, np.asarray(birth, dtype=np.uint8))
    survive_mask = np.isin(count, np.asarray(survive, dtype=np.uint8))
    nxt = ((~alive & birth_mask) | (alive & survive_mask)).astype(np.uint8)
    return nxt[0] if single else nxt


def evolve(
    grid: np.ndarray,
    rule: str | tuple[tuple[int, ...], tuple[int, ...]],
    steps: int,
    boundary: str = "periodic",
) -> np.ndarray:
    """Run a Life-like automaton and return the full trajectory."""

    grid, single = _as_batch(grid)
    if steps < 0:
        raise ValueError("steps must be non-negative")
    parsed = rule_from_string(rule) if isinstance(rule, str) else rule
    batch, height, width = grid.shape
    out = np.empty((steps + 1, batch, height, width), dtype=np.uint8)
    out[0] = grid
    current = grid
    for t in range(steps):
        current = step(current, parsed, boundary=boundary)
        out[t + 1] = current
    return out[:, 0, :, :] if single else out


def random_grid(
    n: int,
    size: int,
    density: float = 0.3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample ``n`` random square grids."""

    rng = np.random.default_rng() if rng is None else rng
    return (rng.random((int(n), int(size), int(size))) < float(density)).astype(
        np.uint8
    )
