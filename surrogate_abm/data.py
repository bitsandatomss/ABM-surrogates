"""Trajectory generation and dataset construction."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from .ca.elementary import evolve, random_states, rule_tables


MACRO_FEATURE_NAMES = ("density", "activity", "block_entropy", "domain_walls")


@dataclass
class TrajectorySet:
    """A batch of exact trajectories with one rule per trajectory."""

    states: np.ndarray  # (n, steps + 1, width)
    rules: np.ndarray  # (n,)
    width: int
    steps: int

    @property
    def n(self) -> int:
        return int(self.states.shape[0])

    def initial(self) -> np.ndarray:
        return self.states[:, 0]

    def groups(self) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for rule in np.unique(self.rules):
            out[int(rule)] = np.flatnonzero(self.rules == rule)
        return out


@dataclass
class TransitionDataset:
    """Flattened local transitions ``(neighbourhood, rule) -> next centre``."""

    nb_idx: np.ndarray  # (m,) int64
    tt: np.ndarray  # (m, 8) float32
    y: np.ndarray  # (m,) float32
    rule: np.ndarray  # (m,)
    radius: int

    def __len__(self) -> int:
        return int(self.y.shape[0])

    @property
    def n_patterns(self) -> int:
        return 1 << (2 * self.radius + 1)

    def one_hot(self) -> np.ndarray:
        eye = np.eye(self.n_patterns, dtype=np.float32)
        return eye[self.nb_idx]


def make_trajectory_set(
    rules: Sequence[int] | np.ndarray,
    ics_per_rule: int,
    width: int,
    steps: int,
    density: float = 0.5,
    boundary: str = "periodic",
    rng: np.random.Generator | None = None,
) -> TrajectorySet:
    rng = np.random.default_rng(0) if rng is None else rng
    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    n = rules.size * int(ics_per_rule)
    rule_ids = np.repeat(rules, int(ics_per_rule))
    initial = random_states(n, width, density=density, rng=rng)
    states = evolve(initial, rule_ids, steps, boundary=boundary)
    # evolve returns (time, batch, width); TrajectorySet stores (batch, time, width).
    states = np.transpose(states, (1, 0, 2))
    return TrajectorySet(
        states=states, rules=rule_ids, width=int(width), steps=int(steps)
    )


def neighborhood_at(
    states: np.ndarray,
    positions: np.ndarray,
    radius: int = 1,
    boundary: str = "periodic",
) -> np.ndarray:
    """Neighbourhood code for selected cells, without materialising full rows."""

    states = np.asarray(states, dtype=np.uint8)
    positions = np.asarray(positions, dtype=np.int64)
    if states.ndim != 2:
        raise ValueError("states must have shape (n, width)")
    if positions.shape != (states.shape[0],):
        raise ValueError("positions must have one entry per row")
    width = states.shape[1]
    rows = np.arange(states.shape[0])

    idx = np.zeros(states.shape[0], dtype=np.uint16)
    for offset in range(-int(radius), int(radius) + 1):
        shifted = positions + offset
        if boundary == "periodic":
            shifted = np.mod(shifted, width)
            values = states[rows, shifted]
        elif boundary == "null":
            valid = (shifted >= 0) & (shifted < width)
            values = states[rows, np.clip(shifted, 0, width - 1)]
            values = np.where(valid, values, 0)
        else:
            raise ValueError(f"unknown boundary condition: {boundary!r}")
        idx = (idx << 1) | values.astype(np.uint16)
    return idx.astype(np.int64)


def make_transition_dataset(
    trajset: TrajectorySet,
    radius: int = 1,
    budget: int = 120_000,
    boundary: str = "periodic",
    rng: np.random.Generator | None = None,
) -> TransitionDataset:
    """Sample transitions uniformly from all cells, times and trajectories."""

    rng = np.random.default_rng(0) if rng is None else rng
    states = trajset.states
    n, time_points, width = states.shape
    time_steps = time_points - 1
    total = n * time_steps * width
    if total <= 0:
        raise ValueError("empty trajectory set")
    size = min(int(budget), int(total))
    flat = rng.choice(total, size=size, replace=False)

    per_traj = time_steps * width
    traj_idx = flat // per_traj
    rem = flat % per_traj
    time_idx = rem // width
    position = rem % width

    previous = states[traj_idx, time_idx]  # (size, width)
    following = states[traj_idx, time_idx + 1]
    rows = np.arange(size)
    nb_idx = neighborhood_at(
        previous, position, radius=radius, boundary=boundary
    )
    y = following[rows, position].astype(np.float32)
    tt = rule_tables(trajset.rules[traj_idx]).astype(np.float32)

    return TransitionDataset(
        nb_idx=nb_idx,
        tt=tt,
        y=y,
        rule=trajset.rules[traj_idx],
        radius=int(radius),
    )


def make_macro_sequences(
    trajset: TrajectorySet,
    block_size: int = 4,
) -> np.ndarray:
    """Return macro observables with shape ``(n, steps + 1, n_features)``."""

    from .ca.metrics import macro_series_1d

    trajectory_time_first = np.transpose(trajset.states, (1, 0, 2))
    series = macro_series_1d(trajectory_time_first, block_size=block_size)
    features = np.stack([series[name] for name in MACRO_FEATURE_NAMES], axis=-1)
    # macro_series_1d returns (time, batch, features); reorder to (batch, time, features).
    return np.transpose(features, (1, 0, 2)).astype(np.float32)


def split_rules(
    rules: Sequence[int],
    holdout_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split a rule family into seen and held-out rules."""

    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    if rules.size < 2:
        return rules.copy(), np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(rules.size)
    n_holdout = int(round(rules.size * float(holdout_fraction)))
    n_holdout = max(1, min(n_holdout, rules.size - 1))
    holdout = np.sort(rules[perm[:n_holdout]])
    train = np.sort(rules[perm[n_holdout:]])
    return train, holdout
