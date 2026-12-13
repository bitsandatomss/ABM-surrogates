"""Compiled rule tables and surrogate rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from ..ca.elementary import neighborhood_index, rule_tables


def _as_state(state: np.ndarray) -> tuple[np.ndarray, bool]:
    state = np.asarray(state, dtype=np.uint8)
    single = state.ndim == 1
    if single:
        state = state[None, :]
    if state.ndim != 2:
        raise ValueError("state must have shape (width,) or (batch, width)")
    return state, single


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)


@dataclass
class RuleTable:
    """A learned or exact local transition table.

    ``probs`` has shape ``(n_rules, n_patterns)``.  If ``samples`` is present,
    it has shape ``(n_samples, n_rules, n_patterns)`` and contains stochastic
    forward passes (e.g. MC dropout), enabling uncertainty-aware rollouts.
    """

    probs: np.ndarray
    rules: np.ndarray
    radius: int
    boundary: str = "periodic"
    samples: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.probs = np.asarray(self.probs, dtype=np.float32)
        self.rules = np.asarray(self.rules, dtype=np.int64).reshape(-1)
        if self.probs.ndim != 2:
            raise ValueError("probs must have shape (rules, patterns)")
        if self.probs.shape[0] != self.rules.size:
            raise ValueError("probs and rules disagree on the number of rules")
        if self.samples is not None:
            self.samples = np.asarray(self.samples, dtype=np.float32)
            if self.samples.ndim != 3:
                raise ValueError("samples must have shape (samples, rules, patterns)")
            if self.samples.shape[1:] != self.probs.shape:
                raise ValueError("samples and probs disagree on shape")
        size = max(256, int(self.rules.max()) + 1 if self.rules.size else 256)
        self._lut = np.full(size, -1, dtype=np.int64)
        self._lut[self.rules] = np.arange(self.rules.size, dtype=np.int64)

    @property
    def n_patterns(self) -> int:
        return int(self.probs.shape[1])

    def rows_for(self, rule_ids: np.ndarray | Sequence[int] | int) -> np.ndarray:
        arr = np.asarray(rule_ids, dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() >= self._lut.size):
            raise KeyError("rule not present in table")
        rows = self._lut[arr]
        if np.any(rows < 0):
            raise KeyError("rule not present in table")
        return rows

    def step(
        self,
        state: np.ndarray,
        rule_ids: np.ndarray | Sequence[int] | int,
    ) -> np.ndarray:
        batch, single = _as_state(state)
        idx = neighborhood_index(batch, self.radius, self.boundary).astype(np.intp)
        if np.isscalar(rule_ids):
            rows = np.full(batch.shape[0], self.rows_for(int(rule_ids)), dtype=np.int64)
        else:
            rows = self.rows_for(rule_ids)
            if rows.size == 1 and batch.shape[0] > 1:
                rows = np.full(batch.shape[0], int(rows[0]), dtype=np.int64)
        probs = np.take_along_axis(self.probs[rows], idx, axis=1)
        nxt = (probs > 0.5).astype(np.uint8)
        return nxt[0] if single else nxt

    def rollout(
        self,
        state: np.ndarray,
        rule_ids: np.ndarray | Sequence[int] | int,
        steps: int,
    ) -> np.ndarray:
        batch, single = _as_state(state)
        if np.isscalar(rule_ids):
            rules = np.full(batch.shape[0], int(rule_ids), dtype=np.int64)
        else:
            rules = np.asarray(rule_ids, dtype=np.int64).reshape(-1)
            if rules.size == 1 and batch.shape[0] > 1:
                rules = np.full(batch.shape[0], int(rules[0]), dtype=np.int64)
        out = np.empty((steps + 1, batch.shape[0], batch.shape[1]), dtype=np.uint8)
        out[0] = batch
        current = batch
        for t in range(steps):
            current = self.step(current, rules)
            out[t + 1] = current
        return out[:, 0, :] if single else out

    def uncertainty(
        self,
        state: np.ndarray,
        rule_ids: np.ndarray | Sequence[int] | int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(mean_prob, total_entropy, epistemic_entropy)`` per cell."""

        batch, single = _as_state(state)
        idx = neighborhood_index(batch, self.radius, self.boundary).astype(np.intp)
        if np.isscalar(rule_ids):
            rows = np.full(batch.shape[0], self.rows_for(int(rule_ids)), dtype=np.int64)
        else:
            rows = self.rows_for(rule_ids)
            if rows.size == 1 and batch.shape[0] > 1:
                rows = np.full(batch.shape[0], int(rows[0]), dtype=np.int64)

        mean = np.take_along_axis(self.probs[rows], idx, axis=1)
        total = _binary_entropy(mean)
        epistemic = np.zeros_like(mean)
        if self.samples is not None:
            sample_probs = self.samples[:, rows, :]  # (S, B, K)
            sample_idx = idx[None, :, :]
            gathered = np.take_along_axis(sample_probs, sample_idx, axis=2)  # (S,B,W)
            sample_entropy = _binary_entropy(gathered).mean(axis=0)
            epistemic = np.maximum(total - sample_entropy, 0.0)
        if single:
            return mean[0], total[0], epistemic[0]
        return mean, total, epistemic


def exact_rule_table(
    rules: Sequence[int] | np.ndarray,
    boundary: str = "periodic",
) -> RuleTable:
    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    probs = rule_tables(rules).astype(np.float32)
    return RuleTable(probs=probs, rules=rules, radius=1, boundary=boundary)


def table_from_scorer(
    model,
    rules: Sequence[int] | np.ndarray,
    radius: int,
    boundary: str = "periodic",
    mc_samples: int = 0,
    seed: int = 0,
) -> RuleTable:
    from .scorer import predict_rule_table

    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    probs = predict_rule_table(
        model, rules, radius=radius, mc_samples=mc_samples, seed=seed
    )
    if probs.ndim == 3:
        return RuleTable(
            probs=probs.mean(axis=0),
            rules=rules,
            radius=int(radius),
            boundary=boundary,
            samples=probs,
        )
    return RuleTable(
        probs=probs, rules=rules, radius=int(radius), boundary=boundary
    )
