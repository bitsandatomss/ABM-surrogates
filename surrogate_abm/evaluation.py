"""Microscopic and macroscopic predictability metrics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def accuracy_curve(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Cellwise accuracy at each time, shape ``(time, batch)``."""

    pred = np.asarray(pred)
    truth = np.asarray(truth)
    if pred.shape != truth.shape:
        raise ValueError("pred and truth must have the same shape")
    return (pred == truth).mean(axis=-1)


def first_below(
    curve: np.ndarray, threshold: float, start: int = 1
) -> np.ndarray:
    """First time index where a per-row curve drops below ``threshold``."""

    curve = np.asarray(curve)
    if curve.ndim == 1:
        curve = curve[None, :]
        squeeze = True
    else:
        squeeze = False
    n_steps = curve.shape[-1]
    out = np.full(curve.shape[0], n_steps - 1, dtype=np.float64)
    for i in range(curve.shape[0]):
        idx = np.flatnonzero(curve[i, start:] < threshold)
        if idx.size:
            out[i] = float(idx[0] + start)
    return out[0] if squeeze else out


def micro_metrics(
    pred: np.ndarray, truth: np.ndarray, start: int = 1
) -> dict[str, np.ndarray]:
    """Per-trajectory cellwise predictability metrics."""

    acc = accuracy_curve(pred, truth)  # (T+1, B)
    steps = acc.shape[0] - 1
    one_step = acc[start:].mean(axis=0)
    return {
        "one_step_accuracy": one_step,
        "mean_accuracy": acc[start:].mean(axis=0),
        "final_accuracy": acc[-1],
        "h90": first_below(acc.T, 0.90, start=start),
        "h50": first_below(acc.T, 0.50, start=start),
        "h99": first_below(acc.T, 0.99, start=start),
        "steps": np.full(acc.shape[1], steps, dtype=np.float64),
    }


def persistence_rollout(initial: np.ndarray, steps: int) -> np.ndarray:
    initial = np.asarray(initial, dtype=np.uint8)
    single = initial.ndim == 1
    if single:
        initial = initial[None, :]
    out = np.repeat(initial[:, None, :], steps + 1, axis=1)
    out = np.transpose(out, (1, 0, 2))
    return out[:, 0, :] if single else out


def aggregate_by_rule(
    rule_ids: np.ndarray,
    metrics: dict[str, np.ndarray],
) -> dict[int, dict[str, float]]:
    rule_ids = np.asarray(rule_ids, dtype=np.int64)
    out: dict[int, dict[str, float]] = {}
    for rule in np.unique(rule_ids):
        mask = rule_ids == rule
        out[int(rule)] = {
            name: float(np.mean(values[mask])) for name, values in metrics.items()
        }
    return out


def summarize_curve(
    values: Iterable[float],
) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }
