"""Learned effective dynamics over macroscopic observables.

This is the part of the surrogate that can genuinely be cheaper than the exact
simulator: it advances a handful of collective variables rather than every
cell.  The trade-off is that the map from macro state to future macro state is
not guaranteed to be well posed -- two configurations with the same density can
have different futures.  The atlas measures that failure directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..data import MACRO_FEATURE_NAMES


@dataclass
class MacroForecaster:
    history: int = 6
    alpha: float = 1.0
    feature_names: tuple[str, ...] = MACRO_FEATURE_NAMES
    _scaler_x: StandardScaler | None = field(default=None, init=False, repr=False)
    _scaler_y: StandardScaler | None = field(default=None, init=False, repr=False)
    _ridge: Ridge | None = field(default=None, init=False, repr=False)
    _uses_rule_features: bool = field(default=False, init=False)
    _history: int = field(default=6, init=False)
    _fitted: bool = field(default=False, init=False)

    def _design(
        self, sequences: np.ndarray, rule_features: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        sequences = np.asarray(sequences, dtype=np.float64)
        if sequences.ndim != 3:
            raise ValueError("sequences must have shape (n, time, features)")
        n, time_points, n_features = sequences.shape
        h = max(1, min(int(self.history), time_points - 1))
        xs = []
        ys = []
        for t in range(h - 1, time_points - 1):
            window = sequences[:, t - h + 1 : t + 1, :].reshape(n, h * n_features)
            if rule_features is not None:
                rf = np.asarray(rule_features, dtype=np.float64)
                if rf.ndim == 1:
                    rf = np.broadcast_to(rf, (n, rf.size))
                if rf.shape[0] != n:
                    raise ValueError("rule_features must have one row per sequence")
                window = np.concatenate([window, rf], axis=1)
            xs.append(window)
            ys.append(sequences[:, t + 1, :])
        if not xs:
            raise ValueError("sequence is too short for the requested history")
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    def fit(
        self,
        sequences: np.ndarray,
        rule_features: np.ndarray | None = None,
    ) -> "MacroForecaster":
        x, y = self._design(sequences, rule_features)
        self._uses_rule_features = rule_features is not None
        self._history = max(1, min(int(self.history), np.asarray(sequences).shape[1] - 1))
        self._scaler_x = StandardScaler().fit(x)
        self._scaler_y = StandardScaler().fit(y)
        self._ridge = Ridge(alpha=float(self.alpha))
        self._ridge.fit(self._scaler_x.transform(x), self._scaler_y.transform(y))
        self._fitted = True
        return self

    def predict_one(
        self,
        history_window: np.ndarray,
        rule_features: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self._fitted or self._ridge is None:
            raise RuntimeError("MacroForecaster has not been fitted")
        h = self._history
        window = np.asarray(history_window, dtype=np.float64)
        if window.shape != (h, len(self.feature_names)):
            raise ValueError(
                f"history_window must have shape ({h}, {len(self.feature_names)})"
            )
        x = window.reshape(1, -1)
        if self._uses_rule_features:
            if rule_features is None:
                raise ValueError("this model was fitted with rule features")
            rf = np.asarray(rule_features, dtype=np.float64).reshape(1, -1)
            x = np.concatenate([x, rf], axis=1)
        y = self._scaler_y.inverse_transform(
            self._ridge.predict(self._scaler_x.transform(x))
        )[0]
        return np.clip(y, 0.0, 1.0).astype(np.float32)

    def rollout(
        self,
        m0: np.ndarray,
        steps: int,
        rule_features: np.ndarray | None = None,
        warmup_sequence: np.ndarray | None = None,
    ) -> np.ndarray:
        """Autoregressively forecast macro observables.

        ``warmup_sequence`` may contain exact macro observations for the first
        few steps.  Those are assimilated and are not counted as predictions.
        """

        steps = int(steps)
        h = self._history
        n_features = len(self.feature_names)
        m0 = np.asarray(m0, dtype=np.float32).reshape(-1)
        if m0.size != n_features:
            raise ValueError("m0 has the wrong number of features")

        pred = np.empty((steps + 1, n_features), dtype=np.float32)
        if warmup_sequence is not None:
            warm = np.asarray(warmup_sequence, dtype=np.float32)
            warmup = min(warm.shape[0] - 1, steps)
            pred[: warmup + 1] = warm[: warmup + 1]
        else:
            warmup = 0
            pred[0] = m0

        hist = [row.copy() for row in pred[: warmup + 1]]
        while len(hist) < h:
            hist.insert(0, pred[0].copy())
        for t in range(warmup + 1, steps + 1):
            y = self.predict_one(np.stack(hist[-h:], axis=0), rule_features)
            pred[t] = y
            hist.append(y)
        return pred


def macro_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    tol: float = 0.12,
    density_tol: float = 0.05,
    warmup: int = 0,
    feature_names: tuple[str, ...] = MACRO_FEATURE_NAMES,
) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.shape != truth.shape:
        raise ValueError("pred and truth must have the same shape")
    rmse = np.sqrt(np.mean((pred - truth) ** 2, axis=-1))
    density_idx = list(feature_names).index("density") if "density" in feature_names else 0

    def _first_above(values: np.ndarray, threshold: float) -> float:
        idx = np.flatnonzero(values[warmup + 1 :] > threshold)
        return float(idx[0] + warmup + 1) if idx.size else float(values.size - 1)

    horizon = _first_above(rmse, tol)
    density_error = np.abs(pred[:, density_idx] - truth[:, density_idx])
    density_horizon = _first_above(density_error, density_tol)

    baseline = np.repeat(truth[:1], truth.shape[0], axis=0)
    baseline_rmse = np.sqrt(np.mean((baseline - truth) ** 2, axis=-1))
    baseline_horizon = _first_above(baseline_rmse, tol)

    tail = max(1, truth.shape[0] // 10)
    return {
        "macro_horizon": horizon,
        "density_horizon": density_horizon,
        "macro_rmse": float(rmse[warmup + 1 :].mean()) if rmse.size > warmup + 1 else 0.0,
        "final_rmse": float(rmse[-tail:].mean()),
        "persistence_horizon": baseline_horizon,
        "persistence_rmse": float(baseline_rmse[warmup + 1 :].mean()),
    }
