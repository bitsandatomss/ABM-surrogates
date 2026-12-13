"""Adaptive-fidelity control: spend exact computation where it matters.

Two policies are supported.  Threshold gating advances a row with the exact
oracle when its mean predictive entropy exceeds a threshold.  Budgeted
allocation simulates a fixed fraction of trajectories exactly for the whole
rollout, ranking trajectories by initial uncertainty or choosing them at
random.  The budgeted policy is a clean ensemble-level oracle model: an exact
trajectory stays exact because it is never handed back to the surrogate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ca.elementary import step as exact_step
from .evaluation import accuracy_curve, first_below
from .models.table import RuleTable


@dataclass
class FidelityTrace:
    states: np.ndarray  # (T+1, B, W)
    accuracy: np.ndarray  # (T+1, B)
    entropy: np.ndarray  # (T, B)
    exact_calls: np.ndarray  # (T, B)

    def summary(self) -> dict[str, float]:
        steps = self.exact_calls.shape[0]
        batch = self.exact_calls.shape[1]
        exact_fraction = float(self.exact_calls.sum() / max(steps * batch, 1))
        acc_per_row = self.accuracy[1:].mean(axis=0)
        curve = self.accuracy[:, :].mean(axis=1)
        h90 = first_below(self.accuracy.T, 0.90, start=1)
        return {
            "exact_fraction": exact_fraction,
            "exact_calls": int(self.exact_calls.sum()),
            "mean_accuracy": float(acc_per_row.mean()),
            "final_accuracy": float(self.accuracy[-1].mean()),
            "h90": float(np.mean(h90)),
            "mean_entropy": float(self.entropy.mean()),
            "accuracy_curve": curve,
        }


def run_adaptive_fidelity(
    table: RuleTable,
    initial: np.ndarray,
    rule_ids: np.ndarray,
    steps: int,
    threshold: float,
    exact_trajectory: np.ndarray | None = None,
    mode: str = "entropy",
) -> FidelityTrace:
    """Roll out with a thresholded surrogate/oracle policy.

    ``threshold < 0`` means always exact; ``threshold = inf`` means never exact.
    ``exact_trajectory`` is used only for evaluation and is not fed to the
    policy.
    """

    initial = np.asarray(initial, dtype=np.uint8)
    rule_ids = np.asarray(rule_ids, dtype=np.int64).reshape(-1)
    single = initial.ndim == 1
    if single:
        initial = initial[None, :]
        rule_ids = rule_ids[:1]
    batch, width = initial.shape
    if rule_ids.size != batch:
        raise ValueError("one rule id per trajectory is required")
    if exact_trajectory is None:
        from .ca.elementary import evolve

        exact_trajectory = evolve(initial, rule_ids, steps, boundary=table.boundary)
    else:
        exact_trajectory = np.asarray(exact_trajectory)
        if single:
            exact_trajectory = exact_trajectory[:, None, :]

    states = np.empty((steps + 1, batch, width), dtype=np.uint8)
    accuracy = np.empty((steps + 1, batch), dtype=np.float64)
    entropy = np.empty((steps, batch), dtype=np.float64)
    calls = np.zeros((steps, batch), dtype=bool)
    states[0] = initial
    accuracy[0] = 1.0

    current = initial.copy()
    for t in range(steps):
        mean_prob, total_entropy, epistemic = table.uncertainty(current, rule_ids)
        if mode == "epistemic":
            risk = epistemic.mean(axis=1)
        else:
            risk = total_entropy.mean(axis=1)
        entropy[t] = risk
        if np.isinf(threshold):
            use_exact = np.zeros(batch, dtype=bool)
        elif threshold < 0:
            use_exact = np.ones(batch, dtype=bool)
        else:
            use_exact = risk > threshold
        calls[t] = use_exact

        surrogate_next = (mean_prob > 0.5).astype(np.uint8)
        exact_next = exact_step(current, rule_ids, boundary=table.boundary)
        current = np.where(use_exact[:, None], exact_next, surrogate_next)
        states[t + 1] = current
        accuracy[t + 1] = (current == exact_trajectory[t + 1]).mean(axis=-1)

    return FidelityTrace(
        states=states, accuracy=accuracy, entropy=entropy, exact_calls=calls
    )


def run_budgeted_fidelity(
    table: RuleTable,
    initial: np.ndarray,
    rule_ids: np.ndarray,
    steps: int,
    budget: float,
    exact_trajectory: np.ndarray | None = None,
    selector: str = "uncertainty",
    mode: str = "epistemic",
    seed: int = 0,
) -> FidelityTrace:
    """Run a fixed oracle budget on a persistent subset of trajectories.

    The budget is the fraction of trajectories simulated exactly for the whole
    rollout.  The remaining trajectories use the learned surrogate.  This is a
    clean model of ensemble-level oracle allocation: an exact trajectory stays
    exact because it is never handed back to the surrogate.

    ``selector="uncertainty"`` ranks trajectories by their initial predictive
    uncertainty.  ``selector="random"`` is the control.  In the partial-
    observation regime both may choose similar subsets because uncertainty is
    diffuse; that comparison is part of the experiment.
    """

    initial = np.asarray(initial, dtype=np.uint8)
    rule_ids = np.asarray(rule_ids, dtype=np.int64).reshape(-1)
    single = initial.ndim == 1
    if single:
        initial = initial[None, :]
        rule_ids = rule_ids[:1]
    batch, width = initial.shape
    if rule_ids.size != batch:
        raise ValueError("one rule id per trajectory is required")
    if not 0.0 <= float(budget) <= 1.0:
        raise ValueError("budget must be in [0, 1]")

    if exact_trajectory is None:
        from .ca.elementary import evolve

        exact_trajectory = evolve(initial, rule_ids, steps, boundary=table.boundary)
    else:
        exact_trajectory = np.asarray(exact_trajectory)
        if single:
            exact_trajectory = exact_trajectory[:, None, :]

    if budget <= 0.0:
        selected = np.zeros(batch, dtype=bool)
    elif budget >= 1.0:
        selected = np.ones(batch, dtype=bool)
    else:
        k = int(np.floor(float(budget) * batch + 1e-9))
        if selector == "uncertainty":
            _, total, epistemic = table.uncertainty(initial, rule_ids)
            risk = (epistemic if mode == "epistemic" else total).mean(axis=1)
            order = np.lexsort((np.arange(batch), -risk))
        elif selector == "random":
            order = np.random.default_rng(seed).permutation(batch)
        else:
            raise ValueError(f"unknown selector: {selector!r}")
        selected = np.zeros(batch, dtype=bool)
        selected[order[:k]] = True

    states = np.empty((steps + 1, batch, width), dtype=np.uint8)
    accuracy = np.empty((steps + 1, batch), dtype=np.float64)
    entropy = np.empty((steps, batch), dtype=np.float64)
    calls = np.zeros((steps, batch), dtype=bool)
    states[0] = initial
    accuracy[0] = (initial == exact_trajectory[0]).mean(axis=-1)

    current = initial.copy()
    for t in range(steps):
        mean_prob, total_entropy, _ = table.uncertainty(current, rule_ids)
        entropy[t] = total_entropy.mean(axis=1)
        calls[t] = selected
        surrogate_next = (mean_prob > 0.5).astype(np.uint8)
        exact_next = exact_step(current, rule_ids, boundary=table.boundary)
        current = np.where(selected[:, None], exact_next, surrogate_next)
        states[t + 1] = current
        accuracy[t + 1] = (current == exact_trajectory[t + 1]).mean(axis=-1)

    return FidelityTrace(
        states=states, accuracy=accuracy, entropy=entropy, exact_calls=calls
    )


def sweep_fidelity(
    table: RuleTable,
    initial: np.ndarray,
    rule_ids: np.ndarray,
    steps: int,
    thresholds: list[float],
) -> list[dict[str, float]]:
    from .ca.elementary import evolve

    initial = np.asarray(initial, dtype=np.uint8)
    rule_ids = np.asarray(rule_ids, dtype=np.int64).reshape(-1)
    single = initial.ndim == 1
    if single:
        initial = initial[None, :]
        rule_ids = rule_ids[:1]
    truth = evolve(initial, rule_ids, steps, boundary=table.boundary)

    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        trace = run_adaptive_fidelity(
            table,
            initial,
            rule_ids,
            steps,
            threshold=threshold,
            exact_trajectory=truth,
        )
        summary = trace.summary()
        summary.pop("accuracy_curve", None)
        summary["threshold"] = float(threshold)
        summary["policy"] = "threshold"
        summary["strategy"] = "threshold"
        summary["oracle_fraction_saved"] = 1.0 - summary["exact_fraction"]
        rows.append(summary)
    return rows


def sweep_budgeted_fidelity(
    table: RuleTable,
    initial: np.ndarray,
    rule_ids: np.ndarray,
    steps: int,
    budgets: list[float],
    selector: str = "uncertainty",
    mode: str = "epistemic",
    seed: int = 0,
) -> list[dict[str, float]]:
    from .ca.elementary import evolve

    initial = np.asarray(initial, dtype=np.uint8)
    rule_ids = np.asarray(rule_ids, dtype=np.int64).reshape(-1)
    single = initial.ndim == 1
    if single:
        initial = initial[None, :]
        rule_ids = rule_ids[:1]
    truth = evolve(initial, rule_ids, steps, boundary=table.boundary)

    rows: list[dict[str, float]] = []
    for budget in budgets:
        trace = run_budgeted_fidelity(
            table,
            initial,
            rule_ids,
            steps,
            budget=budget,
            exact_trajectory=truth,
            selector=selector,
            mode=mode,
            seed=seed,
        )
        summary = trace.summary()
        summary.pop("accuracy_curve", None)
        summary["budget"] = float(budget)
        summary["policy"] = "budget"
        summary["selector"] = selector
        summary["strategy"] = f"budget_{selector}"
        summary["oracle_fraction_saved"] = 1.0 - summary["exact_fraction"]
        rows.append(summary)
    return rows
