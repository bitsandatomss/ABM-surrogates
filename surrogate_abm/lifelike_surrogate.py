"""A small learned-local surrogate for two-dimensional Life-like automata.

The exact Life-like transition depends on a 3x3 neighbourhood, so a patch MLP
conditioned on the rule's birth/survival vector is the natural 2-D analogue of
the ECA rule table.  It is fast enough to train on a laptop and exposes the
same question: does rule conditioning generalise to held-out rules?
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from .ca.lifelike import LIFELIKE_RULES
from .ca.lifelike import step as exact_step
from .ca.lifelike import rule_from_string

TRAIN_RULES = ["life", "highlife", "seeds", "daynight", "maze", "coral"]
TEST_RULES = ["anneal", "move", "replicator"]


def _resolve_spec(spec: str) -> str:
    return LIFELIKE_RULES.get(spec, spec)


def encode_rule(spec: str) -> np.ndarray:
    birth, survive = rule_from_string(_resolve_spec(spec))
    vec = np.zeros(18, dtype=np.float32)
    vec[list(birth)] = 1.0
    vec[9 + np.asarray(survive, dtype=np.int64)] = 1.0
    return vec


def extract_patches(grids: np.ndarray) -> np.ndarray:
    grids = np.asarray(grids, dtype=np.uint8)
    padded = np.pad(grids, ((0, 0), (1, 1), (1, 1)), mode="wrap")
    windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows.reshape(-1, 9).astype(np.float32)


class PatchMLP(nn.Module):
    def __init__(self, input_dim: int = 27, hidden: int = 64, layers: int = 2):
        super().__init__()
        dims = [input_dim] + [hidden] * layers + [1]
        blocks: list[nn.Module] = []
        for i in range(len(dims) - 2):
            blocks.append(nn.Linear(dims[i], dims[i + 1]))
            blocks.append(nn.GELU())
        blocks.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _make_dataset(
    rules: list[str],
    n_grids: int,
    size: int,
    density: float,
    rng: np.random.Generator,
    budget: int | None = None,
):
    xs, ys, conds = [], [], []
    for spec in rules:
        grids = (rng.random((n_grids, size, size)) < density).astype(np.uint8)
        targets = exact_step(grids, _resolve_spec(spec))
        xs.append(extract_patches(grids))
        ys.append(targets.reshape(-1).astype(np.float32))
        conds.append(np.repeat(encode_rule(spec)[None, :], xs[-1].shape[0], axis=0))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    cond = np.concatenate(conds)
    if budget is not None and len(y) > budget:
        idx = rng.choice(len(y), size=budget, replace=False)
        x, y, cond = x[idx], y[idx], cond[idx]
    return x, cond, y


def _train(
    model: PatchMLP,
    x: np.ndarray,
    cond: np.ndarray,
    y: np.ndarray,
    xv: np.ndarray,
    condv: np.ndarray,
    yv: np.ndarray,
    epochs: int = 25,
    batch_size: int = 8192,
    lr: float = 2e-3,
    seed: int = 0,
) -> list[dict[str, float]]:
    torch.manual_seed(seed)
    x_t = torch.as_tensor(x, dtype=torch.float32)
    c_t = torch.as_tensor(cond, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32)
    xv_t = torch.as_tensor(xv, dtype=torch.float32)
    cv_t = torch.as_tensor(condv, dtype=torch.float32)
    yv_t = torch.as_tensor(yv, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    history: list[dict[str, float]] = []
    n = len(y)
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(
                model(torch.cat([x_t[idx], c_t[idx]], dim=1)), y_t[idx]
            )
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * idx.numel()
        model.eval()
        with torch.no_grad():
            val = float(
                loss_fn(
                    model(torch.cat([xv_t, cv_t], dim=1)), yv_t
                )
            )
        model.train()
        history.append({"epoch": epoch + 1, "train": total / n, "val": val})
    model.eval()
    return history


@torch.no_grad()
def predict_grid(model: PatchMLP, grids: np.ndarray, spec: str) -> np.ndarray:
    grids = np.asarray(grids, dtype=np.uint8)
    batch, height, width = grids.shape
    patches = extract_patches(grids)
    cond = np.repeat(encode_rule(spec)[None, :], patches.shape[0], axis=0)
    x = torch.as_tensor(np.concatenate([patches, cond], axis=1), dtype=torch.float32)
    logits = model(x)
    return (torch.sigmoid(logits) > 0.5).numpy().astype(np.uint8).reshape(
        batch, height, width
    )


def rollout(model: PatchMLP, grids: np.ndarray, spec: str, steps: int) -> np.ndarray:
    grids = np.asarray(grids, dtype=np.uint8)
    out = np.empty((steps + 1, *grids.shape), dtype=np.uint8)
    out[0] = grids
    current = grids
    for t in range(steps):
        current = predict_grid(model, current, spec)
        out[t + 1] = current
    return out


def _first_below(curve: np.ndarray, threshold: float) -> float:
    idx = np.flatnonzero(curve < threshold)
    return float(idx[0]) if idx.size else float(len(curve) - 1)


def run_2d_surrogate(
    outdir: str | Path,
    size: int = 24,
    steps: int = 40,
    seed: int = 0,
) -> dict[str, float]:
    outdir = Path(outdir)
    rng = np.random.default_rng(seed + 99)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    t0 = time.perf_counter()
    x, cond, y = _make_dataset(
        TRAIN_RULES, n_grids=32, size=size, density=0.3, rng=rng, budget=150_000
    )
    xv, condv, yv = _make_dataset(
        TRAIN_RULES, n_grids=8, size=size, density=0.3, rng=rng, budget=30_000
    )
    model = PatchMLP(input_dim=27, hidden=64, layers=2)
    history = _train(model, x, cond, y, xv, condv, yv, seed=seed)
    train_seconds = time.perf_counter() - t0

    rows: list[dict[str, float | str]] = []
    curves: dict[str, np.ndarray] = {}
    for spec in TEST_RULES:
        exact_grids = (rng.random((4, size, size)) < 0.3).astype(np.uint8)
        truth = np.empty((steps + 1, *exact_grids.shape), dtype=np.uint8)
        truth[0] = exact_grids
        current = exact_grids
        for t in range(steps):
            current = exact_step(current, _resolve_spec(spec))
            truth[t + 1] = current
        predicted = rollout(model, exact_grids, spec, steps)
        accuracy = (predicted == truth).mean(axis=(-2, -1)).mean(axis=1)
        density_truth = truth.mean(axis=(-2, -1))
        density_pred = predicted.mean(axis=(-2, -1))
        density_error = np.abs(density_truth - density_pred).mean(axis=1)
        density_horizon = _first_below(-density_error, -0.05)
        curves[spec] = accuracy
        rows.append(
            {
                "rule": spec,
                "one_step_accuracy": float(accuracy[1]),
                "h90": _first_below(accuracy, 0.90),
                "final_accuracy": float(accuracy[-1]),
                "density_horizon": density_horizon,
                "density_error": float(density_error[1:].mean()),
            }
        )
        print(
            f"[lifelike-surrogate] {spec:12s} one-step={accuracy[1]:.3f} "
            f"h90={_first_below(accuracy, 0.90):.0f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "surrogate_2d.csv", index=False)
    pd.DataFrame(history).to_csv(outdir / "surrogate_2d_training.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for spec, curve in curves.items():
        ax.plot(np.arange(curve.size), curve, linewidth=1.6, label=spec)
    ax.axhline(0.9, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("step")
    ax.set_ylabel("cellwise accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Held-out Life-like rules: learned local surrogate")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "plots" / "surrogate_2d_accuracy.png", dpi=150)
    plt.close(fig)

    summary = {
        "train_rules": TRAIN_RULES,
        "test_rules": TEST_RULES,
        "train_seconds": train_seconds,
        "n_train": int(len(y)),
        "best_val_loss": float(min(h["val"] for h in history)),
        "results": rows,
    }
    (outdir / "surrogate_2d_summary.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    print(f"[lifelike-surrogate] training took {train_seconds:.1f}s")
    return summary
