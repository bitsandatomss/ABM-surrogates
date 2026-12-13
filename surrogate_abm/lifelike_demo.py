"""Two-dimensional Life-like automata demo.

This is the bridge from the ECA atlas to richer spatial systems.  It runs exact
oracles and measures collective observables; ``--surrogate`` additionally
trains a small convolutional transition surrogate and compares its rollout to
the exact automaton.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .ca.lifelike import LIFELIKE_RULES, evolve, random_grid, rule_from_string
from .ca.metrics import macro_series_2d


def _slug(name: str) -> str:
    return name.lower().replace("/", "_").replace(" ", "_")


def _markdown_table(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            cells.append(f"{float(value):.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _resolve_rule(name: str) -> tuple[str, str]:
    if name in LIFELIKE_RULES:
        return name, LIFELIKE_RULES[name]
    rule_from_string(name)
    return name, name


def run_lifelike_demo(
    outdir: str = "runs/lifelike",
    size: int = 48,
    steps: int = 80,
    samples: int = 6,
    rules: list[str] | None = None,
    density: float = 0.3,
    seed: int = 0,
    surrogate: bool = False,
) -> int:
    rules = rules or ["life", "highlife", "seeds", "daynight", "maze"]
    outdir = Path(outdir)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | str]] = []

    for index, name in enumerate(rules):
        label, spec = _resolve_rule(name)
        rng = np.random.default_rng(seed + 1000 + index)
        grids = random_grid(samples, size, density=density, rng=rng)
        trajectory = evolve(grids, spec, steps, boundary="periodic")
        macro = macro_series_2d(trajectory, block_size=2, components_every=5)

        density_curve = macro["density"].mean(axis=1)
        activity_curve = macro["activity"].mean(axis=1)
        entropy_curve = macro["block_entropy"].mean(axis=1)
        components_curve = macro.get("components", np.zeros_like(macro["density"])).mean(
            axis=1
        )

        frame = pd.DataFrame(
            {
                "step": np.arange(steps + 1),
                "density": density_curve,
                "activity": activity_curve,
                "block_entropy": entropy_curve,
                "components": components_curve,
            }
        )
        frame.to_csv(outdir / f"macro_{_slug(label)}.csv", index=False)

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        axes[0].plot(frame["step"], frame["density"], color="#2b6cb0")
        axes[0].set_title("live density")
        axes[1].plot(frame["step"], frame["activity"], color="#c05621")
        axes[1].set_title("activity")
        axes[2].plot(frame["step"], frame["components"], color="#2f855a")
        axes[2].set_title("normalised components")
        for ax in axes:
            ax.set_xlabel("step")
            ax.grid(alpha=0.25)
        fig.suptitle(f"{label} ({spec})")
        fig.tight_layout()
        fig.savefig(outdir / "plots" / f"macro_{_slug(label)}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.imshow(trajectory[-1, 0], cmap="binary", interpolation="nearest")
        ax.set_title(f"{label}: final state")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(outdir / "plots" / f"final_{_slug(label)}.png", dpi=150)
        plt.close(fig)

        rows.append(
            {
                "rule": label,
                "spec": spec,
                "final_density": float(density_curve[-1]),
                "mean_activity": float(activity_curve[1:].mean()),
                "final_components": float(components_curve[-1]),
                "final_block_entropy": float(entropy_curve[-1]),
            }
        )
        print(
            f"[lifelike] {label:14s} final density={density_curve[-1]:.3f} "
            f"activity={activity_curve[1:].mean():.3f}"
        )

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "lifelike_summary.csv", index=False)

    surrogate_summary = None
    if surrogate:
        from .lifelike_surrogate import run_2d_surrogate

        surrogate_summary = run_2d_surrogate(
            outdir=outdir,
            size=min(size, 24),
            steps=min(steps, 40),
            seed=seed,
        )

    lines = [
        "# Life-like automata demo",
        "",
        f"Grid {size}x{size}, {steps} steps, {samples} samples per rule, "
        f"periodic boundaries, initial density {density}.",
        "",
        _markdown_table(table),
        "",
        "## Plots",
        "",
    ]
    for row in rows:
        slug = _slug(str(row["rule"]))
        lines.append(f"### {row['rule']} ({row['spec']})")
        lines.append("")
        lines.append(f"![macro](plots/macro_{slug}.png)")
        lines.append("")
        lines.append(f"![final](plots/final_{slug}.png)")
        lines.append("")
    if surrogate_summary is not None:
        lines.append("## Learned 2-D patch surrogate")
        lines.append("")
        lines.append(
            "A small MLP over 3x3 patches, conditioned on the birth/survival "
            "vector, is trained on named rules and evaluated zero-shot on held-out "
            "rules. `h90` is the first step below 90% cellwise accuracy."
        )
        lines.append("")
        lines.append(_markdown_table(pd.DataFrame(surrogate_summary["results"])))
        lines.append("")
        lines.append("![2-D surrogate](plots/surrogate_2d_accuracy.png)")
        lines.append("")
    (outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (outdir / "summary.json").write_text(
        json.dumps(rows, indent=2, default=float), encoding="utf-8"
    )
    print(f"[lifelike] report: {outdir / 'report.md'}")
    return 0
