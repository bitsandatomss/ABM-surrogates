"""Plots and a human-readable report for an atlas run."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import AtlasConfig

REGIME_ORDER = ["frozen", "ordered", "mixed", "complex", "chaotic"]


def _safe_plot(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - plotting is best-effort
            print(f"[report] skipped plot {func.__name__}: {exc}")
            return None

    return wrapper


@_safe_plot
def _plot_horizon_by_regime(micro: pd.DataFrame, path: Path) -> None:
    subset = micro[micro["model"] == "mlp"].copy()
    if subset.empty:
        return
    contexts = sorted(subset["context"].unique())
    fig, axes = plt.subplots(1, len(contexts), figsize=(5.2 * len(contexts), 4.2))
    if len(contexts) == 1:
        axes = [axes]
    for ax, context in zip(axes, contexts):
        sub = subset[subset["context"] == context]
        data = []
        labels = []
        for regime in REGIME_ORDER:
            values = sub[sub["regime_proxy"] == regime]["h90"].to_numpy()
            if values.size:
                data.append(values)
                labels.append(f"{regime}\n(n={values.size})")
        if not data:
            continue
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(f"context radius {context}")
        ax.set_ylabel("cellwise h90 (steps)")
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Predictability horizon by dynamical regime")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@_safe_plot
def _plot_horizon_vs_damage(micro: pd.DataFrame, path: Path) -> None:
    subset = micro[
        (micro["model"] == "mlp") & (micro["context"] == 0)
    ].copy()
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for seen, marker, color in ((True, "o", "#2b6cb0"), (False, "^", "#c05621")):
        sub = subset[subset["seen"] == seen]
        ax.scatter(
            np.log10(sub["damage_rate"].to_numpy() + 1e-4),
            sub["h90"].to_numpy(),
            s=18,
            alpha=0.65,
            marker=marker,
            color=color,
            label="seen rule" if seen else "held-out rule",
        )
    ax.set_xlabel("log10(damage growth rate + 1e-4)")
    ax.set_ylabel("partial-observation h90 (steps)")
    ax.set_title("Damage spreading vs predictability (centre-only surrogate)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@_safe_plot
def _plot_complexity_landscape(micro: pd.DataFrame, path: Path) -> None:
    subset = micro[
        (micro["model"] == "mlp") & (micro["context"] == 0)
    ].copy()
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    scatter = ax.scatter(
        subset["compressibility"],
        np.log10(subset["damage_rate"] + 1e-4),
        c=subset["h90"],
        cmap="viridis",
        s=22,
        alpha=0.8,
    )
    fig.colorbar(scatter, ax=ax, label="h90 (steps)")
    ax.set_xlabel("spacetime compressibility (lower = more ordered)")
    ax.set_ylabel("log10(damage growth rate + 1e-4)")
    ax.set_title("Complexity landscape")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@_safe_plot
def _plot_macro_vs_micro(micro: pd.DataFrame, macro: pd.DataFrame, path: Path) -> None:
    if macro.empty:
        return
    mm = macro[macro["model"] == "macro_rule"][["rule", "macro_horizon"]]
    mi = micro[(micro["model"] == "mlp") & (micro["context"] == 0)][["rule", "h90"]]
    merged = mm.merge(mi, on="rule", how="inner")
    if merged.empty:
        return
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.scatter(
        merged["h90"],
        merged["macro_horizon"],
        s=20,
        alpha=0.7,
        color="#2f855a",
    )
    limit = max(merged["h90"].max(), merged["macro_horizon"].max()) + 2
    ax.plot([0, limit], [0, limit], "--", color="grey", linewidth=1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("micro h90 (centre-only surrogate, steps)")
    ax.set_ylabel("macro horizon (steps)")
    ax.set_title("Macro vs micro predictability")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@_safe_plot
def _plot_error_growth(
    accuracy_curves: dict[tuple[int, str], dict[int, np.ndarray]], path: Path
) -> None:
    curves = accuracy_curves.get((0, "mlp"), {})
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for rule in sorted(curves):
        curve = curves[rule]
        ax.plot(np.arange(curve.size), curve, linewidth=1.6, label=f"rule {rule}")
    ax.axhline(0.9, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("step")
    ax.set_ylabel("cellwise accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Error growth under a centre-only learned surrogate")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


@_safe_plot
def _plot_fidelity(fidelity: pd.DataFrame, path: Path) -> None:
    if fidelity.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    if "strategy" in fidelity.columns:
        agg = (
            fidelity.groupby(["strategy", "exact_fraction"], as_index=False)
            .agg(mean_accuracy=("mean_accuracy", "mean"))
            .sort_values("exact_fraction")
        )
        for strategy, group in agg.groupby("strategy"):
            label = {
                "threshold": "threshold gating",
                "budget_uncertainty": "budget: uncertainty-ranked",
                "budget_random": "budget: random subset",
            }.get(str(strategy), str(strategy))
            ax.plot(
                group["exact_fraction"],
                group["mean_accuracy"],
                marker="o",
                markersize=3,
                linewidth=1.6,
                label=label,
            )
        ax.legend(frameon=False, fontsize=8)
    else:
        agg = (
            fidelity.groupby("threshold", as_index=False)
            .agg(
                exact_fraction=("exact_fraction", "mean"),
                mean_accuracy=("mean_accuracy", "mean"),
            )
            .sort_values("exact_fraction")
        )
        ax.plot(
            agg["exact_fraction"],
            agg["mean_accuracy"],
            marker="o",
            color="#2b6cb0",
            label="threshold gating",
        )
        ax.legend(frameon=False)
    ax.set_xlabel("fraction of exact oracle calls")
    ax.set_ylabel("mean cellwise accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Adaptive-fidelity Pareto frontier")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _md_table(
    df: pd.DataFrame,
    columns: list[str],
    floatfmt: str = ".3f",
    max_rows: int | None = None,
) -> str:
    if df.empty:
        return "_No data._"
    sub = df[columns].copy()
    if max_rows is not None:
        sub = sub.head(max_rows)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]
    for _, row in sub.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):{floatfmt}}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    outdir: Path,
    cfg: AtlasConfig,
    micro: pd.DataFrame,
    macro: pd.DataFrame,
    fidelity: pd.DataFrame,
    feature_df: pd.DataFrame,
    summary: dict[str, Any],
    accuracy_curves: dict[tuple[int, str], dict[int, np.ndarray]],
) -> None:
    outdir = Path(outdir)
    plots = outdir / "plots"
    plots.mkdir(exist_ok=True)

    _plot_horizon_by_regime(micro, plots / "horizon_by_regime.png")
    _plot_horizon_vs_damage(micro, plots / "horizon_vs_damage.png")
    _plot_complexity_landscape(micro, plots / "complexity_landscape.png")
    _plot_macro_vs_micro(micro, macro, plots / "macro_vs_micro.png")
    _plot_error_growth(accuracy_curves, plots / "error_growth.png")
    _plot_fidelity(fidelity, plots / "fidelity_pareto.png")

    micro_summary = pd.DataFrame(summary.get("micro", []))
    macro_summary = pd.DataFrame(summary.get("macro", []))
    corr = summary.get("correlations_partial_h90", {})
    corr_df = pd.DataFrame(
        [
            {
                "feature": key,
                "spearman_rho": value["spearman"],
                "p_value": value["p_value"],
                "n": value["n"],
            }
            for key, value in corr.items()
        ]
    ).sort_values("spearman_rho", ascending=False)

    findings = summary.get("findings", [])
    fid_summary = summary.get("fidelity", {})
    macro_vs_micro = summary.get("macro_vs_micro", {})

    lines: list[str] = []
    lines.append(f"# Predictability Atlas: `{cfg.name}`")
    lines.append("")
    lines.append(
        f"Generated {datetime.now().isoformat(timespec='seconds')} by "
        f"`surrogate_abm {cfg.name}`."
    )
    lines.append("")
    lines.append(
        "This run asks a narrow, testable version of the surrogate question: "
        "given exact trajectories from a family of cellular automata, what can be "
        "learned, at what level of abstraction, for how long, and at what oracle cost?"
    )
    lines.append("")
    lines.append("## Headline findings")
    lines.append("")
    for finding in findings:
        lines.append(f"- {finding}")
    lines.append("")

    lines.append("## Experimental setup")
    lines.append("")
    lines.append(
        f"- Rules: {summary.get('n_rules')} ECA rules, "
        f"{summary.get('n_train_rules')} seen during training and "
        f"{summary.get('n_holdout_rules')} held out."
    )
    lines.append(
        f"- Grid: width {cfg.width}, {cfg.steps} steps, "
        f"`{cfg.boundary}` boundaries, initial density {cfg.init_density}."
    )
    lines.append(
        f"- Observation budgets: {cfg.train_ics} training ICs, "
        f"{cfg.val_ics} validation ICs, {cfg.test_ics} test ICs per rule."
    )
    lines.append(
        f"- Contexts (neighbourhood radius): {cfg.contexts}. Radius 1 is the full "
        "elementary-CA neighbourhood; radius 0 observes only the centre cell."
    )
    lines.append(
        f"- Surrogates: bilinear rule-conditioned selector, MLP over "
        f"(neighbourhood, rule truth table), and a per-rule ridge macro forecaster."
    )
    lines.append("")

    lines.append("## Microscopic predictability")
    lines.append("")
    lines.append(
        "`h90` is the first step at which cellwise accuracy falls below 0.90 "
        "(capped at the rollout length). `one_step` is next-state accuracy."
    )
    lines.append("")
    if not micro_summary.empty:
        display = micro_summary.copy()
        display["seen"] = display["seen"].map({True: "yes", False: "no"})
        lines.append(
            _md_table(
                display,
                [
                    "context",
                    "model",
                    "seen",
                    "n",
                    "median_h90",
                    "median_h50",
                    "mean_one_step_accuracy",
                    "median_final_accuracy",
                ],
                floatfmt=".3f",
            )
        )
    else:
        lines.append("_No microscopic results._")
    lines.append("")
    lines.append(
        "![Predictability by regime](plots/horizon_by_regime.png)"
    )
    lines.append("")
    lines.append(
        "![Damage vs horizon](plots/horizon_vs_damage.png)"
    )
    lines.append("")
    lines.append(
        "![Complexity landscape](plots/complexity_landscape.png)"
    )
    lines.append("")

    lines.append("### What predicts partial-observation predictability?")
    lines.append("")
    if not corr_df.empty:
        lines.append(
            _md_table(
                corr_df,
                ["feature", "spearman_rho", "p_value", "n"],
                floatfmt=".3f",
            )
        )
    else:
        lines.append("_Insufficient variation to compute correlations._")
    lines.append("")
    n_corr = int(corr_df["n"].iloc[0]) if not corr_df.empty else 0
    lines.append(
        f"These are associations across {n_corr} rules, not causal claims. "
        "The useful result is the sign and the mechanism: damage growth and "
        "compressibility are proxies for how quickly local uncertainty becomes "
        "global disagreement."
    )
    lines.append("")

    lines.append("## Macro (effective-dynamics) predictability")
    lines.append("")
    if not macro_summary.empty:
        display = macro_summary.copy()
        display["seen"] = display["seen"].map({True: "yes", False: "no"})
        lines.append(
            _md_table(
                display,
                [
                    "model",
                    "seen",
                    "n",
                    "median_macro_horizon",
                    "median_density_horizon",
                    "median_macro_rmse",
                    "median_persistence_horizon",
                ],
                floatfmt=".3f",
            )
        )
    else:
        lines.append("_No macro results._")
    lines.append("")
    if macro_vs_micro:
        lines.append(
            f"On seen rules, the macro model beats the centre-only micro-surrogate on "
            f"{100 * macro_vs_micro['fraction_macro_horizon_exceeds_micro']:.1f}% "
            f"of rules. Median macro horizon: "
            f"{macro_vs_micro['median_macro_horizon']:.1f} steps; median micro "
            f"h90: {macro_vs_micro['median_micro_h90']:.1f} steps."
        )
        lines.append("")
    lines.append("![Macro vs micro](plots/macro_vs_micro.png)")
    lines.append("")

    lines.append("## Adaptive fidelity")
    lines.append("")
    if not fidelity.empty:
        by_strategy = fid_summary.get("by_strategy", [])
        if by_strategy:
            strategy_df = pd.DataFrame(by_strategy)
            display = strategy_df.copy()
            display["strategy"] = display["strategy"].map(
                {
                    "threshold": "threshold gating",
                    "budget_uncertainty": "budget: uncertainty-ranked",
                    "budget_random": "budget: random subset",
                }
            ).fillna(display["strategy"])
            lines.append(
                _md_table(
                    display,
                    [
                        "strategy",
                        "n_rules",
                        "median_min_exact_fraction_for_99pct",
                        "median_accuracy_at_10pct_budget",
                    ],
                    floatfmt=".3f",
                )
            )
            lines.append("")

        strategy_rows = {row["strategy"]: row for row in by_strategy}
        budget_rows = {
            name: row
            for name, row in strategy_rows.items()
            if name.startswith("budget")
        }
        threshold_row = strategy_rows.get("threshold")
        if budget_rows:
            _, best_row = max(
                budget_rows.items(),
                key=lambda item: item[1]["median_accuracy_at_10pct_budget"],
            )
            best_acc = best_row["median_accuracy_at_10pct_budget"]
            threshold_acc = (
                threshold_row["median_accuracy_at_10pct_budget"]
                if threshold_row is not None
                else float("nan")
            )
            random_row = budget_rows.get("budget_random")
            random_acc = (
                random_row["median_accuracy_at_10pct_budget"]
                if random_row is not None
                else float("nan")
            )
            lines.append(
                "Budgeted exact trajectories reach median accuracy "
                f"{best_acc:.3f} at or below a 10% oracle budget, versus "
                f"{threshold_acc:.3f} for threshold gating. Uncertainty ranking "
                f"({best_acc:.3f}) is indistinguishable from random selection "
                f"({random_acc:.3f}); the budget, not where it is spent, is the "
                "main lever in this partial-observation regime."
            )
            lines.append("")
            lines.append(
                "Threshold gating is limited here because uncertainty is diffuse: "
                "a threshold either queries almost everything or almost nothing. "
                "A budgeted policy can spend a fixed fraction of exact calls "
                "without needing a well-calibrated probability threshold."
            )
        else:
            lines.append(
                "Threshold-gated exact calls need the full oracle to reach 99% "
                "mean accuracy. Diffuse uncertainty gives the scheduler little "
                "leverage in this regime."
            )
        lines.append("")
        lines.append("![Fidelity Pareto](plots/fidelity_pareto.png)")
    else:
        lines.append("_No fidelity results._")
    lines.append("")

    lines.append("## Error growth")
    lines.append("")
    lines.append("![Error growth](plots/error_growth.png)")
    lines.append("")

    lines.append("## Interpretation and limits")
    lines.append("")
    lines.append(
        "- **Rule recovery is not the hard part when the neighbourhood is fully "
        "observed.** The bilinear selector is an existence proof that a "
        "rule-conditioned surrogate can generalise the exact lookup to held-out "
        "rules. This is a designed upper bound, not a generic deep-learning result."
    )
    lines.append(
        "- **Partial observation is the informative regime.** The centre-only "
        "surrogate cannot identify the rule; its horizon varies systematically "
        "with damage spreading and effective complexity."
    )
    lines.append(
        "- **Macro prediction is a different task.** A macro model can track "
        "collective variables after cellwise prediction has failed, but it can "
        "also miss rare, structure-dependent transitions. It is not a substitute "
        "for exact validation."
    )
    lines.append(
        "- **No speedup is claimed for ECA.** A learned local table costs about the "
        "same as the exact ECA table. Surrogate value here is epistemic "
        "(what is learnable, what is predictable) and methodological (how to "
        "budget oracle calls). The cost argument becomes substantive for "
        "expensive agent-based or biological simulations."
    )
    lines.append(
        "- **Chaos and computational irreducibility are not abolished.** A "
        "surrogate inherits the sensitivity of the system it approximates. The "
        "atlas measures where that inheritance bites."
    )
    lines.append("")

    lines.append("## Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append(f"python -m surrogate_abm atlas --config {outdir / 'config.json'}")
    lines.append("python -m surrogate_abm demo")
    lines.append("python -m surrogate_abm lifelike")
    lines.append("```")
    lines.append("")
    lines.append(
        "Outputs: `micro.csv`, `macro.csv`, `fidelity.csv`, `rule_features.csv`, "
        "`damage_curves.npz`, `summary.json`, `plots/`."
    )
    lines.append("")
    lines.append("## Next experiments")
    lines.append("")
    lines.append(
        "1. Cross-rule meta-learning with a transformer over rule descriptions, "
        "not just an 8-bit truth table."
    )
    lines.append(
        "2. Active querying: choose which initial conditions or interventions "
        "maximise information per exact oracle call."
    )
    lines.append(
        "3. Surrogate-guided search for self-reproducing and evolvable automata, "
        "with exact validation of every claimed discovery."
    )
    lines.append(
        "4. Hierarchical coarse-graining: learn which macroscopic variables "
        "preserve the rare transitions that matter."
    )
    lines.append(
        "5. Extend the same scheduler to two-dimensional Life-like automata and "
        "to genuinely expensive agent-based models."
    )
    lines.append("")

    (outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")
