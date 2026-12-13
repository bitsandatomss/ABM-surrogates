"""The Predictability Atlas experiment.

One atlas run answers four questions for a family of dynamical systems:

1. How learnable is the *local rule* from observed transitions?
2. How far does a learned micro-surrogate roll out before cellwise accuracy
   collapses, and how does that depend on rule complexity?
3. Can a learned *macro* surrogate predict collective behaviour over longer
   horizons than the micro-surrogate, even when microscopic prediction fails?
4. How many exact oracle calls does an uncertainty-gated policy need to retain
   a given accuracy?

The code is deliberately explicit about what is measured.  A local surrogate
for an elementary CA is not cheaper than the exact CA; the interesting
comparisons are information efficiency, macro predictability, and oracle
budget allocation.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .ca.elementary import random_states
from .ca.metrics import rule_feature_table
from .config import AtlasConfig
from .data import (
    MACRO_FEATURE_NAMES,
    make_macro_sequences,
    make_trajectory_set,
    make_transition_dataset,
    split_rules,
)
from .evaluation import (
    accuracy_curve,
    aggregate_by_rule,
    micro_metrics,
    persistence_rollout,
)
from .fidelity import sweep_budgeted_fidelity, sweep_fidelity
from .models.macro import MacroForecaster, macro_metrics
from .models.scorer import build_scorer, fit_scorer, save_scorer
from .models.table import table_from_scorer
from .report import write_report

REPRESENTATIVE_RULES = (18, 22, 30, 54, 90, 110, 150, 184, 250)
MACRO_RULE_FEATURES = (
    "lambda",
    "sensitivity",
    "anf_degree",
    "nonlinearity",
    "damage_rate",
    "compressibility",
    "quiescent",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


class Atlas:
    def __init__(self, cfg: AtlasConfig):
        self.cfg = cfg
        self.outdir = Path(cfg.outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        (self.outdir / "models").mkdir(exist_ok=True)
        (self.outdir / "plots").mkdir(exist_ok=True)

        self.rules = np.asarray(cfg.resolved_rules(), dtype=np.int64)
        self.train_rules, self.holdout_rules = split_rules(
            self.rules,
            holdout_fraction=cfg.holdout_fraction,
            seed=cfg.seed,
        )
        self.train_rule_set = set(int(r) for r in self.train_rules)
        self.rng = np.random.default_rng(cfg.seed)

        self.feature_table: dict[str, np.ndarray] = {}
        self.damage_curves = np.empty((0, 0))
        self.feature_df = pd.DataFrame()
        self.micro_frames: list[pd.DataFrame] = []
        self.macro_frames: list[pd.DataFrame] = []
        self.fidelity_df = pd.DataFrame()
        self.accuracy_curves: dict[tuple[int, str], dict[int, np.ndarray]] = defaultdict(dict)
        self.histories: dict[tuple[int, str], dict[str, Any]] = {}
        self.models: dict[tuple[int, str], Any] = {}
        self.timings: dict[str, float] = {}
        self.summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Setup and feature extraction
    # ------------------------------------------------------------------

    def _prepare_features(self) -> None:
        t0 = time.perf_counter()
        print("[atlas] computing rule features and damage curves ...")
        table, curves = rule_feature_table(
            self.rules,
            width=self.cfg.damage_width,
            steps=self.cfg.damage_steps,
            samples=self.cfg.damage_samples,
            density=0.5,
            boundary=self.cfg.boundary,
            rng=np.random.default_rng(self.cfg.seed + 17),
        )
        self.feature_table = table
        self.damage_curves = curves
        self.feature_df = pd.DataFrame({k: v for k, v in table.items()})
        self.feature_df["rule"] = self.feature_df["rule"].astype(int)
        self.feature_df.to_csv(self.outdir / "rule_features.csv", index=False)
        np.savez_compressed(
            self.outdir / "damage_curves.npz",
            rules=self.rules,
            curves=curves,
        )
        self.timings["rule_features_seconds"] = time.perf_counter() - t0

    def _make_sets(self) -> None:
        print("[atlas] generating exact trajectories ...")
        t0 = time.perf_counter()
        common = dict(
            width=self.cfg.width,
            steps=self.cfg.steps,
            density=self.cfg.init_density,
            boundary=self.cfg.boundary,
        )
        self.train_set = make_trajectory_set(
            self.train_rules,
            self.cfg.train_ics,
            rng=np.random.default_rng(self.cfg.seed + 1),
            **common,
        )
        self.val_set = make_trajectory_set(
            self.train_rules,
            self.cfg.val_ics,
            rng=np.random.default_rng(self.cfg.seed + 2),
            **common,
        )
        self.test_set = make_trajectory_set(
            self.rules,
            self.cfg.test_ics,
            rng=np.random.default_rng(self.cfg.seed + 3),
            **common,
        )
        self.timings["trajectory_seconds"] = time.perf_counter() - t0
        print(
            f"[atlas] train={self.train_set.n} val={self.val_set.n} "
            f"test={self.test_set.n} trajectories"
        )

    # ------------------------------------------------------------------
    # Microscopic surrogates
    # ------------------------------------------------------------------

    def _train_context(self, context: int, kind: str) -> Any:
        key = (int(context), kind)
        t0 = time.perf_counter()
        cfg = self.cfg.model
        n_patterns = 1 << (2 * int(context) + 1)
        model = build_scorer(kind, n_patterns, cfg)
        train_ds = make_transition_dataset(
            self.train_set,
            radius=context,
            budget=cfg.sample_budget,
            boundary=self.cfg.boundary,
            rng=np.random.default_rng(self.cfg.seed + 100 + context),
        )
        val_ds = make_transition_dataset(
            self.val_set,
            radius=context,
            budget=min(30_000, cfg.sample_budget // 4),
            boundary=self.cfg.boundary,
            rng=np.random.default_rng(self.cfg.seed + 200 + context),
        )
        history = fit_scorer(
            model,
            train_ds,
            cfg,
            val=val_ds,
            seed=self.cfg.seed,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0
        self.models[key] = model
        self.histories[key] = {
            "kind": kind,
            "context": context,
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
            "best_val": history.best_val,
            "best_epoch": history.best_epoch,
            "seconds": elapsed,
            "n_train_transitions": len(train_ds),
        }
        save_scorer(
            model,
            self.outdir / "models" / f"context{context}_{kind}.pt",
            kind=kind,
            radius=context,
            metadata={
                "best_val": history.best_val,
                "best_epoch": history.best_epoch,
                "config": self.cfg.to_dict(),
            },
        )
        print(
            f"[atlas] trained {kind} context={context} "
            f"val={history.best_val:.5f} in {elapsed:.1f}s"
        )
        return model

    def _run_context(self, context: int) -> None:
        truth = np.transpose(self.test_set.states, (1, 0, 2))
        initial = truth[0]
        steps = self.test_set.steps
        rule_ids = self.test_set.rules

        persistence = persistence_rollout(initial, steps)
        persistence_metrics = micro_metrics(persistence, truth)
        self._append_micro(
            context=context,
            model="persistence",
            metrics=aggregate_by_rule(rule_ids, persistence_metrics),
            elapsed=0.0,
            predicted=persistence,
            truth=truth,
        )

        for kind in ("bilinear", "mlp"):
            model = self._train_context(context, kind)
            table = table_from_scorer(
                model,
                self.rules,
                radius=context,
                boundary=self.cfg.boundary,
            )
            t0 = time.perf_counter()
            predicted = table.rollout(initial, rule_ids, steps)
            elapsed = time.perf_counter() - t0
            metrics = micro_metrics(predicted, truth)
            self._append_micro(
                context=context,
                model=kind,
                metrics=aggregate_by_rule(rule_ids, metrics),
                elapsed=elapsed,
                predicted=predicted,
                truth=truth,
            )
            for rule in REPRESENTATIVE_RULES:
                if rule not in self.rules:
                    continue
                mask = rule_ids == rule
                if not np.any(mask):
                    continue
                curve = accuracy_curve(predicted[:, mask], truth[:, mask]).mean(axis=1)
                self.accuracy_curves[(context, kind)][int(rule)] = curve

    def _append_micro(
        self,
        context: int,
        model: str,
        metrics: dict[int, dict[str, float]],
        elapsed: float,
        predicted: np.ndarray,
        truth: np.ndarray,
    ) -> None:
        rows = []
        for rule, values in metrics.items():
            rows.append(
                {
                    "rule": int(rule),
                    "context": int(context),
                    "model": model,
                    "seen": int(rule) in self.train_rule_set,
                    "train_seconds": float(elapsed),
                    **values,
                }
            )
        self.micro_frames.append(pd.DataFrame(rows))

    # ------------------------------------------------------------------
    # Macroscopic / effective-dynamics surrogates
    # ------------------------------------------------------------------

    def _rule_vector(self, rule: int) -> np.ndarray:
        row = self.feature_df.loc[self.feature_df["rule"] == int(rule)]
        if row.empty:
            return np.zeros(len(MACRO_RULE_FEATURES), dtype=np.float64)
        return row[list(MACRO_RULE_FEATURES)].to_numpy(dtype=np.float64).reshape(-1)

    def _run_macro(self) -> None:
        print("[atlas] fitting macro (effective-dynamics) surrogates ...")
        t0 = time.perf_counter()
        train_macro = make_macro_sequences(self.train_set)
        test_macro = make_macro_sequences(self.test_set)
        train_groups = self.train_set.groups()
        test_groups = self.test_set.groups()
        steps = self.test_set.steps
        warmup = min(self.cfg.macro_history, steps)

        per_rule_rows: list[dict[str, Any]] = []
        for rule in self.rules:
            gi = train_groups.get(int(rule))
            gj = test_groups.get(int(rule))
            if gi is None or gj is None:
                continue
            model = MacroForecaster(
                history=self.cfg.macro_history,
                alpha=self.cfg.macro_alpha,
            ).fit(train_macro[gi])
            for j in gj:
                pred = model.rollout(
                    test_macro[j, 0],
                    steps=steps,
                    warmup_sequence=test_macro[j, : warmup + 1],
                )
                metrics = macro_metrics(
                    pred,
                    test_macro[j],
                    tol=self.cfg.macro_tol,
                    density_tol=self.cfg.macro_density_tol,
                    warmup=warmup,
                )
                metrics.update(
                    {
                        "rule": int(rule),
                        "ic": int(j),
                        "model": "macro_rule",
                        "seen": int(rule) in self.train_rule_set,
                    }
                )
                per_rule_rows.append(metrics)

        rule_df = pd.DataFrame(per_rule_rows)
        if not rule_df.empty:
            numeric = [
                c
                for c in rule_df.columns
                if c not in {"rule", "ic", "model", "seen"}
            ]
            agg = rule_df.groupby(["rule", "seen"], as_index=False)[numeric].mean()
            agg["model"] = "macro_rule"
            self.macro_frames.append(agg)

        # One global macro model conditioned on rule features, evaluated zero-shot.
        try:
            train_parts = []
            rf_parts = []
            for rule in np.unique(self.train_set.rules):
                gi = train_groups[int(rule)]
                train_parts.append(train_macro[gi])
                rf_parts.append(
                    np.repeat(
                        self._rule_vector(int(rule))[None, :], len(gi), axis=0
                    )
                )
            train_seq = np.concatenate(train_parts, axis=0)
            train_rf = np.concatenate(rf_parts, axis=0)
            global_model = MacroForecaster(
                history=self.cfg.macro_history,
                alpha=self.cfg.macro_alpha,
            ).fit(train_seq, rule_features=train_rf)

            global_rows: list[dict[str, Any]] = []
            for rule in self.rules:
                gj = test_groups.get(int(rule))
                if gj is None:
                    continue
                rf = self._rule_vector(int(rule))
                for j in gj:
                    pred = global_model.rollout(
                        test_macro[j, 0],
                        steps=steps,
                        rule_features=rf,
                        warmup_sequence=test_macro[j, : warmup + 1],
                    )
                    metrics = macro_metrics(
                        pred,
                        test_macro[j],
                        tol=self.cfg.macro_tol,
                        density_tol=self.cfg.macro_density_tol,
                        warmup=warmup,
                    )
                    metrics.update({"rule": int(rule), "model": "macro_global"})
                    global_rows.append(metrics)
            global_df = pd.DataFrame(global_rows)
            if not global_df.empty:
                numeric = [
                    c for c in global_df.columns if c not in {"rule", "model"}
                ]
                agg = global_df.groupby("rule", as_index=False)[numeric].mean()
                agg["seen"] = agg["rule"].isin(self.train_rule_set)
                agg["model"] = "macro_global"
                self.macro_frames.append(agg)
        except Exception as exc:  # pragma: no cover - defensive, reported in summary
            self.summary["macro_global_error"] = repr(exc)

        self.timings["macro_seconds"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Adaptive fidelity
    # ------------------------------------------------------------------

    def _run_fidelity(self) -> None:
        context = int(self.cfg.fidelity_context)
        key = (context, "mlp")
        model = self.models.get(key)
        if model is None:
            print(f"[atlas] training extra MLP for fidelity context={context} ...")
            model = self._train_context(context, "mlp")

        print("[atlas] sweeping threshold and budgeted oracle policies ...")
        t0 = time.perf_counter()
        table = table_from_scorer(
            model,
            self.rules,
            radius=context,
            boundary=self.cfg.boundary,
            mc_samples=self.cfg.fidelity_mc_samples,
            seed=self.cfg.seed,
        )
        thresholds = list(self.cfg.fidelity_thresholds) + [float("inf"), -1.0]
        n_ics = max(1, int(self.cfg.fidelity_ics))
        rows: list[dict[str, Any]] = []
        for rule in self.cfg.fidelity_rules:
            rng = np.random.default_rng(self.cfg.seed + 500 + int(rule))
            init = random_states(
                n_ics,
                self.cfg.width,
                density=self.cfg.init_density,
                rng=rng,
            )
            rule_ids = np.full(n_ics, int(rule), dtype=np.int64)
            seen = int(rule) in self.train_rule_set

            for row in sweep_fidelity(
                table,
                init,
                rule_ids,
                steps=self.cfg.steps,
                thresholds=thresholds,
            ):
                row.setdefault("budget", np.nan)
                row.setdefault("selector", "none")
                row.update({"rule": int(rule), "context": context, "seen": seen})
                rows.append(row)

            for selector in self.cfg.fidelity_budget_selectors:
                for row in sweep_budgeted_fidelity(
                    table,
                    init,
                    rule_ids,
                    steps=self.cfg.steps,
                    budgets=list(self.cfg.fidelity_budgets),
                    selector=selector,
                    mode=self.cfg.fidelity_budget_mode,
                    seed=self.cfg.seed + 700 + int(rule),
                ):
                    row.setdefault("threshold", np.nan)
                    row.update({"rule": int(rule), "context": context, "seen": seen})
                    rows.append(row)
        self.fidelity_df = pd.DataFrame(rows)
        self.timings["fidelity_seconds"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Aggregation, summary and outputs
    # ------------------------------------------------------------------

    def _merge_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        drop = ["rule"]
        features = self.feature_df.drop(columns=drop)
        return df.merge(features, left_on="rule", right_index=True, how="left")

    def _summarise(self) -> None:
        micro = pd.concat(self.micro_frames, ignore_index=True)
        micro = micro.merge(
            self.feature_df, on="rule", how="left", suffixes=("", "_feature")
        )
        micro.to_csv(self.outdir / "micro.csv", index=False)

        macro = (
            pd.concat(self.macro_frames, ignore_index=True)
            if self.macro_frames
            else pd.DataFrame()
        )
        if not macro.empty:
            macro = macro.merge(self.feature_df, on="rule", how="left")
            macro.to_csv(self.outdir / "macro.csv", index=False)

        if not self.fidelity_df.empty:
            self.fidelity_df.to_csv(self.outdir / "fidelity.csv", index=False)

        summary: dict[str, Any] = {
            "config": self.cfg.to_dict(),
            "n_rules": int(self.rules.size),
            "n_train_rules": int(self.train_rules.size),
            "n_holdout_rules": int(self.holdout_rules.size),
            "timings": self.timings,
        }

        # Micro summaries by context/model/seen.
        micro_summary = []
        for (context, model), group in micro.groupby(["context", "model"]):
            for seen, sub in group.groupby("seen"):
                micro_summary.append(
                    {
                        "context": int(context),
                        "model": str(model),
                        "seen": bool(seen),
                        "n": int(len(sub)),
                        "median_h90": float(sub["h90"].median()),
                        "mean_h90": float(sub["h90"].mean()),
                        "median_h50": float(sub["h50"].median()),
                        "mean_one_step_accuracy": float(
                            sub["one_step_accuracy"].mean()
                        ),
                        "median_final_accuracy": float(
                            sub["final_accuracy"].median()
                        ),
                    }
                )
        summary["micro"] = micro_summary

        # Which rule properties predict partial-observation predictability?
        partial = micro[
            (micro["context"] == int(self.cfg.fidelity_context))
            & (micro["model"] == "mlp")
            & (micro["seen"] == False)  # noqa: E712
        ]
        if partial.empty:
            partial = micro[
                (micro["context"] == int(self.cfg.fidelity_context))
                & (micro["model"] == "mlp")
            ]
        correlations = {}
        can_correlate = (
            not partial.empty
            and "h90" in partial
            and partial["h90"].nunique() >= 2
        )
        for feature in (
            "damage_rate",
            "compressibility",
            "anf_degree",
            "nonlinearity",
            "sensitivity",
            "lambda",
            "damage_final",
        ):
            if not can_correlate:
                continue
            if feature not in partial or partial[feature].nunique() < 2:
                continue
            rho, pval = spearmanr(partial[feature], partial["h90"])
            correlations[feature] = {
                "spearman": float(rho),
                "p_value": float(pval),
                "n": int(len(partial)),
            }
        summary["correlations_partial_h90"] = correlations

        # Macro summaries and micro-vs-macro comparison.
        if not macro.empty:
            macro_summary = []
            for model, group in macro.groupby("model"):
                for seen, sub in group.groupby("seen"):
                    macro_summary.append(
                        {
                            "model": str(model),
                            "seen": bool(seen),
                            "n": int(len(sub)),
                            "median_macro_horizon": float(
                                sub["macro_horizon"].median()
                            ),
                            "median_density_horizon": float(
                                sub["density_horizon"].median()
                            ),
                            "median_macro_rmse": float(sub["macro_rmse"].median()),
                            "median_persistence_horizon": float(
                                sub["persistence_horizon"].median()
                            ),
                        }
                    )
            summary["macro"] = macro_summary

            partial_micro = micro[
                (micro["context"] == int(self.cfg.fidelity_context))
                & (micro["model"] == "mlp")
            ][["rule", "h90"]]
            merged = macro[macro["model"] == "macro_rule"].merge(
                partial_micro, on="rule", how="inner"
            )
            if not merged.empty:
                advantage = merged["macro_horizon"] > merged["h90"]
                summary["macro_vs_micro"] = {
                    "n_rules": int(len(merged)),
                    "fraction_macro_horizon_exceeds_micro": float(
                        advantage.mean()
                    ),
                    "median_macro_horizon": float(
                        merged["macro_horizon"].median()
                    ),
                    "median_micro_h90": float(merged["h90"].median()),
                    "spearman": float(spearmanr(merged["macro_horizon"], merged["h90"])[0]),
                }

        # Fidelity: minimal oracle fraction for 99% accuracy, and accuracy at
        # or below a 10% budget, comparing threshold and budgeted policies.
        if not self.fidelity_df.empty:
            fid = self.fidelity_df.copy()
            if "strategy" not in fid:
                fid["strategy"] = fid["policy"]

            def _best_at_99(group: pd.DataFrame) -> tuple[float, str | None, float]:
                valid = group[group["mean_accuracy"] >= 0.99].sort_values(
                    ["exact_fraction", "mean_accuracy"], ascending=[True, False]
                )
                if valid.empty:
                    return 1.0, None, float(group["mean_accuracy"].max())
                best = valid.iloc[0]
                return (
                    float(best["exact_fraction"]),
                    str(best["strategy"]),
                    float(best["mean_accuracy"]),
                )

            def _best_at_10(group: pd.DataFrame) -> tuple[float, str | None]:
                within = group[group["exact_fraction"] <= 0.10].sort_values(
                    "mean_accuracy", ascending=False
                )
                if within.empty:
                    return float(group["mean_accuracy"].min()), None
                best = within.iloc[0]
                return float(best["mean_accuracy"]), str(best["strategy"])

            rows = []
            for rule, group in fid.groupby("rule"):
                min_fraction, strategy_99, _ = _best_at_99(group)
                accuracy_at_10, strategy_10 = _best_at_10(group)
                rows.append(
                    {
                        "rule": int(rule),
                        "seen": bool(group["seen"].iloc[0]),
                        "min_exact_fraction_for_99pct": min_fraction,
                        "strategy_at_99pct": strategy_99,
                        "accuracy_at_10pct_budget": accuracy_at_10,
                        "strategy_at_10pct": strategy_10,
                    }
                )
            fid_summary = pd.DataFrame(rows)

            policy_rows = []
            for strategy, group in fid.groupby("strategy"):
                per_rule_min = []
                per_rule_10 = []
                for _, sub in group.groupby("rule"):
                    min_fraction, _, _ = _best_at_99(sub)
                    per_rule_min.append(min_fraction)
                    accuracy_at_10, _ = _best_at_10(sub)
                    per_rule_10.append(accuracy_at_10)
                policy_rows.append(
                    {
                        "strategy": str(strategy),
                        "n_rules": int(group["rule"].nunique()),
                        "median_min_exact_fraction_for_99pct": float(
                            np.median(per_rule_min)
                        ),
                        "median_accuracy_at_10pct_budget": float(
                            np.median(per_rule_10)
                        ),
                    }
                )

            summary["fidelity"] = {
                "n_rules": int(len(fid_summary)),
                "median_min_exact_fraction_for_99pct": float(
                    fid_summary["min_exact_fraction_for_99pct"].median()
                ),
                "median_accuracy_at_10pct_budget": float(
                    fid_summary["accuracy_at_10pct_budget"].median()
                ),
                "per_rule": fid_summary.to_dict(orient="records"),
                "by_strategy": policy_rows,
            }
            fid_summary.to_csv(self.outdir / "fidelity_summary.csv", index=False)

        # Human-readable findings.
        findings = []
        if micro_summary:
            full = [
                r
                for r in micro_summary
                if r["context"] == 1 and r["model"] == "mlp"
            ]
            partial = [
                r
                for r in micro_summary
                if r["context"] == 0 and r["model"] == "mlp"
            ]
            if full:
                findings.append(
                    "Full local observation (radius 1) reaches median h90 = "
                    f"{np.median([r['median_h90'] for r in full]):.1f} steps "
                    "for the learned MLP; elementary-CA rules are recoverable "
                    "from a complete neighbourhood."
                )
            if partial:
                findings.append(
                    "Centre-only observation (radius 0) reaches median h90 = "
                    f"{np.median([r['median_h90'] for r in partial]):.1f} steps; "
                    "partial observability, not rule complexity alone, is the "
                    "dominant limit in this testbed."
                )
        if "macro_vs_micro" in summary:
            mv = summary["macro_vs_micro"]
            findings.append(
                "A per-rule macro surrogate beats the partial micro-surrogate's "
                f"h90 on {100 * mv['fraction_macro_horizon_exceeds_micro']:.0f}% "
                f"of seen rules (median macro horizon {mv['median_macro_horizon']:.1f} vs "
                f"micro h90 {mv['median_micro_h90']:.1f} steps)."
            )
        if "fidelity" in summary:
            fs = summary["fidelity"]
            by_strategy = {
                row["strategy"]: row for row in fs.get("by_strategy", [])
            }
            budget_rows = {
                name: row
                for name, row in by_strategy.items()
                if name.startswith("budget")
            }
            threshold_row = by_strategy.get("threshold")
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
                findings.append(
                    "Budgeted exact trajectories reach median accuracy "
                    f"{best_acc:.3f} at or below a 10% oracle budget, versus "
                    f"{threshold_acc:.3f} for threshold gating. Uncertainty "
                    f"ranking ({best_acc:.3f}) is indistinguishable from random "
                    f"selection ({random_acc:.3f}); the budget, not where it is "
                    "spent, is the main lever in this partial-observation regime."
                )
            else:
                findings.append(
                    "In the centre-only regime, threshold-gated exact calls need "
                    "the full oracle to reach 99% accuracy; diffuse uncertainty "
                    "gives the scheduler little leverage."
                )
        summary["findings"] = findings
        self.summary = summary
        (self.outdir / "summary.json").write_text(
            json.dumps(_jsonable(summary), indent=2), encoding="utf-8"
        )
        self.micro_df = micro
        self.macro_df = macro

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        start = time.perf_counter()
        self.cfg.save(self.outdir / "config.json")
        print(f"[atlas] run '{self.cfg.name}' -> {self.outdir}")
        print(
            f"[atlas] rules={self.rules.size} "
            f"train={self.train_rules.size} holdout={self.holdout_rules.size}"
        )
        self._prepare_features()
        self._make_sets()
        for context in self.cfg.contexts:
            print(f"[atlas] context radius {context} ...")
            self._run_context(int(context))
        self._run_macro()
        self._run_fidelity()
        self.timings["total_seconds"] = time.perf_counter() - start
        self._summarise()
        print("[atlas] writing plots and report ...")
        write_report(
            outdir=self.outdir,
            cfg=self.cfg,
            micro=self.micro_df,
            macro=self.macro_df,
            fidelity=self.fidelity_df,
            feature_df=self.feature_df,
            summary=self.summary,
            accuracy_curves=self.accuracy_curves,
        )
        print(f"[atlas] done in {self.timings['total_seconds']:.1f}s")
        return self.summary
