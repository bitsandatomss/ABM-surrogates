"""Budgeted routing of seeded flocking scenarios to the exact simulator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .flocking import COLUMNS, Study, initial_order, recursive, simulate


def scenarios(count, seed, repeat, source):
    if source is None:
        if count < 1 or seed < 0:
            raise ValueError("Use positive cases and a nonnegative seed")
        rng = np.random.default_rng([seed, repeat, 7381])
        x = rng.uniform([.4, .05, 0, 0], [3., .5, 4., 4.], (count, 4))
        shifted = rng.permutation(count)[:count // 2]
        x[shifted, 3] = rng.uniform(4.5, 6.2, len(shifted))
        frame = pd.DataFrame(x, columns=COLUMNS)
        frame["seed"] = rng.integers(2**63, size=count, dtype=np.int64)
        return frame
    frame = pd.read_csv(source, dtype={"seed": str}, float_precision="round_trip")
    if frame.empty or not set(COLUMNS + ["seed"]).issubset(frame):
        raise ValueError(f"Expected a nonempty CSV with {COLUMNS + ['seed']}")
    frame = frame[COLUMNS + ["seed"]].copy()
    x = frame[COLUMNS].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and (x[:, 0] > 0).all() and (x[:, 1:] >= 0).all()):
        raise ValueError("Use finite positive density and nonnegative speed and noise")
    if not frame.seed.str.fullmatch(r"[0-9]{1,19}").fillna(False).all():
        raise ValueError("Seeds must be nonnegative integers")
    if any(int(s) >= 2**63 for s in frame.seed):
        raise ValueError("Seeds must fit signed int64")
    frame["seed"] = frame.seed.astype(np.int64)
    return frame


def learn(study, cfg, repeat, queries, batch):
    """Refit on random-policy paths and estimate future MAE on disjoint calibration data."""
    design = pd.read_csv(study / f"design-{repeat}.csv", index_col="id",
                         float_precision="round_trip")
    train = queries[(queries.repeat == repeat) & (queries.policy == "random")]
    ids = train.sort_values("order").id.to_numpy()
    cal = design.index[design.split == "calibration"].to_numpy()
    if (len(np.unique(ids)) != cfg.initial + cfg.batch * cfg.rounds
            or len(ids) != len(np.unique(ids)) or len(cal) != cfg.calibration
            or not design.index.is_unique or not design.loc[ids, "split"].eq("pool").all()):
        raise ValueError("Invalid training or calibration partition")
    with np.load(study / f"paths-{repeat}.npz") as archive:
        index = pd.Index(archive["ids"])
        rows = index.get_indexer(np.r_[ids, cal])
        if (rows < 0).any():
            raise ValueError("Missing simulation in path archive")
        paths = archive["exact"][rows]
    x = batch[COLUMNS].to_numpy(dtype=float)
    initial = np.array([initial_order(z, s, cfg) for z, s in zip(x, batch.seed)])
    inputs = np.vstack([design.loc[cal, COLUMNS].to_numpy(), x])
    targets = paths[len(ids):]
    start = np.r_[targets[:, 0], initial]
    forecasts = recursive(design.loc[ids, COLUMNS].to_numpy(), paths[:len(ids)], inputs, start)
    n = len(cal)
    loss = np.abs(forecasts[:n] - targets[:, 1:]).mean(axis=1)
    features = np.column_stack([inputs, start, forecasts.mean(axis=1),
                                forecasts.std(axis=1), forecasts[:, -1]])
    risk = ExtraTreesRegressor(n_estimators=cfg.trees, min_samples_leaf=3,
                               random_state=repeat)
    risk.fit(features[:n], loss)
    return forecasts[n:], risk.predict(features[n:])


def route(batch, prediction, scores, budget, oracle):
    """Execute only the selected cases. The oracle never receives unselected IDs."""
    if not 0 <= budget <= len(batch):
        raise ValueError("Budget must be between zero and batch size")
    order = np.argsort(-scores, kind="stable")
    hybrid = prediction.copy()
    for i in order[:budget]:
        hybrid[i] = oracle(i)
    return hybrid, order


def frontier(loss, order, repeat, split, budget):
    """Exact expectation over uniform subsets and infeasible perfect ranking."""
    n = len(loss)
    best = np.argsort(-loss)
    for k in sorted({budget, *(int(n * p / 100) for p in range(0, 101, 5))}):
        remaining = order[k:]
        random = loss.mean() * (n - k) / n
        routed = loss[remaining].sum() / n
        row = dict(repeat=repeat, calls=k, fraction=k / n, routed=routed,
                   random=random, best=loss[best[k:]].sum() / n, gain=random - routed)
        for label in ("iid", "shift"):
            mask = split == label
            row[label + "_calls"] = int(mask[order[:k]].sum())
            if mask.any():
                row[label + "_mae"] = loss[remaining][mask[remaining]].sum() / mask.sum()
        yield row


def dispatch(study: Path, output: Path, cases=100, budget=20, seed=2026,
             audit=False, source=None, repeat=0):
    if source is not None and audit:
        raise ValueError("Audit uses independent generated batches. Omit --input.")
    if not (study / "config.json").is_file():
        raise ValueError("Supply a completed flock study using --study")
    cfg = Study(**json.loads((study / "config.json").read_text()))
    if not 0 <= repeat < cfg.repeats:
        raise ValueError("Repeat outside source study")
    queries = pd.read_csv(study / "queries.csv")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty --outdir to keep dispatch runs separate")
    output.mkdir(parents=True, exist_ok=True)
    curves = []
    total = 0
    for r in range(cfg.repeats) if audit else [repeat]:
        batch = scenarios(cases, seed, r, source)
        pred, scores = learn(study, cfg, r, queries, batch)
        x = batch[COLUMNS].to_numpy(dtype=float)
        seeds = batch.seed.to_numpy()
        cache = {}

        def oracle(i):
            if i not in cache:
                cache[i] = simulate(x[i], seeds[i], cfg)[1:]
            return cache[i]

        hybrid, order = route(batch, pred, scores, budget, oracle)
        batch["estimated_mae"] = scores
        batch["rank"] = np.argsort(order) + 1
        batch["exact"] = batch["rank"] <= budget
        batch["outside_training_box"] = ((x < [.4, .05, 0, 0]) | (x > [3, .5, 4, 4])).any(axis=1)
        arrays = dict(predicted=pred, delivered=hybrid)
        if audit:
            truth = np.stack([oracle(i) for i in range(len(batch))])
            loss = np.abs(truth - pred).mean(axis=1)
            batch["observed_mae"] = loss
            split = np.where(batch.outside_training_box, "shift", "iid")
            curves.extend(frontier(loss, order, r, split, budget))
            arrays["truth"] = truth
        total += len(cache)
        batch.to_csv(output / f"batch-{r}.csv", index_label="id")
        np.savez_compressed(output / f"forecast-{r}.npz", **arrays)
    summary = dict(study=str(study.resolve()), audit=audit, calls=total,
                   cases_per_batch=len(batch), budget_per_batch=budget, seed=seed,
                   repeat=None if audit else repeat, source=str(source) if source else None,
                   training_per_model=cfg.initial + cfg.batch * cfg.rounds,
                   risk_examples_per_model=cfg.calibration)
    if audit:
        df = pd.DataFrame(curves)
        df.to_csv(output / "frontier.csv", index=False)
        summary.update(report(df, output, budget, len(batch), total))
    manifest = output / "summary.json"
    manifest.write_text(json.dumps(summary, indent=2))
    return output / "report.md" if audit else manifest


def report(df, output, budget, size, total):
    from matplotlib.figure import Figure

    selected = df[df.calls == budget]
    gain = selected.gain.to_numpy()
    rng = np.random.default_rng(734)
    samples = rng.choice(gain, size=(10000, len(gain))).mean(axis=1)
    interval = np.quantile(samples, [.025, .975]).tolist() if len(gain) > 1 else None
    means = df.groupby("calls").mean()
    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    for key, label, color in [("random", "Uniform expectation", "#65758c"),
                              ("routed", "Learned ranking", "#007f76"),
                              ("best", "Perfect hindsight", "#b56b26")]:
        left.plot(means.index, means[key], label=label, color=color, lw=2)
    left.set(ylabel="Batch MAE", title="Error after exact replacements")
    left.legend(frameon=False, fontsize=9)
    right.axhline(0, color="#65758c", ls="--")
    for _, group in df.groupby("repeat"):
        right.plot(group.calls, group.gain, color="#007f76", alpha=.18)
    right.plot(means.index, means.gain, color="#007f76", lw=2.5)
    right.set(ylabel="Random MAE minus routed MAE", title="Gain over random by repeat")
    for axis in (left, right):
        axis.axvline(budget, ls=":", color="#303747")
        axis.set_xlabel("Exact simulations per batch")
        axis.grid(alpha=.15)
    fig.savefig(output / "routing.png", dpi=160)
    uncertainty = (f"Paired bootstrap 95% interval [{interval[0]:+.5f}, {interval[1]:+.5f}]."
                   if interval else "One repeat cannot estimate between-run uncertainty.")
    lines = ["# Which forecasts merit an exact simulation?", "",
             f"At **{budget} of {size}** calls, routing reduced mean absolute error by "
             f"**{gain.mean():+.5f}** versus uniform selection. Positive values favor routing. "
             f"It beat the uniform expectation in {sum(gain > 0)} of {len(gain)} batches.",
             "", uncertainty + " Repeats are resampled as whole batches. Small samples limit precision.",
             "", "![Budget and gain curves](routing.png)", "",
             "| Exact calls | Learned MAE | Uniform MAE | Hindsight minimum | Mean shifted calls |",
             "|---:|---:|---:|---:|---:|"]
    for k, row in means.iterrows():
        lines.append(f"| {k} | {row.routed:.5f} | {row.random:.5f} | {row.best:.5f} "
                     f"| {row.shift_calls:.1f} |")
    lines += ["", f"The audit used {total} new exact paths across all repeats. "
              "Each ranking was fixed before any audit outcomes were observed. "
              "Exact replacement removes the selected seeded forecast's error. "
              "Uniform selection uses its analytic expectation. Hindsight uses the true errors "
              "and cannot be deployed.", "",
              "Each batch mixes ordinary conditions with higher second-half noise. "
              "The risk model learned errors only from ordinary calibration cases. "
              "Its scores are ranking estimates without a coverage guarantee. "
              "Training and calibration paths came from the source study and are outside the "
              "new batch budget. These curves measure calls, not elapsed time."]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return dict(mean_gain=float(gain.mean()), bootstrap95=interval,
                routed_mae=float(selected.routed.mean()), uniform_mae=float(selected.random.mean()),
                hindsight_mae=float(selected.best.mean()), wins=int(sum(gain > 0)))

