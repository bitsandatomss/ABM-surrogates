"""A controlled experiment in adaptive emulation of collective motion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


@dataclass(frozen=True)
class Study:
    seed: int = 42
    repeats: int = 5
    agents: int = 80
    steps: int = 40
    pool: int = 300
    initial: int = 24
    batch: int = 12
    rounds: int = 4
    calibration: int = 49
    test: int = 80
    trees: int = 64
    coverage: float = 0.9

    def __post_init__(self):
        if self.seed < 0 or min(self.repeats, self.batch, self.rounds,
                                self.calibration, self.test) < 1:
            raise ValueError("Use positive counts and a nonnegative seed")
        if min(self.initial, self.steps, self.agents, self.trees) < 2:
            raise ValueError("Need at least two agents, steps, trees and initial runs")
        if self.initial + self.batch * self.rounds > self.pool:
            raise ValueError("Training budget exceeds candidate pool")
        if not 0 < self.coverage < 1:
            raise ValueError("Coverage must lie strictly between zero and one")


def advance(pos, angle, side, speed, perturbation):
    """Unit interaction radius, periodic square, synchronous update including self."""
    dx = pos[:, None, 0] - pos[:, 0]
    dy = pos[:, None, 1] - pos[:, 1]
    dx -= side * np.rint(dx / side)
    dy -= side * np.rint(dy / side)
    near = dx * dx + dy * dy <= 1.
    velocity = np.column_stack((np.cos(angle), np.sin(angle)))
    local = near @ velocity
    heading = np.arctan2(local[:, 1], local[:, 0])
    return (pos + speed * velocity) % side, heading + perturbation


def initialize(density, seed, cfg):
    """Construct a seeded initial state without advancing the simulation."""
    rng = np.random.default_rng(seed)
    side = np.sqrt(cfg.agents / density)
    pos = rng.uniform(0, side, (cfg.agents, 2))
    angle = rng.uniform(-np.pi, np.pi, cfg.agents)
    return rng, side, pos, angle


def initial_order(x, seed, cfg):
    angle = initialize(x[0], seed, cfg)[-1]
    return np.hypot(np.cos(angle).mean(), np.sin(angle).mean())


def simulate(x, seed, cfg):
    """Return polarization at t=0,...,T. Noise widths are in radians."""
    density, speed, before, after = x
    rng, side, pos, angle = initialize(density, seed, cfg)
    path = np.empty(cfg.steps + 1)
    for t in range(cfg.steps + 1):
        path[t] = np.hypot(np.cos(angle).mean(), np.sin(angle).mean())
        if t < cfg.steps:
            width = before if t < cfg.steps // 2 else after
            pos, angle = advance(pos, angle, side, speed,
                                 rng.uniform(-width / 2, width / 2, cfg.agents))
    return path


def conformal_radius(truth, prediction, coverage):
    # One score per independent experiment, never one per time point.
    scores = np.max(np.abs(truth - prediction), axis=1)
    k = math.ceil((len(scores) + 1) * coverage)
    return 1. if k > len(scores) else float(np.sort(scores)[k - 1])


def acquire(model, x, remaining, count):
    """Greedy batch selection by integrated tree disagreement."""
    votes = np.stack([tree.predict(x[remaining]) for tree in model.estimators_])
    score = votes.var(axis=0).mean(axis=1)
    return remaining[np.argsort(-score, kind="stable")[:count]]


def recursive(x, paths, query, start):
    """Fit a common transition law, then free-run from initial order alone."""
    steps = paths.shape[1] - 1

    def features(z, p, t):
        return np.column_stack((z[:, :2], z[:, 2 + int(t >= steps // 2)],
                                p, np.full(len(z), t / steps)))

    design = np.vstack([features(x, paths[:, t], t) for t in range(steps)])
    model = make_pipeline(PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), Ridge(alpha=2.))
    model.fit(design, paths[:, 1:].T.ravel())
    p = start
    result = []
    for t in range(steps):
        p = model.predict(features(query, p, t)).clip(0, 1)
        result.append(p)
    return np.column_stack(result)


COLUMNS = ["density", "speed", "noise_before", "noise_after"]


def trial(cfg, repeat, output):
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, repeat]))
    n = cfg.pool + cfg.calibration + 2 * cfg.test
    x = rng.uniform([.4, .05, 0, 0], [3., .5, 4., 4.], (n, 4))
    x[-cfg.test:, 3] = rng.uniform(4.5, 6.2, cfg.test)
    seeds = rng.integers(2**63, size=n, dtype=np.int64)
    cache = {}
    durations = {}

    def oracle(ids):
        for i in ids:
            if i not in cache:
                tic = perf_counter()
                cache[i] = simulate(x[i], seeds[i], cfg)
                durations[i] = perf_counter() - tic
        return np.stack([cache[i] for i in ids])

    eval_ids = np.arange(cfg.pool, n)
    observed = oracle(eval_ids)
    query = x[eval_ids]
    cal = cfg.calibration
    rows, selections, forecasts = [], [], {}
    pool = np.arange(cfg.pool)
    order = rng.permutation(pool)
    for policy in ("random", "active"):
        ids = order[:cfg.initial]
        overhead = 0.
        for r in range(cfg.rounds + 1):
            paths = oracle(ids)
            tic = perf_counter()
            model = ExtraTreesRegressor(n_estimators=cfg.trees,
                                         random_state=int(seeds[r] % (2**32)))
            model.fit(x[ids], paths[:, 1:])
            overhead += perf_counter() - tic
            tic = perf_counter()
            pred = model.predict(query)
            latency = (perf_counter() - tic) / len(query)
            methods = {policy: pred}
            if policy == "random":
                methods["recursive"] = recursive(x[ids], paths, query, observed[:, 0])
                methods["persistence"] = np.repeat(observed[:, :1], cfg.steps, axis=1)
            for name, forecast in methods.items():
                radius = conformal_radius(observed[:cal, 1:], forecast[:cal], cfg.coverage)
                for split, start in (("iid", cal), ("shift", cal + cfg.test)):
                    sl = slice(start, start + cfg.test)
                    err = np.abs(observed[sl, 1:] - forecast[sl])
                    width = (np.minimum(1, forecast[sl] + radius)
                             - np.maximum(0, forecast[sl] - radius))
                    rows.append(dict(repeat=repeat, method=name, split=split,
                                     budget=len(ids), mae=err.mean(), final_mae=err[:, -1].mean(),
                                     coverage=(err.max(axis=1) <= radius).mean(),
                                     width=width.mean(), radius=radius,
                                     oracle_s=sum(durations[i] for i in ids),
                                     fit_select_s=overhead if name == policy else None,
                                     predict_s_per_path=latency if name == policy else None))
                if r == cfg.rounds:
                    forecasts[name] = forecast
            if r < cfg.rounds:
                tic = perf_counter()
                if policy == "active":
                    extra = acquire(model, x, np.setdiff1d(pool, ids), cfg.batch)
                    ids = np.concatenate([ids, extra])
                else:
                    ids = order[:len(ids) + cfg.batch]
                overhead += perf_counter() - tic
        selections.extend((repeat, policy, j, i) for j, i in enumerate(ids))

    used = np.array(sorted(cache))
    design = pd.DataFrame(x[used], columns=COLUMNS, index=used)
    design["seed"] = seeds[used]
    design["seconds"] = [durations[i] for i in used]
    design["split"] = np.repeat(["pool", "calibration", "iid", "shift"],
                                [cfg.pool, cal, cfg.test, cfg.test])[used]
    design.to_csv(output / f"design-{repeat}.csv", index_label="id")
    np.savez_compressed(output / f"paths-{repeat}.npz", ids=used, exact=oracle(used),
                        eval_ids=eval_ids, **forecasts)
    return rows, selections, sum(durations.values()), len(cache)

def run(cfg: Study, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    rows, selections = [], []
    calls, seconds = 0, 0.
    for repeat in range(cfg.repeats):
        metrics, chosen, elapsed, count = trial(cfg, repeat, output)
        rows.extend(metrics)
        selections.extend(chosen)
        calls += count
        seconds += elapsed
    df = pd.DataFrame(rows)
    df.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(selections, columns=["repeat", "policy", "order", "id"]).to_csv(
        output / "queries.csv", index=False)
    summary = dict(exact_calls=calls, simulator_seconds=seconds,
                   python=platform.python_version(), numpy=np.__version__,
                   sklearn=sklearn.__version__, pandas=pd.__version__)
    final = df[df.budget == df.budget.max()]
    lines = ["# Collective motion under a noise intervention", "",
             f"{cfg.repeats} paired runs · {cfg.agents} agents · {cfg.steps} steps · "
             f"{int(df.budget.max())} training paths per policy", "",
             "![Learning curves and calibration](benchmark.png)", "",
             "## Final budget", "",
             "| Test | Model | Path MAE | Last step MAE | Whole path covered | Mean band width |",
             "|---|---|---:|---:|---:|---:|"]
    for (split, method), g in final.groupby(["split", "method"]):
        lines.append(f"| {split} | {method} | {g.mae.mean():.4f} | {g.final_mae.mean():.4f} "
                     f"| {g.coverage.mean():.1%} | {g.width.mean():.3f} |")
    lines.extend(["", "## Does active sampling help?", ""])
    for split, g in final.groupby("split"):
        pairs = g.pivot(index="repeat", columns="method", values="mae")
        delta = (pairs.random - pairs.active).to_numpy()
        summary[split] = dict(paired_gain=delta.tolist(), mean_gain=delta.mean())
        lines.extend([f"**{split}** · Random minus active MAE averaged {delta.mean():+.5f}. "
                      f"Active won {sum(delta > 0)} of {len(delta)} repeats. "
                      f"Observed range [{delta.min():+.5f}, {delta.max():+.5f}].", ""])
    active = final[(final.method == "active") & (final.split == "iid")]
    cost = seconds / calls
    infer = active.predict_s_per_path.mean()
    setup = (active.oracle_s + active.fit_select_s).mean() + cfg.calibration * (cost + infer)
    breakeven = math.ceil(setup / (cost - infer)) if cost > infer else None
    summary.update(active_setup_s=setup, active_predict_s=infer, break_even_paths=breakeven)
    lines += ["## Cost and interpretation", "",
              f"The benchmark ran {calls} unique simulations in {seconds:.2f} s of simulator time "
              "including both policies and evaluation. Shared calls count once.", "",
              f"Mean simulation {cost*1000:.3f} ms per path. Active forest batch prediction "
              f"{infer*1000:.3f} ms per path. Estimated setup {setup:.2f} s including fitting, "
              f"selection and {cfg.calibration} calibration runs. Estimated break-even "
              f"{breakeven if breakeven else 'unreached'} new paths. This compares serial simulation "
              "with batched point prediction, excludes test audits and I/O, and assumes the "
              "observed error is acceptable.", "",
              f"Bands target {cfg.coverage:.1%} simultaneous coverage over all forecast steps "
              "for one exchangeable new path. Shift changes second-half noise beyond the "
              "training range and has no coverage guarantee. Width 1 spans all possible orders.", "",
              "Both forests know the planned noise schedule. Recursive ridge also sees initial "
              "polarization, as does persistence. Baselines use the random budget grid. "
              "The experiment forecasts collective order, not individual positions. "
              "Tree disagreement is a sampling heuristic. A win count is descriptive."]
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(df, cfg, output)
    report = output / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def plot(df, cfg, output):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 6.5), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    for j, split in enumerate(("iid", "shift")):
        axes[0, j].set_title(["Within training distribution", "Higher intervention noise"][j])
        for method, group in df[df.split == split].groupby("method"):
            for ax, metric in zip(axes[:, j], ["mae", "coverage"]):
                table = group.groupby("budget")[metric].agg(["mean", "min", "max"])
                line, = ax.plot(table.index, table["mean"], "o-", label=method)
                ax.fill_between(table.index, table["min"].to_numpy(), table["max"].to_numpy(),
                                color=line.get_color(), alpha=.09)
                ax.grid(alpha=.18)
        axes[1, j].axhline(cfg.coverage, ls="--", color="#334455")
        axes[1, j].set_xlabel("Training trajectories")
        axes[1, j].set_ylim(-.03, 1.04)
    axes[0, 0].set_ylabel("Mean absolute error")
    axes[1, 0].set_ylabel("Whole-path coverage")
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("Polarization forecasts   /   Mean and range across repeats")
    fig.savefig(output / "benchmark.png", dpi=155)

