"""Command-line interface.

Examples
--------
``python -m surrogate_abm demo --fast``
    A small end-to-end predictability atlas.

``python -m surrogate_abm atlas --config configs/quick.json``
    A reproducible configured run.

``python -m surrogate_abm features --rules 30,90,110,184``
    Inspect rule-complexity and damage-spreading features.

``python -m surrogate_abm lifelike --rules life,highlife,seeds``
    Exact 2-D Life-like automata with macroscopic observables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .ca.metrics import rule_feature_table
from .config import AtlasConfig, full_config, load_config, quick_config
from .flocking import Study
from .version import __version__


def _parse_rules(text: str) -> str | list[int]:
    text = text.strip()
    if text.lower() == "all":
        return "all"
    return [int(part) for part in text.split(",") if part.strip()]


def _apply_overrides(cfg: AtlasConfig, args: argparse.Namespace) -> AtlasConfig:
    if getattr(args, "outdir", None):
        cfg.outdir = args.outdir
    if getattr(args, "rules", None):
        cfg.rules = _parse_rules(args.rules)
        cfg.fidelity_rules = [
            r for r in cfg.fidelity_rules if r in set(cfg.resolved_rules())
        ]
    if getattr(args, "contexts", None):
        cfg.contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    for attr in ("width", "steps"):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(cfg, attr, value)
    if getattr(args, "epochs", None) is not None:
        cfg.model.epochs = args.epochs
    if getattr(args, "budget", None) is not None:
        cfg.model.sample_budget = args.budget
    if getattr(args, "seed", None) is not None:
        cfg.seed = args.seed
    return cfg


def _cmd_atlas(args: argparse.Namespace) -> int:
    from .atlas import Atlas

    if args.config:
        cfg = load_config(args.config)
    elif args.full:
        cfg = full_config()
    else:
        cfg = quick_config()
    cfg = _apply_overrides(cfg, args)
    cfg.save(Path(cfg.outdir) / "config.json")
    summary = Atlas(cfg).run()
    for finding in summary.get("findings", []):
        print(f"- {finding}")
    print(f"report: {Path(cfg.outdir) / 'report.md'}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .atlas import Atlas

    cfg = quick_config(outdir=args.outdir)
    if args.fast:
        cfg.name = "demo-fast"
        cfg.rules = list(range(64))
        cfg.width = 48
        cfg.steps = 60
        cfg.train_ics = 10
        cfg.val_ics = 4
        cfg.test_ics = 4
        cfg.damage_width = 96
        cfg.damage_steps = 80
        cfg.damage_samples = 8
        cfg.model.epochs = 30
        cfg.model.sample_budget = 80_000
        cfg.fidelity_rules = [18, 22, 30, 45, 54, 60]
        cfg.fidelity_ics = 10
        cfg.fidelity_thresholds = [
            0.0, 0.05, 0.10, 0.20, 0.40, 0.70, 0.90, 0.95, 0.99, 0.999
        ]
        cfg.fidelity_mc_samples = 24
    else:
        cfg.name = "demo"
    cfg.seed = args.seed
    cfg.save(Path(cfg.outdir) / "config.json")
    summary = Atlas(cfg).run()
    for finding in summary.get("findings", []):
        print(f"- {finding}")
    print(f"report: {Path(cfg.outdir) / 'report.md'}")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    rules = _parse_rules(args.rules)
    if rules == "all":
        rules = list(range(256))
    table, _ = rule_feature_table(
        rules,
        width=args.width,
        steps=args.steps,
        samples=args.samples,
        rng=np.random.default_rng(args.seed),
    )
    df = pd.DataFrame({k: v for k, v in table.items()})
    columns = [
        "rule",
        "regime_proxy",
        "known_class",
        "lambda",
        "sensitivity",
        "anf_degree",
        "nonlinearity",
        "damage_rate",
        "damage_final",
        "compressibility",
        "late_activity",
    ]
    print(df[columns].to_string(index=False))
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)
        print(f"wrote {args.csv}")
    return 0


def _cmd_lifelike(args: argparse.Namespace) -> int:
    from .lifelike_demo import run_lifelike_demo

    return run_lifelike_demo(
        outdir=args.outdir,
        size=args.size,
        steps=args.steps,
        samples=args.samples,
        rules=[r.strip() for r in args.rules.split(",") if r.strip()],
        density=args.density,
        seed=args.seed,
        surrogate=args.surrogate,
    )


def _cmd_flock(args: argparse.Namespace) -> int:
    from .flocking import run

    cfg = Study(**{key: getattr(args, key) for key in Study.__annotations__})
    print(run(cfg, Path(args.outdir)))
    return 0


def _cmd_dispatch(args: argparse.Namespace) -> int:
    from .dispatch import dispatch

    print(dispatch(Path(args.study), Path(args.outdir), args.cases, args.budget,
                   args.seed, args.audit, args.input, args.repeat))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="surrogate-abm",
        description="Predictability-aware dynamic surrogates for automata and ABMs",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    atlas = sub.add_parser("atlas", help="run a predictability-atlas experiment")
    atlas.add_argument("--config", help="JSON configuration file")
    atlas.add_argument("--quick", action="store_true", help="small default run")
    atlas.add_argument("--full", action="store_true", help="larger default run")
    atlas.add_argument("--outdir")
    atlas.add_argument("--rules", help="comma-separated ECA rules or 'all'")
    atlas.add_argument("--contexts", help="comma-separated neighbourhood radii")
    atlas.add_argument("--width", type=int)
    atlas.add_argument("--steps", type=int)
    atlas.add_argument("--epochs", type=int)
    atlas.add_argument("--budget", type=int)
    atlas.add_argument("--seed", type=int)
    atlas.set_defaults(func=_cmd_atlas)

    demo = sub.add_parser("demo", help="end-to-end demo atlas")
    demo.add_argument("--outdir", default="runs/demo")
    demo.add_argument("--fast", action="store_true", help="64 rules, smaller grids")
    demo.add_argument("--seed", type=int, default=0)
    demo.set_defaults(func=_cmd_demo)

    features = sub.add_parser("features", help="inspect rule-complexity features")
    features.add_argument("--rules", default="30,90,110,184")
    features.add_argument("--width", type=int, default=128)
    features.add_argument("--steps", type=int, default=120)
    features.add_argument("--samples", type=int, default=16)
    features.add_argument("--seed", type=int, default=0)
    features.add_argument("--csv", help="optional CSV output path")
    features.set_defaults(func=_cmd_features)

    life = sub.add_parser("lifelike", help="exact 2-D Life-like automata demo")
    life.add_argument(
        "--rules",
        default="life,highlife,seeds,daynight,maze",
        help="comma-separated names or B/S specifications",
    )
    life.add_argument("--size", type=int, default=48)
    life.add_argument("--steps", type=int, default=80)
    life.add_argument("--samples", type=int, default=6)
    life.add_argument("--density", type=float, default=0.3)
    life.add_argument("--outdir", default="runs/lifelike")
    life.add_argument("--seed", type=int, default=0)
    life.add_argument(
        "--surrogate",
        action="store_true",
        help="also train a small 2-D convolutional surrogate",
    )
    life.set_defaults(func=_cmd_lifelike)

    flock = sub.add_parser("flock", help="benchmark adaptive sampling on a flocking ABM")
    for key, default in vars(Study()).items():
        flock.add_argument("--" + key.replace("_", "-"), type=type(default),
                           default=default, help=f"default {default}")
    flock.add_argument("--outdir", default="runs/flock")
    flock.set_defaults(func=_cmd_flock)

    route = sub.add_parser("dispatch", help="allocate exact flock simulations to high-risk cases")
    route.add_argument("--study", default="runs/flock-study")
    route.add_argument("--outdir", default="runs/dispatch")
    route.add_argument("--cases", type=int, default=100, help="generated scenarios per repeat")
    route.add_argument("--budget", type=int, default=20, help="exact paths per batch")
    route.add_argument("--seed", type=int, default=2026)
    route.add_argument("--input", type=Path, help="scenario CSV instead of generated cases")
    route.add_argument("--repeat", type=int, default=0, help="source model for a single batch")
    route.add_argument("--audit", action="store_true",
                       help="simulate every case to evaluate routing across all study repeats")
    route.set_defaults(func=_cmd_dispatch)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
