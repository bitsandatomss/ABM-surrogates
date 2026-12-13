from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Training hyper-parameters for the learned local rule surrogate."""

    hidden: int = 64
    layers: int = 2
    dropout: float = 0.1
    epochs: int = 20
    batch_size: int = 4096
    lr: float = 3e-3
    weight_decay: float = 0.0
    sample_budget: int = 120_000


@dataclass
class AtlasConfig:
    """Configuration for one predictability-atlas run.

    ``contexts`` is the central experimental variable.  A context of radius 1
    gives the surrogate the full elementary-CA neighbourhood (three cells) and
    therefore enough information to identify the rule.  Radius 0 gives only the
    centre cell: this is a deliberately partial-observation regime in which the
    surrogate must learn a marginal transition law.  Comparing the two is the
    cheapest way to separate *rule learnability* from *state predictability*.
    """

    name: str = "quick"
    rules: str | list[int] = "all"
    width: int = 64
    steps: int = 100
    boundary: str = "periodic"
    init_density: float = 0.5
    train_ics: int = 16
    val_ics: int = 6
    test_ics: int = 5
    holdout_fraction: float = 0.25
    seed: int = 0
    outdir: str = "runs/quick"
    contexts: list[int] = field(default_factory=lambda: [1, 0])
    model: ModelConfig = field(default_factory=ModelConfig)

    # Macro / effective-dynamics surrogate.
    macro_history: int = 6
    macro_alpha: float = 1.0
    macro_tol: float = 0.12
    macro_density_tol: float = 0.05

    # Adaptive-fidelity experiment.
    fidelity_rules: list[int] = field(
        default_factory=lambda: [30, 54, 90, 110, 150, 184, 22, 250]
    )
    fidelity_thresholds: list[float] = field(
        default_factory=lambda: [
            0.0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.40, 0.70, 0.90, 0.95, 0.99
        ]
    )
    fidelity_budgets: list[float] = field(
        default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )
    fidelity_budget_selectors: list[str] = field(
        default_factory=lambda: ["uncertainty", "random"]
    )
    fidelity_budget_mode: str = "epistemic"
    fidelity_mc_samples: int = 32
    fidelity_ics: int = 10
    fidelity_context: int = 0

    # Rule-complexity / damage-spreading experiment.
    damage_width: int = 128
    damage_steps: int = 120
    damage_samples: int = 16

    make_plots: bool = True
    save_trajectories: bool = False

    def resolved_rules(self) -> list[int]:
        if self.rules == "all":
            return list(range(256))
        return sorted({int(r) for r in self.rules})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AtlasConfig":
        payload = dict(data)
        model_payload = payload.pop("model", {})
        cfg = cls(**payload)
        if model_payload:
            cfg.model = ModelConfig(**model_payload)
        return cfg

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def quick_config(outdir: str = "runs/quick") -> AtlasConfig:
    return AtlasConfig(name="quick", outdir=outdir)


def full_config(outdir: str = "runs/full") -> AtlasConfig:
    return AtlasConfig(
        name="full",
        outdir=outdir,
        width=128,
        steps=160,
        train_ics=32,
        val_ics=8,
        test_ics=10,
        damage_width=192,
        damage_steps=160,
        damage_samples=24,
        model=ModelConfig(
            hidden=96,
            layers=2,
            dropout=0.1,
            epochs=40,
            batch_size=8192,
            lr=2e-3,
            sample_budget=400_000,
        ),
        fidelity_ics=12,
    )


def load_config(path: str | Path | None = None, quick: bool = False) -> AtlasConfig:
    if path is None:
        return quick_config() if quick else AtlasConfig()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return AtlasConfig.from_dict(raw)
