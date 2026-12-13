"""Local learned transition models.

Because an elementary CA transition depends on a small neighbourhood, a learned
local model collapses to a *rule table*: a probability for every
(rule, neighbourhood) pair.  This is important.  It makes surrogate rollout as
cheap as exact rollout on this testbed, so any claimed advantage of a surrogate
must come from reduced observation cost, coarse-graining, or exploration -- not
from a fantasy that a neural forward pass is cheaper than an eight-entry lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import ModelConfig
from ..data import TransitionDataset


@dataclass
class FitHistory:
    train_loss: list[float]
    val_loss: list[float]
    best_val: float
    best_epoch: int


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _BaseScorer(nn.Module):
    n_patterns: int

    def forward(self, nb_idx: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def input_dim(self) -> int:
        return self.n_patterns + 8


class BilinearScorer(_BaseScorer):
    """A bilinear ``(neighbourhood, rule-bit)`` selector.

    ``logit = sum_j W[pattern, j] * truth_table[j] + b[pattern]``.

    The exact ECA transition is a special case (``W`` diagonal, ``b`` negative),
    so this model can in principle generalise perfectly to a rule it has never
    seen.  It is a strong inductive-bias baseline, not a generic neural net.
    """

    def __init__(self, n_patterns: int):
        super().__init__()
        self.n_patterns = int(n_patterns)
        self.weight = nn.Parameter(torch.zeros(self.n_patterns, 8))
        self.bias = nn.Parameter(torch.zeros(self.n_patterns))

    def forward(self, nb_idx: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
        selected = self.weight[nb_idx]  # (m, 8)
        return (selected * tt).sum(dim=-1) + self.bias[nb_idx]


class MLPScorer(_BaseScorer):
    """A small MLP over one-hot neighbourhood and the full rule truth table."""

    def __init__(
        self,
        n_patterns: int,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_patterns = int(n_patterns)
        dims = [self.input_dim] + [int(hidden)] * int(layers) + [1]
        blocks: list[nn.Module] = []
        for i in range(len(dims) - 2):
            blocks.append(nn.Linear(dims[i], dims[i + 1]))
            blocks.append(nn.GELU())
            if dropout > 0:
                blocks.append(nn.Dropout(float(dropout)))
        blocks.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*blocks)

    def forward(self, nb_idx: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
        onehot = nn.functional.one_hot(nb_idx, self.n_patterns).float()
        x = torch.cat([onehot, tt], dim=-1)
        return self.net(x).squeeze(-1)


def build_scorer(
    kind: str,
    n_patterns: int,
    cfg: ModelConfig,
) -> _BaseScorer:
    kind = kind.lower()
    if kind == "bilinear":
        return BilinearScorer(n_patterns)
    if kind == "mlp":
        return MLPScorer(
            n_patterns,
            hidden=cfg.hidden,
            layers=cfg.layers,
            dropout=cfg.dropout,
        )
    raise ValueError(f"unknown scorer kind: {kind!r}")


def _enable_dropout(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def fit_scorer(
    model: _BaseScorer,
    train: TransitionDataset,
    cfg: ModelConfig,
    val: TransitionDataset | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> FitHistory:
    """Train a scorer with Adam and BCE-with-logits."""

    _seed(seed)
    device = torch.device("cpu")
    model.to(device)

    x_nb = torch.as_tensor(train.nb_idx, dtype=torch.long, device=device)
    x_tt = torch.as_tensor(train.tt, dtype=torch.float32, device=device)
    y = torch.as_tensor(train.y, dtype=torch.float32, device=device)

    val_tensors = None
    if val is not None and len(val) > 0:
        val_tensors = (
            torch.as_tensor(val.nb_idx, dtype=torch.long, device=device),
            torch.as_tensor(val.tt, dtype=torch.float32, device=device),
            torch.as_tensor(val.y, dtype=torch.float32, device=device),
        )

    is_bilinear = isinstance(model, BilinearScorer)
    lr = float(cfg.lr) * (8.0 if is_bilinear else 1.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=float(cfg.weight_decay)
    )
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(train)
    batch_size = min(int(cfg.batch_size), n)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    best_epoch = 0

    history = FitHistory(
        train_loss=[], val_loss=[], best_val=float("inf"), best_epoch=0
    )

    for epoch in range(int(cfg.epochs)):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        count = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_nb[idx], x_tt[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * idx.numel()
            count += idx.numel()
        train_loss = total / max(count, 1)
        history.train_loss.append(train_loss)

        if val_tensors is not None:
            model.eval()
            with torch.no_grad():
                v_nb, v_tt, v_y = val_tensors
                val_loss = float(loss_fn(model(v_nb, v_tt), v_y))
            history.val_loss.append(val_loss)
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch + 1
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
        elif verbose:
            history.val_loss.append(float("nan"))

        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
            print(
                f"  epoch {epoch + 1:3d}/{cfg.epochs}  train={train_loss:.4f}"
                + (
                    f"  val={history.val_loss[-1]:.4f}"
                    if history.val_loss
                    else ""
                )
            )

    if val_tensors is not None:
        model.load_state_dict(best_state)
        history.best_val = best_val
        history.best_epoch = best_epoch
    else:
        history.best_val = history.train_loss[-1]
        history.best_epoch = int(cfg.epochs)
    model.eval()
    return history


def predict_rule_table(
    model: _BaseScorer,
    rules: np.ndarray | list[int],
    radius: int,
    mc_samples: int = 0,
    seed: int = 0,
) -> np.ndarray:
    """Evaluate a scorer on every (rule, neighbourhood) combination.

    Returns ``(n_rules, n_patterns)`` probabilities, or
    ``(mc_samples, n_rules, n_patterns)`` when ``mc_samples > 0`` (MC dropout).
    """

    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    n_patterns = 1 << (2 * int(radius) + 1)
    if model.n_patterns != n_patterns:
        raise ValueError(
            f"model expects {model.n_patterns} patterns, got radius {radius}"
        )
    from ..ca.elementary import rule_tables

    tt = torch.as_tensor(rule_tables(rules), dtype=torch.float32)
    nb = torch.arange(n_patterns, dtype=torch.long).repeat(rules.size)
    tt = tt.repeat_interleave(n_patterns, dim=0)

    model.eval()
    if mc_samples and mc_samples > 0:
        _seed(seed)
        _enable_dropout(model)
        samples = []
        with torch.no_grad():
            for _ in range(int(mc_samples)):
                probs = torch.sigmoid(model(nb, tt)).reshape(rules.size, n_patterns)
                samples.append(probs.cpu().numpy().astype(np.float32))
        model.eval()
        return np.stack(samples, axis=0)

    with torch.no_grad():
        probs = torch.sigmoid(model(nb, tt)).reshape(rules.size, n_patterns)
    model.eval()
    return probs.cpu().numpy().astype(np.float32)


def save_scorer(
    model: _BaseScorer,
    path: str | Path,
    kind: str,
    radius: int,
    metadata: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": kind,
            "radius": int(radius),
            "n_patterns": int(model.n_patterns),
            "state_dict": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_scorer(path: str | Path, cfg: ModelConfig | None = None) -> tuple[_BaseScorer, dict]:
    cfg = cfg or ModelConfig()
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    kind = payload["kind"]
    n_patterns = int(payload["n_patterns"])
    if kind == "bilinear":
        model: _BaseScorer = BilinearScorer(n_patterns)
    elif kind == "mlp":
        model = MLPScorer(
            n_patterns,
            hidden=cfg.hidden,
            layers=cfg.layers,
            dropout=cfg.dropout,
        )
    else:
        raise ValueError(f"unknown scorer kind: {kind!r}")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    metadata = {
        "kind": kind,
        "radius": int(payload["radius"]),
        **payload.get("metadata", {}),
    }
    return model, metadata
