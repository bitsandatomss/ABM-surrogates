"""Observables, complexity features and damage-spreading analysis.

The metrics deliberately separate three levels:

* microscopic state agreement (cell-by-cell accuracy),
* macroscopic observables (density, activity, block entropy, domain walls),
* rule-level structure (Boolean-function complexity and damage spreading).

A surrogate can fail at the first level while remaining useful at the second.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np

from .elementary import evolve, random_states


# ---------------------------------------------------------------------------
# Basic observables
# ---------------------------------------------------------------------------


def _batch_1d(traj: np.ndarray) -> tuple[np.ndarray, bool]:
    traj = np.asarray(traj, dtype=np.uint8)
    single = traj.ndim == 2
    if single:
        traj = traj[:, None, :]
    if traj.ndim != 3:
        raise ValueError("trajectory must have shape (time, width) or (time, batch, width)")
    return traj, single


def _batch_2d(traj: np.ndarray) -> tuple[np.ndarray, bool]:
    traj = np.asarray(traj, dtype=np.uint8)
    single = traj.ndim == 3
    if single:
        traj = traj[:, None, :, :]
    if traj.ndim != 4:
        raise ValueError(
            "trajectory must have shape (time, height, width) or (time, batch, height, width)"
        )
    return traj, single


def block_entropy_1d(traj: np.ndarray, block_size: int = 4) -> np.ndarray:
    """Normalised Shannon entropy of non-overlapping 1-D blocks."""

    traj, single = _batch_1d(traj)
    steps, batch, width = traj.shape
    block_size = int(block_size)
    n_blocks = width // block_size
    if n_blocks < 1:
        out = np.zeros((steps, batch), dtype=np.float64)
        return out[:, 0] if single else out

    trimmed = traj[:, :, : n_blocks * block_size].reshape(
        steps, batch, n_blocks, block_size
    )
    patterns = np.zeros((steps, batch, n_blocks), dtype=np.uint16)
    for i in range(block_size):
        patterns = (patterns << 1) | trimmed[:, :, :, i].astype(np.uint16)

    n_patterns = 1 << block_size
    probs = np.zeros((steps, batch, n_patterns), dtype=np.float64)
    for p in range(n_patterns):
        probs[:, :, p] = (patterns == p).mean(axis=-1)
    entropy = -np.sum(
        np.where(probs > 0, probs * np.log2(np.maximum(probs, 1e-12)), 0.0),
        axis=-1,
    )
    # With fewer blocks than patterns, the attainable maximum is lower.
    entropy /= np.log2(min(n_patterns, max(n_blocks, 2)))
    return entropy[:, 0] if single else entropy


def compressibility_1d(states: np.ndarray) -> np.ndarray:
    """Compressed size / raw size for each row of a 1-D state batch."""

    states, single = _batch_1d(states)
    steps, batch, width = states.shape
    packed = np.packbits(states, axis=-1)
    raw = packed.shape[-1]
    out = np.zeros((steps, batch), dtype=np.float64)
    if raw == 0:
        return out[:, 0] if single else out
    for t in range(steps):
        for b in range(batch):
            out[t, b] = len(zlib.compress(packed[t, b].tobytes(), 6)) / raw
    return out[:, 0] if single else out


def spacetime_compressibility_1d(traj: np.ndarray) -> np.ndarray | float:
    """Compressibility of a whole spacetime diagram.

    Lower values indicate more repetition and structure.  This is a crude but
    implementation-independent proxy for effective complexity, not a formal
    complexity measure.
    """

    traj, single = _batch_1d(traj)
    steps, batch, width = traj.shape
    packed = np.packbits(traj, axis=-1)  # (T, B, bytes)
    raw = max(steps * packed.shape[-1], 1)
    out = np.zeros(batch, dtype=np.float64)
    for b in range(batch):
        out[b] = len(zlib.compress(packed[:, b, :].tobytes(), 9)) / raw
    return float(out[0]) if single else out


def macro_series_1d(
    traj: np.ndarray,
    block_size: int = 4,
    compress_every: int = 0,
) -> dict[str, np.ndarray]:
    """Compute cheap macroscopic observables for a 1-D trajectory."""

    traj, single = _batch_1d(traj)
    steps, batch, width = traj.shape
    density = traj.mean(axis=-1, dtype=np.float64)
    activity = np.zeros_like(density)
    if steps > 1:
        activity[1:] = np.abs(
            traj[1:].astype(np.int16) - traj[:-1].astype(np.int16)
        ).mean(axis=-1)
    entropy = block_entropy_1d(traj, block_size=block_size)

    diff = np.abs(
        traj.astype(np.int16) - np.roll(traj, 1, axis=-1).astype(np.int16)
    )
    domain_walls = diff.mean(axis=-1)

    out = {
        "density": density,
        "activity": activity,
        "block_entropy": entropy,
        "domain_walls": domain_walls,
    }
    if compress_every and compress_every > 0:
        comp = np.zeros_like(density)
        last = np.zeros(batch, dtype=np.float64)
        for t in range(steps):
            if t % compress_every == 0 or t == steps - 1:
                last = compressibility_1d(traj[t])
            comp[t] = last
        out["compressibility"] = comp
    if single:
        return {k: v[:, 0] for k, v in out.items()}
    return out


def macro_series_2d(
    traj: np.ndarray,
    block_size: int = 2,
    components_every: int = 0,
) -> dict[str, np.ndarray]:
    """Macroscopic observables for a 2-D binary trajectory."""

    from scipy import ndimage

    traj, single = _batch_2d(traj)
    steps, batch, height, width = traj.shape
    density = traj.mean(axis=(-2, -1), dtype=np.float64)
    activity = np.zeros_like(density)
    if steps > 1:
        activity[1:] = np.abs(
            traj[1:].astype(np.int16) - traj[:-1].astype(np.int16)
        ).mean(axis=(-2, -1))

    bh = height // block_size
    bw = width // block_size
    if bh >= 1 and bw >= 1:
        blocks = traj[:, :, : bh * block_size, : bw * block_size].reshape(
            steps, batch, bh, block_size, bw, block_size
        )
        block_density = blocks.mean(axis=(3, 5))
        # Entropy of coarse block-density values (quantised to 10 bins).
        bins = np.clip((block_density * 10).astype(np.int16), 0, 9)
        counts = np.zeros((steps, batch, 10), dtype=np.float64)
        for k in range(10):
            counts[:, :, k] = (bins == k).mean(axis=(-2, -1))
        probs = counts
        entropy = -np.sum(
            np.where(probs > 0, probs * np.log2(np.maximum(probs, 1e-12)), 0.0),
            axis=-1,
        ) / np.log2(10)
    else:
        entropy = np.zeros_like(density)

    out = {
        "density": density,
        "activity": activity,
        "block_entropy": entropy,
    }

    if components_every and components_every > 0:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        comps = np.zeros_like(density)
        last = np.zeros(batch, dtype=np.float64)
        for t in range(steps):
            if t % components_every == 0 or t == steps - 1:
                for b in range(batch):
                    _, n = ndimage.label(traj[t, b], structure=structure)
                    last[b] = float(n)
            comps[t] = last
        out["components"] = comps / max(height * width, 1)

    if single:
        return {k: v[:, 0] for k, v in out.items()}
    return out


# ---------------------------------------------------------------------------
# Damage spreading / finite-size Lyapunov proxy
# ---------------------------------------------------------------------------


def damage_curve_batch(
    rules: Sequence[int] | np.ndarray,
    width: int = 128,
    steps: int = 120,
    samples: int = 16,
    density: float = 0.5,
    boundary: str = "periodic",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Average Hamming damage between a trajectory and a one-cell mutant.

    Returns an array of shape ``(steps + 1, n_rules)``.  The early exponential
    slope is a finite-size proxy for the largest Lyapunov exponent.
    """

    rng = np.random.default_rng() if rng is None else rng
    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    n_rules = rules.size
    n = n_rules * int(samples)
    states = random_states(n, width, density=density, rng=rng)
    rule_ids = np.repeat(rules, int(samples))

    mutant = states.copy()
    positions = rng.integers(0, width, size=n)
    mutant[np.arange(n), positions] ^= 1

    original = evolve(states, rule_ids, steps, boundary=boundary)
    perturbed = evolve(mutant, rule_ids, steps, boundary=boundary)
    diff = (original != perturbed).mean(axis=-1)  # (T+1, n)
    return diff.reshape(steps + 1, n_rules, int(samples)).mean(axis=-1)


def damage_summary(curve: np.ndarray, width: int = 128) -> dict[str, float]:
    """Summarise a damage curve into growth rate, final extent and onset time."""

    d = np.asarray(curve, dtype=np.float64).reshape(-1)
    steps = d.size - 1
    final = float(d[-max(1, steps // 10) :].mean()) if d.size else 0.0
    if d.size < 3:
        return {
            "damage_rate": 0.0,
            "damage_final": final,
            "damage_saturation": float(steps),
        }

    t = np.arange(1, d.size)
    values = d[1:]
    mask = (values > 1.5 / max(width, 1)) & (values < 0.3)
    if mask.sum() >= 4:
        slope = float(np.polyfit(t[mask], np.log(values[mask]), 1)[0])
    else:
        slope = 0.0
    slope = max(0.0, slope)

    threshold = 0.25
    above = np.flatnonzero(d >= threshold)
    saturation = float(above[0]) if above.size else float(steps)
    return {
        "damage_rate": slope,
        "damage_final": final,
        "damage_saturation": saturation,
    }


# ---------------------------------------------------------------------------
# Boolean-function / rule complexity features
# ---------------------------------------------------------------------------


def _parity(x: int) -> int:
    return bin(int(x)).count("1") & 1


def mobius_transform(truth_table: np.ndarray) -> np.ndarray:
    """Algebraic normal form of a Boolean function on three variables."""

    f = np.asarray(truth_table, dtype=np.uint8).copy()
    for i in range(3):
        for m in range(8):
            if m & (1 << i):
                f[m] ^= f[m ^ (1 << i)]
    return f


def boolean_features(truth_table: np.ndarray) -> dict[str, float]:
    tt = np.asarray(truth_table, dtype=np.uint8).reshape(8)
    anf = mobius_transform(tt)
    degree = max((bin(int(m)).count("1") for m in range(8) if anf[m]), default=0)
    terms = int(anf.sum())

    sensitivity = 0.0
    influence = np.zeros(3, dtype=np.float64)
    for idx in range(8):
        for bit in range(3):
            changed = int(tt[idx] != tt[idx ^ (1 << bit)])
            sensitivity += changed
            influence[bit] += changed
    sensitivity /= 24.0
    influence /= 8.0

    distances = []
    for a in range(8):
        for c in range(2):
            affine = np.array([_parity(idx & a) ^ c for idx in range(8)])
            distances.append(int(np.sum(affine != tt)))
    nonlinearity = float(min(distances))

    p = float(tt.mean())
    if 0.0 < p < 1.0:
        output_entropy = float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))
    else:
        output_entropy = 0.0

    return {
        "lambda": p,
        "output_entropy": output_entropy,
        "sensitivity": float(sensitivity),
        "influence_left": float(influence[2]),
        "influence_centre": float(influence[1]),
        "influence_right": float(influence[0]),
        "anf_degree": float(degree),
        "anf_terms": float(terms),
        "nonlinearity": nonlinearity,
        "quiescent": float(int(tt[0] == 0)),
        "n_outputs": float(len(np.unique(tt))),
    }


KNOWN_WOLFRAM_CLASS: dict[int, int] = {
    0: 1,
    18: 3,
    22: 3,
    30: 3,
    54: 4,
    90: 2,
    110: 4,
    150: 3,
    184: 2,
    250: 3,
    255: 1,
}


def _regime_proxy(
    damage_final: float,
    damage_rate: float,
    compressibility: float,
    late_activity: float,
) -> str:
    if damage_final < 0.005 and late_activity < 0.005:
        return "frozen"
    if compressibility < 0.10:
        return "ordered"
    if damage_rate > 0.06:
        return "chaotic"
    if compressibility > 0.30:
        return "complex"
    return "mixed"


def rule_features(
    rule: int,
    tt: np.ndarray,
    damage: dict[str, float],
    compressibility: float,
    late_activity: float,
) -> dict[str, float | str]:
    features = boolean_features(tt)
    features.update(damage)
    features["compressibility"] = float(compressibility)
    features["late_activity"] = float(late_activity)
    features["rule"] = int(rule)
    features["known_class"] = float(KNOWN_WOLFRAM_CLASS.get(int(rule), 0))
    features["regime_proxy"] = _regime_proxy(
        damage_final=float(features["damage_final"]),
        damage_rate=float(features["damage_rate"]),
        compressibility=float(compressibility),
        late_activity=float(late_activity),
    )
    return features


def rule_feature_table(
    rules: Sequence[int] | np.ndarray,
    width: int = 128,
    steps: int = 120,
    samples: int = 16,
    density: float = 0.5,
    boundary: str = "periodic",
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute rule-level features and the underlying damage curves.

    Returns ``(features, curves)`` where ``features`` maps names to arrays of
    length ``len(rules)`` and ``curves`` has shape ``(steps + 1, len(rules))``.
    """

    from .elementary import rule_tables

    rng = np.random.default_rng(0) if rng is None else rng
    rules = np.asarray(rules, dtype=np.int64).reshape(-1)
    n_rules = rules.size
    curves = damage_curve_batch(
        rules,
        width=width,
        steps=steps,
        samples=samples,
        density=density,
        boundary=boundary,
        rng=rng,
    )

    compress_traj = evolve(
        random_states(n_rules, width, density=density, rng=rng),
        rules,
        steps,
        boundary=boundary,
    )  # (T+1, R, W)
    comp = spacetime_compressibility_1d(compress_traj)
    tail = max(1, steps // 10)
    late = compress_traj[-tail:].astype(np.int16)
    previous = compress_traj[-tail - 1 : -1].astype(np.int16)
    late_activity = np.abs(late - previous).mean(axis=(0, 2))

    table = rule_tables(rules)
    rows: list[dict[str, float | str]] = []
    for i, rule in enumerate(rules):
        damage = damage_summary(curves[:, i], width=width)
        rows.append(
            rule_features(
                int(rule),
                table[i],
                damage,
                float(comp[i]),
                float(late_activity[i]),
            )
        )

    feature_names = [k for k in rows[0] if k != "regime_proxy"]
    out: dict[str, np.ndarray] = {}
    for name in feature_names:
        out[name] = np.asarray([row[name] for row in rows], dtype=np.float64)
    out["regime_proxy"] = np.asarray([row["regime_proxy"] for row in rows], dtype=object)
    return out, curves
