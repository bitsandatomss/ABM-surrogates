import numpy as np

from surrogate_abm.ca.elementary import evolve
from surrogate_abm.ca.metrics import (
    block_entropy_1d,
    damage_curve_batch,
    damage_summary,
    macro_series_1d,
    rule_feature_table,
    spacetime_compressibility_1d,
)


def test_density_and_activity_shapes():
    traj = np.zeros((11, 3, 16), dtype=np.uint8)
    traj[:, :, :8] = 1
    macro = macro_series_1d(traj)
    assert macro["density"].shape == (11, 3)
    np.testing.assert_allclose(macro["density"], 0.5)
    np.testing.assert_allclose(macro["activity"][1:], 0.0)


def test_block_entropy_extremes():
    zeros = np.zeros((3, 1, 16), dtype=np.uint8)
    assert block_entropy_1d(zeros, block_size=4).max() == 0.0
    # Four distinct 4-bit blocks, each repeated equally.
    row = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1], dtype=np.uint8)
    varied = np.tile(row, (3, 1, 1))
    entropy = block_entropy_1d(varied, block_size=4)
    assert entropy.max() > 0.9


def test_damage_zero_for_rule_zero():
    curve = damage_curve_batch([0], width=32, steps=20, samples=4, rng=np.random.default_rng(0))
    # The initial one-cell perturbation is visible at t=0, then all cells die.
    assert curve[0, 0] > 0.0
    np.testing.assert_allclose(curve[1:], 0.0)
    summary = damage_summary(curve[:, 0], width=32)
    assert summary["damage_rate"] == 0.0
    assert summary["damage_final"] == 0.0


def test_compressibility_ordered_lower_than_chaotic():
    rng = np.random.default_rng(0)
    init = (rng.random(128) < 0.5).astype(np.uint8)
    ordered = evolve(init, 0, 40)[:, None, :]
    chaotic = evolve(init, 30, 40)[:, None, :]
    assert spacetime_compressibility_1d(ordered)[0] < spacetime_compressibility_1d(chaotic)[0]


def test_rule_feature_table_shapes():
    rules = np.array([0, 30, 90, 110])
    table, curves = rule_feature_table(
        rules,
        width=32,
        steps=20,
        samples=4,
        rng=np.random.default_rng(0),
    )
    assert curves.shape == (21, 4)
    for key in ("rule", "lambda", "damage_rate", "compressibility", "regime_proxy"):
        assert key in table
        assert len(table[key]) == 4
    assert table["regime_proxy"][0] == "frozen"
