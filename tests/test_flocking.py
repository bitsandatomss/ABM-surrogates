import json

import numpy as np
import pandas as pd
import pytest

from surrogate_abm.flocking import Study, advance, conformal_radius, run, simulate


def test_periodic_neighbors_synchronous_motion_and_self():
    pos = np.array([[3.9, 0], [.1, 0], [2, 2]])
    angles = np.array([0, np.pi / 2, -np.pi / 2])
    moved, heading = advance(pos, angles, 4, .2, np.zeros(3))
    np.testing.assert_allclose(heading, [np.pi / 4, np.pi / 4, -np.pi / 2])
    np.testing.assert_allclose(moved, [[.1, 0], [.1, .2], [2, 1.8]])


def test_intervention_only_changes_future():
    cfg = Study(steps=7)
    a = simulate([1, .1, 2, 0], 12, cfg)
    b = simulate([1, .1, 2, 5], 12, cfg)
    np.testing.assert_array_equal(a[:4], b[:4])
    assert not np.allclose(a[4:], b[4:])
    assert np.all((a >= 0) & (a <= 1))


def test_whole_path_rank_and_small_sample_fallback():
    y = np.array([[0, .6], [.1, 0], [0, .4]])
    assert conformal_radius(y, 0, .5) == .4
    assert conformal_radius(y, 0, .75) == .6
    assert conformal_radius(y, 0, .9) == 1


@pytest.mark.parametrize("kwargs", [dict(coverage=1), dict(pool=25), dict(steps=1)])
def test_invalid_study(kwargs):
    with pytest.raises(ValueError):
        Study(**kwargs)


def test_paired_budget_and_replay(tmp_path):
    cfg = Study(repeats=1, agents=10, steps=6, pool=15, initial=4, rounds=2,
                batch=3, calibration=9, test=4, trees=5)
    assert run(cfg, tmp_path).exists()
    q = pd.read_csv(tmp_path / "queries.csv")
    assert q.groupby("policy").id.nunique().tolist() == [10, 10]
    assert (q.id < cfg.pool).all()
    assert q.id.tolist()[:4] == q.id.tolist()[10:14]
    design = pd.read_csv(tmp_path / "design-0.csv", index_col="id")
    expected = q.id.nunique() + cfg.calibration + 2 * cfg.test
    assert len(design) == json.loads((tmp_path / "summary.json").read_text())["exact_calls"] == expected
    assert (design[design.split == "shift"].noise_after > 4).all()
    with np.load(tmp_path / "paths-0.npz") as paths:
        i = paths["ids"][0]
        replay = simulate(design.loc[i].iloc[:4].astype(float), int(design.at[i, "seed"]), cfg)
        np.testing.assert_allclose(paths["exact"][0], replay)
        assert set(paths["eval_ids"]).isdisjoint(q.id)
        assert paths["active"].shape == (17, 6)
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    first = metrics[(metrics.budget == 4) & (metrics.split == "iid")].set_index("method")
    assert first.at["random", "mae"] == first.at["active", "mae"]
