from itertools import combinations

import json
import numpy as np
import pandas as pd
import pytest

from surrogate_abm import dispatch as routing
from surrogate_abm.flocking import Study, run


def test_exact_budget_stable_ties_and_no_extra_calls():
    calls = []

    def oracle(i):
        calls.append(i)
        return np.ones(2)

    pred = np.zeros((4, 2))
    for k in (0, 2, 4):
        calls.clear()
        result, order = routing.route(range(4), pred, np.array([1, 3, 3, 2]), k, oracle)
        assert calls == [1, 2, 3, 0][:k]
        assert result.sum() == 2 * k
        assert not pred.any()
    with pytest.raises(ValueError):
        routing.route(range(4), pred, np.ones(4), 5, oracle)


def test_uniform_expectation_and_hindsight_by_enumeration():
    loss = np.array([.4, .1, .2, .3])
    rows = routing.frontier(loss, np.arange(4), 0, np.array(["iid", "shift"] * 2), 2)
    for row in rows:
        k = row["calls"]
        values = [loss[list(ids)].sum() / 4 for ids in combinations(range(4), 4-k)]
        assert row["random"] == pytest.approx(np.mean(values))
        assert row["best"] == pytest.approx(min(values))
        assert row["routed"] >= row["best"] - 1e-12


def test_custom_inputs_preserve_large_seeds(tmp_path):
    source = tmp_path / "input.csv"
    header = "density,speed,noise_before,noise_after,seed\n"
    source.write_text(header + "1,.2,1,5,9223372036854775807\n")
    assert routing.scenarios(0, 0, 0, source).seed.iloc[0] == 2**63-1
    for bad in ("-1", "2.5", "9223372036854775808"):
        source.write_text(header + f"1,.2,1,5,{bad}\n")
        with pytest.raises(ValueError):
            routing.scenarios(0, 0, 0, source)


def test_deployment_matches_blind_audit(tmp_path, monkeypatch):
    cfg = Study(repeats=1, agents=9, steps=5, pool=12, initial=4, rounds=1,
                batch=2, calibration=10, test=3, trees=5)
    study = tmp_path / "study"
    run(cfg, study)
    original = routing.simulate
    calls = []

    def counted(x, seed, cfg):
        calls.append(seed)
        return original(x, seed, cfg)

    monkeypatch.setattr(routing, "simulate", counted)
    live, audit = tmp_path / "live", tmp_path / "audit"
    routing.dispatch(study, live, cases=10, budget=3)
    assert len(calls) == 3
    routing.dispatch(study, audit, cases=10, budget=3, audit=True)
    assert len(calls) == 13
    assert pd.read_csv(live / "batch-0.csv").exact.sum() == 3
    with np.load(live / "forecast-0.npz") as a, np.load(audit / "forecast-0.npz") as b:
        assert "truth" not in a
        np.testing.assert_array_equal(a["delivered"], b["delivered"])
        mae = np.abs(a["delivered"] - b["truth"]).mean()
        assert mae == pytest.approx(json.loads((audit / "summary.json").read_text())["routed_mae"])
