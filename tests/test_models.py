import numpy as np

from surrogate_abm.ca.elementary import evolve
from surrogate_abm.config import ModelConfig
from surrogate_abm.data import (
    make_macro_sequences,
    make_trajectory_set,
    make_transition_dataset,
)
from surrogate_abm.models.macro import MacroForecaster, macro_metrics
from surrogate_abm.models.scorer import build_scorer, fit_scorer
from surrogate_abm.models.table import exact_rule_table, table_from_scorer


def test_exact_table_rollout_matches_eca():
    rng = np.random.default_rng(0)
    init = (rng.random((4, 32)) < 0.5).astype(np.uint8)
    rules = np.array([30, 90, 110, 184])
    table = exact_rule_table(rules)
    predicted = table.rollout(init, rules, 20)
    truth = evolve(init, rules, 20)
    np.testing.assert_array_equal(predicted, truth)


def test_bilinear_learns_lookup_and_generalises():
    rng = np.random.default_rng(0)
    held_out = np.array([30, 90, 110, 184])
    train_rules = np.setdiff1d(np.arange(256), held_out)
    ts = make_trajectory_set(train_rules, 3, width=32, steps=12, rng=rng)
    ds = make_transition_dataset(ts, radius=1, budget=40_000, rng=rng)
    cfg = ModelConfig(hidden=32, epochs=40, batch_size=2048, lr=0.01)
    model = build_scorer("bilinear", 8, cfg)
    fit_scorer(model, ds, cfg, seed=0)
    table = table_from_scorer(model, held_out, radius=1)
    expected = exact_rule_table(held_out)
    np.testing.assert_array_equal(
        (table.probs > 0.5).astype(np.uint8), expected.probs.astype(np.uint8)
    )

    init = (rng.random((4, 32)) < 0.5).astype(np.uint8)
    rules = held_out
    np.testing.assert_array_equal(
        table.rollout(init, rules, 20), evolve(init, rules, 20)
    )


def test_mlp_learns_small_transition_set():
    rng = np.random.default_rng(1)
    ts = make_trajectory_set([30, 90], 4, width=24, steps=12, rng=rng)
    ds = make_transition_dataset(ts, radius=1, budget=10_000, rng=rng)
    cfg = ModelConfig(hidden=32, epochs=60, batch_size=1024, lr=5e-3, dropout=0.0)
    model = build_scorer("mlp", 8, cfg)
    fit_scorer(model, ds, cfg, seed=0)
    table = table_from_scorer(model, np.array([30, 90]), radius=1)
    expected = exact_rule_table(np.array([30, 90]))
    assert (np.round(table.probs) == expected.probs).mean() > 0.99


def test_macro_forecaster_rollout_shape_and_metrics():
    rng = np.random.default_rng(0)
    ts = make_trajectory_set([30, 90], 6, width=32, steps=30, rng=rng)
    macro = make_macro_sequences(ts)
    groups = ts.groups()
    model = MacroForecaster(history=4).fit(macro[groups[30]])
    pred = model.rollout(
        macro[groups[30][0], 0],
        steps=30,
        warmup_sequence=macro[groups[30][0], :5],
    )
    assert pred.shape == (31, 4)
    metrics = macro_metrics(pred, macro[groups[30][0]], warmup=4)
    assert "macro_horizon" in metrics
    assert metrics["macro_horizon"] >= 0
