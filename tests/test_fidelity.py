import numpy as np

from surrogate_abm.ca.elementary import evolve
from surrogate_abm.fidelity import (
    run_adaptive_fidelity,
    run_budgeted_fidelity,
    sweep_budgeted_fidelity,
    sweep_fidelity,
)
from surrogate_abm.models.table import RuleTable, exact_rule_table


def test_always_exact_and_never_exact():
    rng = np.random.default_rng(0)
    init = (rng.random((3, 24)) < 0.5).astype(np.uint8)
    rules = np.array([30, 90, 110])
    table = exact_rule_table(rules)
    truth = evolve(init, rules, 15)

    exact = run_adaptive_fidelity(
        table, init, rules, 15, threshold=-1.0, exact_trajectory=truth
    )
    assert exact.summary()["exact_fraction"] == 1.0
    np.testing.assert_allclose(exact.accuracy, 1.0)

    surrogate = run_adaptive_fidelity(
        table, init, rules, 15, threshold=float("inf"), exact_trajectory=truth
    )
    assert surrogate.summary()["exact_fraction"] == 0.0
    np.testing.assert_allclose(surrogate.accuracy, 1.0)


def test_sweep_produces_pareto_rows():
    rng = np.random.default_rng(1)
    init = (rng.random((2, 24)) < 0.5).astype(np.uint8)
    rules = np.array([30, 90])
    table = exact_rule_table(rules)
    rows = sweep_fidelity(table, init, rules, 10, [-1.0, 0.0, 0.1, float("inf")])
    assert len(rows) == 4
    exact_fractions = [row["exact_fraction"] for row in rows]
    assert max(exact_fractions) == 1.0
    assert min(exact_fractions) == 0.0
    for row in rows:
        assert 0.0 <= row["mean_accuracy"] <= 1.0


def test_budgeted_fidelity_spends_a_fixed_fraction():
    rng = np.random.default_rng(2)
    init = (rng.random((4, 16)) < 0.5).astype(np.uint8)
    rules = np.array([30, 90, 30, 90])
    # A deliberately uninformative surrogate makes the accuracy gain visible.
    bad = RuleTable(
        probs=np.full((2, 8), 0.5, dtype=np.float32),
        rules=np.array([30, 90]),
        radius=1,
    )
    truth = evolve(init, rules, 8)

    none = run_budgeted_fidelity(
        bad, init, rules, 8, budget=0.0, exact_trajectory=truth
    )
    half = run_budgeted_fidelity(
        bad, init, rules, 8, budget=0.5, exact_trajectory=truth
    )
    full = run_budgeted_fidelity(
        bad, init, rules, 8, budget=1.0, exact_trajectory=truth
    )

    assert none.summary()["exact_fraction"] == 0.0
    assert half.summary()["exact_fraction"] == 0.5
    assert full.summary()["exact_fraction"] == 1.0
    np.testing.assert_allclose(full.accuracy, 1.0)
    assert (
        none.accuracy[1:].mean()
        < half.accuracy[1:].mean()
        < full.accuracy[1:].mean()
    )


def test_budgeted_sweep_reports_strategy_and_fraction():
    rng = np.random.default_rng(3)
    init = (rng.random((4, 16)) < 0.5).astype(np.uint8)
    rules = np.array([30, 90, 30, 90])
    table = exact_rule_table(np.array([30, 90]))
    rows = sweep_budgeted_fidelity(
        table, init, rules, 6, [0.0, 0.5, 1.0], selector="random", seed=7
    )
    assert len(rows) == 3
    assert [row["exact_fraction"] for row in rows] == [0.0, 0.5, 1.0]
    assert all(row["policy"] == "budget" for row in rows)
    assert all(row["strategy"] == "budget_random" for row in rows)
