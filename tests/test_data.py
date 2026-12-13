import numpy as np

from surrogate_abm.ca.elementary import rule_tables
from surrogate_abm.data import (
    make_macro_sequences,
    make_trajectory_set,
    make_transition_dataset,
    split_rules,
)


def test_trajectory_set_orientation():
    rng = np.random.default_rng(0)
    ts = make_trajectory_set([30, 90], 3, width=16, steps=7, rng=rng)
    assert ts.states.shape == (6, 8, 16)
    assert ts.rules.shape == (6,)
    assert set(ts.rules.tolist()) == {30, 90}


def test_transition_dataset_matches_exact_rule():
    rng = np.random.default_rng(0)
    ts = make_trajectory_set([30, 90, 110], 2, width=16, steps=5, rng=rng)
    ds = make_transition_dataset(ts, radius=1, budget=2000, rng=rng)
    expected = rule_tables(ds.rule)[np.arange(len(ds)), ds.nb_idx]
    np.testing.assert_array_equal(ds.y, expected)


def test_split_rules_disjoint_and_complete():
    rules = np.arange(32)
    train, holdout = split_rules(rules, holdout_fraction=0.25, seed=3)
    assert len(set(train) & set(holdout)) == 0
    assert set(train) | set(holdout) == set(rules.tolist())


def test_macro_sequences_shape():
    rng = np.random.default_rng(0)
    ts = make_trajectory_set([30], 2, width=16, steps=7, rng=rng)
    macro = make_macro_sequences(ts)
    assert macro.shape == (2, 8, 4)
    assert macro.dtype == np.float32
