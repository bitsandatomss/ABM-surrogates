import numpy as np

from surrogate_abm.ca.elementary import (
    evolve,
    neighborhood_index,
    rule_table,
    step,
)


def test_rule_table_known_values():
    np.testing.assert_array_equal(rule_table(30), [0, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(rule_table(110), [0, 1, 1, 1, 0, 1, 1, 0])
    np.testing.assert_array_equal(rule_table(0), np.zeros(8, dtype=np.uint8))
    np.testing.assert_array_equal(rule_table(255), np.ones(8, dtype=np.uint8))


def test_rule_90_is_xor_of_neighbours():
    rng = np.random.default_rng(0)
    state = (rng.random(64) < 0.5).astype(np.uint8)
    expected = np.roll(state, 1) ^ np.roll(state, -1)
    np.testing.assert_array_equal(step(state, 90), expected)


def test_neighbourhood_encoding_order():
    state = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.uint8)
    idx = neighborhood_index(state, radius=1)
    assert idx[3] == 2  # left=0, centre=1, right=0
    assert idx[2] == 1  # left=0, centre=0, right=1


def test_periodic_boundary_wraps():
    state = np.zeros(8, dtype=np.uint8)
    state[0] = 1
    nxt = step(state, 90)
    assert nxt[1] == 1
    assert nxt[7] == 1


def test_null_boundary_does_not_wrap():
    state = np.zeros(8, dtype=np.uint8)
    state[0] = 1
    nxt = step(state, 90, boundary="null")
    assert nxt[1] == 1
    assert nxt[7] == 0


def test_batch_matches_single():
    rng = np.random.default_rng(1)
    states = (rng.random((5, 32)) < 0.5).astype(np.uint8)
    rules = np.array([30, 90, 110, 184, 250])
    batched = evolve(states, rules, 10)
    assert batched.shape == (11, 5, 32)
    for i in range(5):
        single = evolve(states[i], int(rules[i]), 10)
        np.testing.assert_array_equal(batched[:, i, :], single)
