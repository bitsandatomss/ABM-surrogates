import numpy as np

from surrogate_abm.ca.lifelike import evolve, neighbour_count, rule_from_string, step
from surrogate_abm.ca.metrics import macro_series_2d
from surrogate_abm.lifelike_surrogate import encode_rule, extract_patches


def test_rule_parser():
    assert rule_from_string("B3/S23") == ((3,), (2, 3))
    assert rule_from_string("b36/s23") == ((3, 6), (2, 3))


def test_blinker_oscillates():
    grid = np.zeros((5, 5), dtype=np.uint8)
    grid[2, 1:4] = 1
    nxt = step(grid, "B3/S23")
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:4, 2] = 1
    np.testing.assert_array_equal(nxt, expected)
    np.testing.assert_array_equal(step(nxt, "B3/S23"), grid)


def test_neighbour_count_periodic():
    grid = np.zeros((3, 3), dtype=np.uint8)
    grid[0, 0] = 1
    count = neighbour_count(grid, boundary="periodic")
    assert count[2, 2] == 1
    assert count[0, 1] == 1


def test_lifelike_macro_shapes():
    rng = np.random.default_rng(0)
    grids = (rng.random((2, 8, 8)) < 0.3).astype(np.uint8)
    traj = evolve(grids, "B3/S23", 5)
    macro = macro_series_2d(traj, block_size=2, components_every=1)
    assert macro["density"].shape == (6, 2)
    assert macro["components"].shape == (6, 2)


def test_encode_and_patches():
    vec = encode_rule("B3/S23")
    assert vec.shape == (18,)
    assert vec[3] == 1.0
    assert vec[9 + 2] == 1.0
    np.testing.assert_array_equal(encode_rule("life"), vec)
    seeds = encode_rule("seeds")
    assert seeds[2] == 1.0
    assert seeds[9:].sum() == 0.0
    grids = np.zeros((2, 4, 4), dtype=np.uint8)
    patches = extract_patches(grids)
    assert patches.shape == (2 * 4 * 4, 9)
