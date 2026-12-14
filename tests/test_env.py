import numpy as np

from src.env import Environment


def make_env():
    occ = np.zeros((5, 5), dtype=bool)
    occ[1:4, 2] = True
    return Environment.from_occupancy(occ, cell=10.0, border=False)


def test_sdf_sign():
    env = make_env()
    assert env.sdf[0, 0] > 0        # free space
    assert env.sdf[2, 2] < 0        # inside a wall


def test_blocked_zero_matches_occupancy():
    env = make_env()
    assert np.array_equal(env.blocked(0.0), env.occupancy)


def test_inflation_is_monotonic():
    env = make_env()
    a = env.blocked(5.0)
    b = env.blocked(15.0)
    assert a.sum() <= b.sum()
    assert np.array_equal(a, env.blocked(5.0))   # cached view is stable


def test_coordinate_roundtrip():
    env = make_env()
    for rc in [(0, 0), (2, 1), (4, 4)]:
        row, col = rc
        point = env.cell_center_world(row, col)
        assert env.world_to_cell(point) == rc
        assert env.distance_at(point) == np.float32(env.sdf[row, col])


def test_bounds_and_spawn():
    env = make_env()
    assert env.bounds == (0.0, 50.0, 0.0, 50.0)
    spawn = env.free_spawn()
    row, col = env.world_to_cell(spawn)
    assert not env.occupancy[row, col]


def test_from_image_and_from_walls():
    env = Environment.from_image("map.png", cell=100.0)
    assert env.shape == (5, 5)
    assert len(env.walls) > 0

    from_walls = Environment.from_walls(env.walls, env.bounds, cell=100.0)
    assert np.array_equal(from_walls.blocked(0.0), env.occupancy)
