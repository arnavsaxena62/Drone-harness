import numpy as np
import pytest

from src.env import Environment


def make_env():
    occ = np.zeros((6, 6), dtype=bool)
    occ[2:4, 3] = True
    return Environment.from_occupancy(occ, cell=10.0, border=False)


def test_scale_world_geometry():
    env = make_env()
    scaled = env.scale(2.0)

    assert scaled.cell == 20.0
    assert np.allclose(scaled.bounds, (0.0, 120.0, 0.0, 120.0))
    assert np.allclose(scaled.walls, env.walls * 2.0)
    assert np.allclose(scaled.sdf, env.sdf * 2.0)
    assert np.array_equal(scaled.occupancy, env.occupancy)
    assert np.array_equal(scaled.blocked(0.0), env.blocked(0.0))
    assert env.cell == 10.0   # original unchanged


def test_scale_preserves_queries():
    env = make_env()
    scaled = env.scale(3.0)
    for point in ([5.0, 5.0], [35.0, 25.0], [55.0, 55.0]):
        p = np.asarray(point)
        assert np.isclose(scaled.distance_at(p * 3.0), env.distance_at(p) * 3.0)
        assert np.allclose(scaled.gradient_at(p * 3.0), env.gradient_at(p))


def test_scale_roundtrip():
    env = make_env()
    back = env.scale(2.0).scale(0.5)
    assert np.isclose(back.cell, env.cell)
    assert np.allclose(back.bounds, env.bounds)
    assert np.allclose(back.walls, env.walls)
    assert np.allclose(back.sdf, env.sdf)


def test_scale_pivot_keeps_centre():
    env = make_env()
    xmin, xmax, ymin, ymax = env.bounds
    centre = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    scaled = env.scale(2.0, pivot=centre)
    sxmin, sxmax, symin, symax = scaled.bounds
    assert np.allclose([(sxmin + sxmax) / 2, (symin + symax) / 2], centre)


def test_scale_rejects_bad_factor():
    env = make_env()
    with pytest.raises(ValueError):
        env.scale(0)
    with pytest.raises(ValueError):
        env.scale(-1)


def test_resample_preserves_extent():
    env = make_env()
    coarse = env.resample(cell=20.0)
    assert coarse.cell == 20.0
    assert np.allclose(coarse.bounds, env.bounds)


def test_resample_downsampling_is_conservative():
    env = make_env()
    coarse = env.resample(cell=20.0)
    for row, col in np.argwhere(env.occupancy):
        old_centre = env.cell_center_world(row, col)
        rc = coarse.world_to_cell(old_centre)
        assert coarse.occupancy[rc]


def test_resample_with_factor_upsamples():
    env = make_env()
    fine = env.resample(factor=0.5)
    assert fine.cell == 5.0
    assert fine.shape == (12, 12)
    assert np.allclose(fine.bounds, env.bounds)


def test_resample_argument_validation():
    env = make_env()
    with pytest.raises(ValueError):
        env.resample()
    with pytest.raises(ValueError):
        env.resample(cell=10.0, factor=2.0)
