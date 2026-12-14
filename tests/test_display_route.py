import numpy as np

from src.display_route import render_route
from src.env import Environment


def make_env():
    occ = np.zeros((6, 8), dtype=bool)
    occ[0, :] = True
    occ[-1, :] = True
    occ[:, 0] = True
    occ[:, -1] = True
    return Environment.from_occupancy(occ, cell=10.0)


def test_background_comes_from_occupancy():
    env = make_env()
    px_per_cell = 4
    canvas = render_route(np.zeros((0, 2)), env=env, px_per_cell=px_per_cell)

    assert canvas.shape == (6 * px_per_cell, 8 * px_per_cell, 3)

    wall_px = env.world_to_px(env.cell_center_world(2, 0), px_per_cell).astype(int)
    free_px = env.world_to_px(env.cell_center_world(2, 3), px_per_cell).astype(int)
    assert np.all(canvas[wall_px[1], wall_px[0]] == 255)   # wall -> white
    assert np.all(canvas[free_px[1], free_px[0]] == 0)     # free -> black


def test_path_and_goal_are_drawn_with_env():
    env = make_env()
    path = np.array([
        env.cell_center_world(2, 1),
        env.cell_center_world(2, 2),
        env.cell_center_world(2, 3),
    ])
    canvas = render_route(path, env=env, px_per_cell=8,
                          goal=env.cell_center_world(2, 5))

    # OpenCV is BGR: index 0 = blue, 1 = green, 2 = red.
    # Route line colour is BGR (255, 0, 0) -> blue only.
    assert np.any((canvas[:, :, 0] > 200) & (canvas[:, :, 1] < 50)
                  & (canvas[:, :, 2] < 50))
    # Goal crosshair is BGR (255, 255, 0) -> blue + green, no red (cyan).
    assert np.any((canvas[:, :, 0] > 200) & (canvas[:, :, 1] > 200)
                  & (canvas[:, :, 2] < 50))


def test_without_env_uses_image_path():
    canvas = render_route(
        np.array([[50.0, 250.0], [450.0, 250.0]]),
        image_path="map.png", cell=100.0, px_per_cell=2,
    )
    assert canvas.shape[0] > 0 and canvas.shape[1] > 0
