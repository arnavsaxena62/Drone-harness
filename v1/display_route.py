"""Display the agent's route over the map image using OpenCV."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def render_route(
    path: np.ndarray | Sequence[np.ndarray],
    image_path: str = "./map.png",
    cell: float = 100.0,
    px_per_cell: float = 40.0,
    line_color: tuple[int, int, int] = (255, 0, 0),
    goal: np.ndarray | Sequence[float] | None = None,
    env=None,
) -> np.ndarray:
    """Draw ``path`` and an optional ``goal`` over the map background.

    When ``env`` is supplied, the background is generated directly from its
    occupancy matrix (wall cells white, free cells black), so it always
    matches the map the agent actually planned on. Its cell size and
    coordinate transforms are used as well. Without ``env``, ``image_path``
    is loaded as a grayscale background instead.
    """
    if env is not None:
        cell = env.cell

    if cell <= 0:
        raise ValueError("cell must be positive")

    if env is not None:
        # One pixel per cell; cv2.resize below scales it by px_per_cell.
        # White walls / black free space matches the map.png convention.
        background = env.occupancy.astype(np.uint8) * 255
    else:
        background = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if background is None:
            raise FileNotFoundError(f"Could not read {image_path}")

    canvas = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
    canvas = cv2.resize(
        canvas, None, fx=px_per_cell, fy=px_per_cell, interpolation=cv2.INTER_NEAREST
    )

    if goal is not None:
        goal_point = np.asarray(goal, dtype=float)
        if goal_point.shape != (2,):
            raise ValueError(f"Expected goal [x, y], got shape {goal_point.shape}")
        if env is not None:
            goal_px = np.rint(env.world_to_px(goal_point, px_per_cell)).astype(int)
        else:
            goal_px = np.rint(goal_point / cell * px_per_cell).astype(int)
        gx, gy = int(goal_px[0]), int(goal_px[1])
        cv2.circle(canvas, (gx, gy), 8, (255, 255, 0), 2)
        cv2.line(canvas, (gx - 12, gy), (gx + 12, gy), (255, 255, 0), 1)
        cv2.line(canvas, (gx, gy - 12), (gx, gy + 12), (255, 255, 0), 1)

    points = np.asarray(path, dtype=float)
    if points.size == 0:
        return canvas
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected an (N, 2) array of [x, y], got shape {points.shape}")

    if env is not None:
        pixels = np.rint(env.worlds_to_px(points, px_per_cell)).astype(int)
    else:
        pixels = np.rint(points / cell * px_per_cell).astype(int)

    if len(pixels) > 1:
        cv2.polylines(canvas, [pixels], False, line_color, 2)

    pixel_list = pixels.tolist()
    start = (int(pixel_list[0][0]), int(pixel_list[0][1]))
    end = (int(pixel_list[-1][0]), int(pixel_list[-1][1]))
    cv2.circle(canvas, start, 5, (0, 255, 0), -1)
    cv2.circle(canvas, end, 5, (0, 0, 255), -1)
    for px, py in pixel_list:
        cv2.circle(canvas, (px, py), 2, line_color, -1)

    return canvas


def show_route(
    path: np.ndarray | Sequence[np.ndarray],
    window_name: str = "Agent route",
    image_path: str = "./map.png",
    cell: float = 100.0,
    px_per_cell: float = 40.0,
    line_color: tuple[int, int, int] = (255, 0, 0),
    goal: np.ndarray | Sequence[float] | None = None,
    env=None,
) -> np.ndarray:
    """Render ``path`` and show it in an OpenCV window until a key is pressed."""
    canvas = render_route(
        path,
        image_path=image_path,
        cell=cell,
        px_per_cell=px_per_cell,
        line_color=line_color,
        goal=goal,
        env=env,
    )
    cv2.imshow(window_name, canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return canvas

