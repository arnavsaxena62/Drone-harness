"""Display the agent's route over the map image using OpenCV."""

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
) -> np.ndarray:
    """Draw ``path`` and the goal on top of ``image_path``.

    Args:
        path: (N, 2) array of points in world units, each ``[x, y]``
              where x is the column and y is the row.
        image_path: Background image to draw on.
        cell: World units per image pixel (matches ``cell`` in env.py).
        px_per_cell: Display pixels per map cell (zoom factor).
        line_color: BGR color for the route line and dots.
        goal: Optional ``[x, y]`` destination, drawn as a cyan crosshair.

    Returns:
        A BGR uint8 image with the background resized, path and goal drawn.
    """
    if cell <= 0:
        raise ValueError("cell must be positive")

    background = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if background is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    canvas = cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
    canvas = cv2.resize(
        canvas,
        None,
        fx=px_per_cell,
        fy=px_per_cell,
        interpolation=cv2.INTER_NEAREST,
    )

    if goal is not None:
        goal_point: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(goal, dtype=float)
        if goal_point.shape != (2,):
            raise ValueError(f"Expected goal [x, y], got shape {goal_point.shape}")
        goal_px: list[int] = np.rint(goal_point / cell * px_per_cell).astype(int).tolist()
        gx, gy = goal_px
        _ = cv2.circle(canvas, (gx, gy), 8, (255, 255, 0), 2)
        _ = cv2.line(canvas, (gx - 12, gy), (gx + 12, gy), (255, 255, 0), 1)
        _ = cv2.line(canvas, (gx, gy - 12), (gx, gy + 12), (255, 255, 0), 1)

    points: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.asarray(path, dtype=float)
    if points.size == 0:
        return canvas
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected an (N, 2) array of [x, y], got shape {points.shape}")

    pixels: np.ndarray[tuple[int, int], np.dtype[np.int64]] = np.rint(
        points / cell * px_per_cell
    ).astype(int)
    if len(pixels) > 1:
        _ = cv2.polylines(canvas, [pixels], False, line_color, 2)

    pixel_list: list[list[int]] = pixels.tolist()
    start = (pixel_list[0][0], pixel_list[0][1])
    end = (pixel_list[-1][0], pixel_list[-1][1])
    _ = cv2.circle(canvas, start, 5, (0, 255, 0), -1)
    _ = cv2.circle(canvas, end, 5, (0, 0, 255), -1)
    for px, py in pixel_list:
        _ = cv2.circle(canvas, (px, py), 2, line_color, -1)

    return canvas


def show_route(
    path: np.ndarray | Sequence[np.ndarray],
    window_name: str = "Agent route",
    image_path: str = "./map.png",
    cell: float = 100.0,
    px_per_cell: float = 40.0,
    line_color: tuple[int, int, int] = (255, 0, 0),
    goal: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Render ``path`` and show it in an OpenCV window until a key is pressed."""
    canvas = render_route(
        path,
        image_path=image_path,
        cell=cell,
        px_per_cell=px_per_cell,
        line_color=line_color,
        goal=goal,
    )
    cv2.imshow(window_name, canvas)
    _ = cv2.waitKey(0)
    cv2.destroyAllWindows()
    return canvas


if __name__ == "__main__":
    sample = np.array([
        [2.5, 2.5],
        [2.5, 1.5],
        [1.5, 1.5],
        [1.5, 3.5],
        [3.5, 3.5],
    ])
    _ = show_route(sample, cell=1.0, goal=np.array([4.5, 0.5]))
