"""Helpers for turning 2D binary arrays into black-and-white images."""

from pathlib import Path

import cv2
import numpy as np


def array_to_grayscale(array, invert=False):
    """Convert a 2D array of 0s and 1s into a grayscale image.

    By default, 1 becomes white (255) and 0 becomes black (0).
    Pass ``invert=True`` to swap that mapping.

    Args:
        array: A 2D sequence or numpy array containing only 0 and 1.
        invert: If True, 1 becomes black and 0 becomes white.

    Returns:
        A 2D numpy array of dtype uint8 with values 0 or 255.

    Raises:
        ValueError: If the input is not 2D or contains values other than 0/1.
    """
    grid = np.asarray(array)

    if grid.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {grid.ndim}D")
    if not np.isin(grid, (0, 1)).all():
        raise ValueError("Array must contain only 0 and 1")

    image = (grid * 255).astype(np.uint8)
    if invert:
        image = cv2.bitwise_not(image)
    return image


def save_array_as_image(array, path, invert=False):
    """Convert a 2D binary array and write it to ``path`` with OpenCV.

    Args:
        array: A 2D sequence or numpy array containing only 0 and 1.
        path: File path for the output image (e.g. "output.png").
        invert: If True, 1 becomes black and 0 becomes white.

    Returns:
        The path that was written, as a string.
    """
    image = array_to_grayscale(array, invert=invert)
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not write image to {path}")
    return path


if __name__ == "__main__":
    # 1s form a white diagonal on a black background.
    sample = [
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 1, 1],
        [0, 1, 1, 1, 1],
    ]
    # print(save_array_as_image(sample, "binary_image.png"))
    # 1s become black and 0s become white when invert=True.
    print(save_array_as_image(sample, "map.png", invert=False))
