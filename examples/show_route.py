"""Render a sample route to an image (headless-safe demo)."""

from pathlib import Path

import cv2
import numpy as np

from src.display_route import render_route

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    sample = np.array([
        [2.5, 2.5],
        [2.5, 1.5],
        [1.5, 1.5],
        [1.5, 3.5],
        [3.5, 3.5],
    ])
    canvas = render_route(sample, image_path=ROOT / "map.png",
                          cell=1.0, goal=np.array([4.5, 0.5]))
    cv2.imwrite(str(ROOT / "route_preview.png"), canvas)
    print("wrote route_preview.png")
