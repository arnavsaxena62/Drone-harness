import sys
from pathlib import Path

import cv2
import numpy as np

# Allow both `python src/main.py` and `python -m src.main`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import CollisionException
from src.astar import AStarAgent
from src.display_route import render_route
from src.env import ImageToEnv

CELL = 100.0
occ, walls = ImageToEnv("./map.png", cell=CELL)

rows, cols = occ.shape
bounds = (0.0, cols * CELL, 0.0, rows * CELL)
agent = AStarAgent(
    walls,
    bounds=bounds,
    cell=CELL,
    radius=0.3 * CELL,
    cruise_speed=CELL,
    max_accel=2.0 * CELL,
    goal=np.array([4.5 * CELL, 0.5 * CELL]),
)
agent.position = np.array([0.5 * CELL, 4.5 * CELL])

positions = []
try:
    for _ in range(500):
        positions.append(agent.position)
        agent.step(walls, dt=0.05)
except CollisionException:
    print("crashed at", agent.position)

print("steps:", len(positions), "final:", agent.position)
pathrender = render_route(positions, "./map.png", cell=CELL, goal=agent.goal)
cv2.imwrite("path.png", pathrender)
