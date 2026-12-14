import sys
from pathlib import Path
import cv2
import numpy as np

# Allow both `python src/main.py` and `python -m src.main`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import CollisionException
from src.display_route import render_route
from src.env import ImageToEnv, free_spawn
from src.wanderer import Wanderer

CELL = 100.0
occ, walls = ImageToEnv("./map.png", cell=CELL)

rows, cols = occ.shape
bounds = (0.0, cols * CELL, 0.0, rows * CELL)
agent = Wanderer(cell=CELL, radius=0.3 * CELL, max_accel=2.0 * CELL, bounds=bounds)
# agent.position = free_spawn(occ, CELL)
agent.position = np.array([250,250])
positions =[]

try:
    for i in range(500):
        positions.append(agent.position)
        agent.step(walls, dt=0.05)
except CollisionException:
    print("crashed at", agent.position)
print(positions)
pathrender = render_route(positions, "./map.png", cell=CELL)
cv2.imwrite('path.png', pathrender)