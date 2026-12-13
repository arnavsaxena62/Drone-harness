import sys
from pathlib import Path

# Allow both `python src/main.py` and `python -m src.main`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import CollisionException
from src.env import ImageToEnv, free_spawn
from src.wanderer import Wanderer

CELL = 1.0
occ, walls = ImageToEnv("./map.png", cell=CELL)

agent = Wanderer(cell=CELL, radius=0.3 * CELL, max_accel=2.0 * CELL)
agent.position = free_spawn(occ, CELL)

try:
    for _ in range(1000):
        agent.step(walls, dt=0.05)
except CollisionException:
    print("crashed at", agent.position)
