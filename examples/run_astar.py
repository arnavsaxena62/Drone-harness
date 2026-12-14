"""Plan a route with A* and follow it with AStarAgent."""

from pathlib import Path

import numpy as np

from src.astar import AStarAgent, a_star
from src.env import Environment

MAP = Path(__file__).resolve().parent.parent / "map.png"

if __name__ == "__main__":
    env = Environment.from_image(MAP, cell=100.0)
    start = env.cell_center_world(2, 0)   # [50.0, 250.0]
    goal = env.cell_center_world(2, 4)    # [450.0, 250.0]

    path = a_star(env, start, goal, clearance=0.0)
    print("waypoints:", [p.tolist() for p in path])

    agent = AStarAgent(
        env, clearance=0.0, radius=0.15, cruise_speed=env.cell,
        max_accel=2 * env.cell, goal=goal,
    )
    agent.position = start.copy()
    for _ in range(400):
        agent.step(env, dt=0.05)
    print("final position:", agent.position)
    print("distance to goal:", np.linalg.norm(goal - agent.position))
