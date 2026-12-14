"""Run the A* agent on the map and save its route to ``path.png``."""

import cv2
import numpy as np

from src.agent import CollisionException
from src.astar import AStarAgent
from src.display_route import render_route
from src.env import Environment

CELL = 100.0


def main():
    env = Environment.from_image("map.png", cell=CELL)
    agent = AStarAgent(
        env,
        clearance=0.3 * CELL,   # planning inflation, independent of ...
        radius=0.3 * CELL,      # ... the physical collision radius
        cruise_speed=CELL,
        max_accel=2.0 * CELL,
        goal=env.cell_center_world(2, 4),   # [450.0, 250.0]
    )
    agent.position = env.cell_center_world(2, 0)   # [50.0, 250.0]

    positions = []
    try:
        for _ in range(500):
            positions.append(agent.position.copy())
            if (agent.goal is not None
                    and np.linalg.norm(agent.goal - agent.position) <= agent.waypoint_tol):
                break
            agent.step(env, dt=0.05)
    except CollisionException:
        print("crashed at", agent.position)

    print("steps:", len(positions), "final:", agent.position)
    canvas = render_route(positions, env=env, goal=agent.goal)
    cv2.imwrite("path.png", canvas)


if __name__ == "__main__":
    main()
