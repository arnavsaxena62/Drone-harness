import numpy as np

from src.agent import CollisionException
from src.env import Environment
from src.wanderer import Wanderer


def test_wanderer_reaches_goal_in_open_room():
    env = Environment.from_occupancy(np.zeros((9, 9), bool), cell=10.0, border=False)
    agent = Wanderer(cell=10.0, max_accel=20.0,
                     goal=env.cell_center_world(8, 8))
    agent.position = env.cell_center_world(0, 0)
    agent.cruise_speed = 10.0

    try:
        for _ in range(600):
            agent.step(env, dt=0.05)
            if np.linalg.norm(agent.goal - agent.position) <= 10.0:
                break
    except CollisionException:
        pass

    assert np.linalg.norm(agent.goal - agent.position) <= 10.0
