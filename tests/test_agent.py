import numpy as np

from src.agent import Agent
from src.env import Environment


def corridor_env():
    """A full-height wall in the middle column of a 5x5 grid."""
    occ = np.zeros((5, 5), dtype=bool)
    occ[:, 2] = True
    return Environment.from_occupancy(occ, cell=1.0, border=False)


def test_collision_crossing_wall():
    env = corridor_env()
    agent = Agent(radius=0.15)
    agent.position = np.array([0.5, 2.5])
    assert agent._collides(env, np.array([4.5, 2.5]))   # crosses the wall
    assert not agent._collides(env, np.array([1.5, 2.5]))  # open space


def test_collision_out_of_bounds():
    env = corridor_env()
    agent = Agent(radius=0.15)
    agent.position = np.array([0.5, 2.5])
    assert agent._collides(env, np.array([-1.0, 2.5]))


def test_ray_distance_and_scan_agree():
    env = corridor_env()
    agent = Agent(radius=0.15)
    agent.position = np.array([0.5, 2.5])
    assert np.isclose(agent.ray(env, 0.0), 1.5)   # hits x = 2

    n = 12
    angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
    from_scan = agent.scan(env, n_rays=n, max_range=10.0)
    from_rays = np.array([agent.ray(env, a) for a in angles])
    assert np.allclose(from_scan, from_rays)


def test_scan_empty_environment():
    env = Environment.from_occupancy(np.zeros((5, 5), bool), cell=1.0, border=False)
    agent = Agent()
    agent.position = np.array([2.5, 2.5])
    assert np.allclose(agent.scan(env, n_rays=8, max_range=7.0), 7.0)


def test_step_reaches_without_collision_in_open_space():
    env = Environment.from_occupancy(np.zeros((7, 7), bool), cell=1.0, border=False)
    agent = Agent(radius=0.1, max_accel=2.0)
    agent.position = np.array([0.5, 3.5])
    agent.accel = np.array([1.0, 0.0])
    for _ in range(20):
        agent.step(env, dt=0.1)
    assert agent.position[0] > 0.5
