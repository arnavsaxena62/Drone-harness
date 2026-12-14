import numpy as np

from src.agent import CollisionException
from src.astar import AStarAgent, a_star
from src.env import Environment


def obstacle_env():
    """Wall in the centre column, blocking rows 1-3."""
    occ = np.zeros((5, 5), dtype=bool)
    occ[1:4, 2] = True
    return Environment.from_occupancy(occ, cell=10.0, border=False)


def test_a_star_waypoints_are_free_and_adjacent():
    env = obstacle_env()
    start = env.cell_center_world(0, 0)
    goal = env.cell_center_world(4, 4)
    path = a_star(env, start, goal)
    assert path
    assert np.allclose(path[0], start)
    assert np.allclose(path[-1], goal)
    for point in path:
        row, col = env.world_to_cell(point)
        assert not env.blocked(0.0)[row, col]
    for a, b in zip(path, path[1:]):
        r0, c0 = env.world_to_cell(a)
        r1, c1 = env.world_to_cell(b)
        assert abs(r0 - r1) <= 1 and abs(c0 - c1) <= 1   # no corner skipping


def test_goal_snaps_to_nearest_free_cell():
    env = obstacle_env()
    blocked_goal = env.cell_center_world(2, 2)
    path = a_star(env, env.cell_center_world(0, 0), blocked_goal)
    assert path and not np.allclose(path[-1], blocked_goal)
    row, col = env.world_to_cell(path[-1])
    assert not env.blocked(0.0)[row, col]


def test_no_route_returns_empty():
    occ = np.zeros((5, 5), dtype=bool)
    occ[:, 2] = True
    env = Environment.from_occupancy(occ, cell=10.0, border=False)
    assert a_star(env, env.cell_center_world(2, 0), env.cell_center_world(2, 4)) == []


def test_agent_clearance_and_radius_are_independent():
    env = obstacle_env()
    agent = AStarAgent(env, clearance=5.0, radius=0.1,
                       cruise_speed=10.0, max_accel=20.0)
    assert agent.clearance == 5.0
    assert agent.radius == 0.1


def test_agent_reaches_goal():
    env = Environment.from_occupancy(np.zeros((7, 7), bool), cell=10.0, border=False)
    agent = AStarAgent(env, clearance=0.0, radius=0.1, cruise_speed=10.0,
                       max_accel=20.0, waypoint_tol=2.0)
    agent.position = env.cell_center_world(0, 0)
    agent.goal = env.cell_center_world(6, 6)
    try:
        for _ in range(1000):
            agent.step(env, dt=0.05)
            if np.linalg.norm(agent.goal - agent.position) <= agent.waypoint_tol:
                break
    except CollisionException:
        pass
    assert np.linalg.norm(agent.goal - agent.position) <= agent.waypoint_tol
