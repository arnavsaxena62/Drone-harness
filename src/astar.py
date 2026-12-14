"""A* pathfinding over an Environment's SDF, plus an agent that follows it."""

from __future__ import annotations

import heapq

import numpy as np

from src.agent import Agent
from src.env import Environment

SQRT2 = 2**0.5
STRAIGHT_MOVES = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0)]
DIAGONAL_MOVES = [(1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------

def _step_is_allowed(grid, row, col, dr, dc) -> bool:
    """In-grid, on a free cell, and (for diagonals) not cutting a wall corner."""
    new_row, new_col = row + dr, col + dc
    if not (0 <= new_row < grid.shape[0] and 0 <= new_col < grid.shape[1]):
        return False
    if grid[new_row, new_col]:
        return False
    if dr and dc and (grid[row + dr, col] or grid[row, col + dc]):
        return False
    return True


def _rebuild_path(came_from, start_rc, goal_rc):
    cells = [goal_rc]
    while cells[-1] != start_rc:
        cells.append(came_from[cells[-1]])
    return cells[::-1]


def a_star(env: Environment, start, goal, clearance: float = 0.0,
           allow_diagonal: bool = True):
    """Find world-coordinate waypoints from ``start`` to ``goal``.

    Blocked start/goal cells are snapped to the nearest free cell. Returns an
    empty list when no route exists. The grid comes from ``env.blocked`` and is
    cached, so repeated plans on a static map skip rasterisation entirely.
    """
    grid = env.blocked(clearance)
    start_rc = env.nearest_free_cell(env.world_to_cell(start), clearance)
    goal_rc = env.nearest_free_cell(env.world_to_cell(goal), clearance)

    moves = STRAIGHT_MOVES + (DIAGONAL_MOVES if allow_diagonal else [])

    def estimate(node):
        dr = abs(node[0] - goal_rc[0])
        dc = abs(node[1] - goal_rc[1])
        if allow_diagonal:
            return max(dr, dc) + (SQRT2 - 1) * min(dr, dc)
        return dr + dc

    # Heap items: (f, tie, g, node). Storing g lets us skip stale entries.
    tie = 0
    queue = [(estimate(start_rc), tie, 0.0, start_rc)]
    came_from = {}
    cost_so_far = {start_rc: 0.0}

    while queue:
        _, _, g, current = heapq.heappop(queue)
        if g > cost_so_far.get(current, np.inf):
            continue
        if current == goal_rc:
            return [env.cell_center_world(r, c)
                    for r, c in _rebuild_path(came_from, start_rc, goal_rc)]

        row, col = current
        for dr, dc, step_cost in moves:
            if not _step_is_allowed(grid, row, col, dr, dc):
                continue
            neighbor = (row + dr, col + dc)
            new_cost = g + step_cost
            if new_cost < cost_so_far.get(neighbor, np.inf):
                came_from[neighbor] = current
                cost_so_far[neighbor] = new_cost
                tie += 1
                heapq.heappush(
                    queue,
                    (new_cost + estimate(neighbor), tie, new_cost, neighbor),
                )

    return []


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class AStarAgent(Agent):
    """Plans a route to ``self.goal`` and follows its waypoints.

    ``clearance`` inflates walls during planning; ``radius`` is the physical
    collision radius passed to :class:`~src.agent.Agent`. They are independent.
    """

    def __init__(
        self,
        env: Environment,
        clearance: float = 0.0,
        radius: float = 0.15,
        cruise_speed=None,
        waypoint_tol=None,
        **kwargs,
    ):
        super().__init__(radius=radius, **kwargs)
        self.env = env
        self.clearance = float(clearance)
        self.cell = env.cell
        self.bounds = env.bounds
        self.cruise_speed = float(cruise_speed) if cruise_speed is not None else env.cell
        self.waypoint_tol = float(waypoint_tol) if waypoint_tol is not None else 0.1 * env.cell

        self.path: list[np.ndarray] = []
        self.path_index = 0
        self._planned_goal = None
        self._dt = 0.05

    def step(self, env: Environment, dt: float = 0.05) -> None:
        if env is not self.env:
            self.env = env
            self.cell = env.cell
            self.bounds = env.bounds
        self._dt = dt  # remembered so braking can compute an acceleration
        super().step(env, dt)

    # -- planning ----------------------------------------------------------

    def plan(self) -> None:
        """Recompute the route from the current position to the current goal."""
        self.path = []
        self.path_index = 0
        self._planned_goal = None
        if self.goal is None:
            return

        goal = np.asarray(self.goal, dtype=float)
        self.path = a_star(
            self.env, self.position, goal, clearance=self.clearance
        )
        self._planned_goal = goal.copy()

    def _goal_changed(self) -> bool:
        goal = np.asarray(self.goal, dtype=float)
        return self._planned_goal is None or not np.allclose(goal, self._planned_goal)

    # -- following the path ------------------------------------------------

    def _target(self):
        """The waypoint we are heading to, or None when the path is done."""
        if self.path_index >= len(self.path):
            return None
        return self.path[self.path_index]

    def _corner_speed(self, index: int) -> float:
        """Target speed when reaching waypoint ``index`` (full stop at the end)."""
        if index + 1 >= len(self.path):
            return 0.0
        incoming = self.path[index] - self.position
        outgoing = self.path[index + 1] - self.path[index]
        in_len = float(np.linalg.norm(incoming))
        out_len = float(np.linalg.norm(outgoing))
        if in_len < 1e-9 or out_len < 1e-9:
            return self.cruise_speed
        turn = 1.0 - float(np.dot(incoming / in_len, outgoing / out_len))
        return self.cruise_speed / (1.0 + 8.0 * max(turn, 0.0))

    def _advance(self) -> None:
        """Move to the next waypoint once reached and slow enough to turn."""
        while self.path_index < len(self.path):
            reached = np.linalg.norm(self.path[self.path_index] - self.position) <= self.waypoint_tol
            if not reached:
                break
            max_speed = max(1.5 * self._corner_speed(self.path_index), 0.1 * self.cruise_speed)
            if np.linalg.norm(self.velocity) > max_speed:
                break
            self.path_index += 1

    def _brake(self) -> None:
        self.accel = -self.velocity / self._dt

    def _wanted_speed(self, distance: float) -> float:
        """Cruise, but slow to the corner speed when it is time to brake."""
        speed_now = float(np.linalg.norm(self.velocity))
        stopping_distance = speed_now**2 / (2 * max(self.max_accel, 1e-9))
        if distance <= stopping_distance + self.waypoint_tol:
            return self._corner_speed(self.path_index)
        return self.cruise_speed

    def algorithm(self, env: Environment) -> None:
        self.accel = np.zeros(2)
        if self.goal is None:
            return

        if self._goal_changed():
            self.plan()
        if not self.path:
            return

        self._advance()
        target = self._target()

        # Knocked off course: replan.
        if target is not None and np.linalg.norm(target - self.position) > 2 * self.cell:
            self.plan()
            self._advance()
            target = self._target()

        if target is None:
            self._brake()
            return

        to_target = target - self.position
        distance = float(np.linalg.norm(to_target))
        if distance < 1e-9:
            self._brake()
            return

        direction = to_target / distance
        wanted_velocity = direction * self._wanted_speed(distance)
        self.accel = (wanted_velocity - self.velocity) * 3.0

