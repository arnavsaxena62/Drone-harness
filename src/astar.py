"""A* pathfinding from wall segments, plus an agent that follows the path."""

import heapq
import sys
from pathlib import Path

import numpy as np

# Allow both `python src/astar.py` and `import src.astar`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import Agent

SQRT2 = 2**0.5
STRAIGHT_MOVES = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0)]
DIAGONAL_MOVES = [(1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]


# ---------------------------------------------------------------------------
# Grid building
# ---------------------------------------------------------------------------

def _as_segments(walls) -> np.ndarray:
    """Return walls as an (S, 2, 2) float array (empty array if no walls)."""
    segs = np.asarray(walls, dtype=float)
    return segs.reshape(-1, 2, 2) if segs.size else np.zeros((0, 2, 2))


def _box_segments(bounds) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    return np.array([
        [[xmin, ymin], [xmax, ymin]],
        [[xmax, ymin], [xmax, ymax]],
        [[xmax, ymax], [xmin, ymax]],
        [[xmin, ymax], [xmin, ymin]],
    ])


def _inside_wall_mask(segs, bounds, centers_x, centers_y) -> np.ndarray:
    """Even-odd test: shoot a ray to the right from every cell center.

    An odd number of segment crossings means the cell is blocked.
    The outer box is included in the count.
    """
    all_segs = np.concatenate([segs, _box_segments(bounds)])
    start, end = all_segs[:, 0], all_segs[:, 1]
    dy = end[:, 1] - start[:, 1]
    safe_dy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)

    mask = np.zeros((len(centers_y), len(centers_x)), dtype=bool)
    for row, y in enumerate(centers_y):
        crosses_row = (start[:, 1] > y) != (end[:, 1] > y)
        cross_x = start[:, 0] + (y - start[:, 1]) * (end[:, 0] - start[:, 0]) / safe_dy
        hits = crosses_row & (cross_x > centers_x[:, None])
        mask[row] = hits.sum(axis=1) % 2 == 1
    return mask


def _near_wall_mask(segs, radius, centers_x, centers_y) -> np.ndarray:
    """True for cells whose center is within ``radius`` of any wall segment."""
    start = segs[:, 0]
    direction = segs[:, 1] - segs[:, 0]
    length_sq = np.einsum("sj,sj->s", direction, direction)
    length_sq = np.where(length_sq == 0, 1.0, length_sq)

    mask = np.zeros((len(centers_y), len(centers_x)), dtype=bool)
    for row, y in enumerate(centers_y):
        points = np.column_stack([centers_x, np.full(len(centers_x), y)])
        from_start = points[:, None, :] - start[None, :, :]
        t = np.clip(np.einsum("ksj,sj->ks", from_start, direction) / length_sq, 0.0, 1.0)
        closest = start[None, :, :] + t[..., None] * direction[None, :, :]
        distance = np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)
        mask[row] = distance <= radius
    return mask


def occupancy_from_segments(walls, bounds, cell: float = 100.0, radius: float = 0.0) -> np.ndarray:
    """Turn wall segments into a bool grid (True = blocked).

    walls:  (S, 2, 2) array of segment endpoints in world units.
    bounds: (xmin, xmax, ymin, ymax) of the area to cover.
    radius: grow walls by this much so the agent's circle clears them.
    """
    if cell <= 0:
        raise ValueError("cell must be positive")

    xmin, xmax, ymin, ymax = bounds
    cols = max(1, int(np.ceil((xmax - xmin) / cell)))
    rows = max(1, int(np.ceil((ymax - ymin) / cell)))

    segs = _as_segments(walls)
    if len(segs) == 0:
        return np.zeros((rows, cols), dtype=bool)

    centers_x = xmin + (np.arange(cols) + 0.5) * cell
    centers_y = ymin + (np.arange(rows) + 0.5) * cell

    grid = _inside_wall_mask(segs, bounds, centers_x, centers_y)
    if radius > 0:
        grid |= _near_wall_mask(segs, radius, centers_x, centers_y)
    return grid


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------

def _default_bounds(segs, start, goal, cell):
    """Box around start, goal and walls, with a 3 cell margin."""
    points = [np.asarray(start, dtype=float), np.asarray(goal, dtype=float)]
    if len(segs):
        points.append(segs.reshape(-1, 2))
    points = np.vstack(points)
    low = points.min(axis=0) - 3 * cell
    high = points.max(axis=0) + 3 * cell
    return float(low[0]), float(high[0]), float(low[1]), float(high[1])


def _world_to_cell(point, cell, origin, grid_shape):
    """World (x, y) to a (row, col) index, clamped to the grid."""
    x, y = np.asarray(point, dtype=float)
    col = int(np.floor((x - origin[0]) / cell))
    row = int(np.floor((y - origin[1]) / cell))
    row = int(np.clip(row, 0, grid_shape[0] - 1))
    col = int(np.clip(col, 0, grid_shape[1] - 1))
    return row, col


def _nearest_free(grid, rc):
    """Closest free cell to ``rc``."""
    free = np.argwhere(~grid)
    if len(free) == 0:
        raise ValueError("no free cells in the environment")
    closest = free[np.argmin(np.linalg.norm(free - np.asarray(rc), axis=1))]
    return int(closest[0]), int(closest[1])


def _free_cell(grid, point, cell, origin):
    """Cell for ``point``, snapped to the nearest free cell if blocked."""
    rc = _world_to_cell(point, cell, origin, grid.shape)
    return _nearest_free(grid, rc) if grid[rc] else rc


def _step_is_allowed(grid, row, col, dr, dc) -> bool:
    """A move is allowed if it stays in the grid, lands on a free cell,
    and (for diagonals) does not cut a wall corner."""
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


def a_star(walls, start, goal, cell=100.0, bounds=None, radius=0.0, allow_diagonal=True):
    """Find world-coordinate waypoints from ``start`` to ``goal``.

    Blocked start/goal cells are snapped to the nearest free cell.
    Returns [] if no route exists.
    """
    segs = _as_segments(walls)
    if bounds is None:
        bounds = _default_bounds(segs, start, goal, cell)

    grid = occupancy_from_segments(segs, bounds, cell, radius)
    origin = (bounds[0], bounds[2])
    start_rc = _free_cell(grid, start, cell, origin)
    goal_rc = _free_cell(grid, goal, cell, origin)

    moves = STRAIGHT_MOVES + (DIAGONAL_MOVES if allow_diagonal else [])

    def estimate(node):
        dr = abs(node[0] - goal_rc[0])
        dc = abs(node[1] - goal_rc[1])
        if allow_diagonal:
            return max(dr, dc) + (SQRT2 - 1) * min(dr, dc)
        return dr + dc

    # Heap items: (priority, tie breaker, node). The tie breaker keeps ordering stable.
    tie = 0
    queue = [(0.0, tie, start_rc)]
    came_from = {}
    cost_so_far = {start_rc: 0.0}

    while queue:
        _, _, current = heapq.heappop(queue)
        if current == goal_rc:
            return [
                np.array([origin[0] + (c + 0.5) * cell, origin[1] + (r + 0.5) * cell])
                for r, c in _rebuild_path(came_from, start_rc, goal_rc)
            ]

        row, col = current
        for dr, dc, step_cost in moves:
            if not _step_is_allowed(grid, row, col, dr, dc):
                continue
            neighbor = (row + dr, col + dc)
            new_cost = cost_so_far[current] + step_cost
            if new_cost < cost_so_far.get(neighbor, np.inf):
                came_from[neighbor] = current
                cost_so_far[neighbor] = new_cost
                tie += 1
                heapq.heappush(queue, (new_cost + estimate(neighbor), tie, neighbor))

    return []


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class AStarAgent(Agent):
    """Agent that plans an A* route to ``self.goal`` and follows its waypoints."""

    def __init__(
        self,
        walls,
        bounds=None,
        cell=100.0,
        radius=0.0,
        cruise_speed=None,
        waypoint_tol=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.walls = _as_segments(walls)
        self.bounds = bounds
        self.cell = cell
        self.radius = radius
        self.cruise_speed = float(cruise_speed) if cruise_speed is not None else cell
        self.waypoint_tol = float(waypoint_tol) if waypoint_tol is not None else 0.1 * cell

        self.path: list[np.ndarray] = []
        self.path_index = 0
        self._planned_goal = None
        self._dt = 0.05

    def step(self, walls, dt: float = 0.05) -> None:
        self._dt = dt  # remembered so braking can compute an acceleration
        super().step(walls, dt)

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
            self.walls, self.position, goal,
            cell=self.cell, bounds=self.bounds, radius=self.radius,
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
        """Speed we want when reaching waypoint ``index``.

        The last waypoint is a full stop. Sharper turns mean slower speeds.
        """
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
        """Move on to the next waypoint once we reached this one and are slow enough."""
        while self.path_index < len(self.path):
            reached = np.linalg.norm(self.path[self.path_index] - self.position) <= self.waypoint_tol
            if not reached:
                break
            # Wait until slow enough to take the next turn without drifting into a wall.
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

    def algorithm(self, walls) -> None:
        self.accel = np.zeros(2)
        if self.goal is None:
            return

        if self._goal_changed():
            self.plan()
        if not self.path:
            return

        self._advance()
        target = self._target()

        # Too far from the next waypoint (we got pushed off course), so replan.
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
        # Gain above 1 means we hit max_accel (Agent.step clamps it),
        # so braking uses the full deceleration the agent allows.
        self.accel = (wanted_velocity - self.velocity) * 3.0


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.env import load_occupancy, grid_to_segments

    CELL = 100.0
    grid = load_occupancy("map.png")
    walls = grid_to_segments(grid, cell=CELL, border=True)
    rows, cols = grid.shape
    area = (0.0, cols * CELL, 0.0, rows * CELL)

    start = np.array([150.0, 350.0])
    goal = np.array([450.0, 450.0])

    path = a_star(walls, start, goal, cell=CELL, bounds=area)
    print("waypoints:", [p.tolist() for p in path])

    agent = AStarAgent(
        walls, bounds=area, cell=CELL, cruise_speed=CELL,
        max_accel=2 * CELL, goal=goal,
    )
    agent.position = start.copy()
    for _ in range(400):
        agent.step(walls, dt=0.05)
    print("final position:", agent.position)
    print("distance to goal:", np.linalg.norm(goal - agent.position))