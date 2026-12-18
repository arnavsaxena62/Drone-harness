import random
import weakref
from collections import deque
from dataclasses import dataclass

import numpy as np


class CollisionException(Exception):
    def __init__(self, message="agent collided with wall", cell=None):
        super().__init__(message)
        self.cell = cell  # occupied cell, when another agent caused it


'''
Layout characters:
  #  rack (blocked)
  .  free cell
  S  drop off station
  C  charger
  D  drone start
'''

DEFAULT_LAYOUT = [
    "....................",
    ".##.##.##.##.##.##..",
    ".##.##.##.##.##.##..",
    ".##.##.##.##.##.##..",
    "....................",
    ".##.##.##.##.##.##..",
    ".##.##.##.##.##.##..",
    ".##.##.##.##.##.##..",
    "....................",
    "S..................C",
    "D.D.D.D.D...........",
]

WALKABLE = "SCD."

# (dy, dx): stay, +x, -x, +y, -y
MOVES = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)]

NUM_OPERATIONS = 8
NUM_DRONES = 3


class agent:

    _instances = weakref.WeakSet()

    def __init__(self, position=(10, 0)):
        self.position = np.array(position)
        self.home = tuple(int(v) for v in position)
        self.steps = 0
        self.target = None
        self._route = None
        self._pending = deque()
        agent._instances.add(self)

    def _occupied(self, position):
        """True if another live agent is standing on ``position``."""
        cell = (int(position[0]), int(position[1]))
        return any(
            other is not self
            and (int(other.position[0]), int(other.position[1])) == cell
            for other in agent._instances
        )

    def _route_to(self, target, blocked=()):
        start = tuple(int(v) for v in self.position)
        goal = tuple(int(v) for v in target)
        previous = {start: None}
        queue = deque([start])

        while queue:
            y, x = queue.popleft()
            if (y, x) == goal:
                break
            for index, (dy, dx) in enumerate(MOVES[1:], start=1):  # skip "stay"
                nxt = (y + dy, x + dx)
                ny, nx = nxt
                if not (0 <= ny < len(DEFAULT_LAYOUT) and 0 <= nx < len(DEFAULT_LAYOUT[0])):
                    continue
                if DEFAULT_LAYOUT[ny][nx] not in WALKABLE or nxt in previous:
                    continue
                if nxt in blocked:
                    continue
                previous[nxt] = ((y, x), index)
                queue.append(nxt)
        else:
            return
        
        actions = []
        cell = goal
        while cell != start:
            cell, action = previous[cell]
            actions.append(action)
        yield from reversed(actions)

    def plan(self, target, blocked=()):
        self.target = tuple(int(v) for v in target)
        self._route = iter(self._route_to(self.target, blocked))
        return self._route

    def step(self, action=None):
        from_route = False
        if action is None and self._route is not None:
            if self._pending:
                action = self._pending.popleft()
            else:
                try:
                    action = next(self._route)
                except StopIteration:
                    return None
            from_route = True

        if action is None:
            action = 0

        dy, dx = MOVES[action]
        newposition = self.position + np.array([dy, dx])
        y, x = newposition

        if not (0 <= y < len(DEFAULT_LAYOUT) and 0 <= x < len(DEFAULT_LAYOUT[0])):
            raise CollisionException

        cell = DEFAULT_LAYOUT[y][x]
        if cell not in WALKABLE:
            raise CollisionException

        if self._occupied(newposition):
            if from_route:
                self._pending.append(action)  # retry this move next step
            raise CollisionException(
                "agent collided with another agent", cell=(int(y), int(x))
            )

        self.position = newposition
        self.steps += 1
        return cell

    def render(self):
        return render(agents=[self])


def render(agents=None, layout=DEFAULT_LAYOUT):
    if agents is None:
        agents = agent._instances
    rows = [list(row) for row in layout]
    for a in agents:
        y, x = (int(v) for v in a.position)
        if 0 <= y < len(rows) and 0 <= x < len(rows[0]):
            rows[y][x] = "a"
    return "\n".join("".join(row) for row in rows)


def cells_with(char):
    """All (y, x) cells of ``char`` in the layout."""
    return [
        (y, x)
        for y, row in enumerate(DEFAULT_LAYOUT)
        for x, c in enumerate(row)
        if c == char
    ]


def shelf_access(shelf):
    """Walkable cells from which a shelf (rack) can be serviced."""
    y, x = (int(v) for v in shelf)
    return [
        (ny, nx)
        for dy, dx in MOVES[1:]
        for ny, nx in [(y + dy, x + dx)]
        if 0 <= ny < len(DEFAULT_LAYOUT)
        and 0 <= nx < len(DEFAULT_LAYOUT[0])
        and DEFAULT_LAYOUT[ny][nx] in WALKABLE
    ]


@dataclass
class Operation:
    start: np.ndarray
    target: np.ndarray
    worker = agent
    shelves: tuple = None


def make_operation():
    """Pick two distinct shelves and the cells used to service them."""
    shelves = [cell for cell in cells_with("#") if shelf_access(cell)]
    source, destination = random.sample(shelves, 2)
    return Operation(
        start=np.array(random.choice(shelf_access(source))),
        target=np.array(random.choice(shelf_access(destination))),
        shelves=(source, destination),
    )


def plan_around(drone, destination, drones):
    """Plan to ``destination`` around every other drone's current cell.

    Recomputing from live positions each time means a blocker that moves away
    stops being an obstacle, and parked drones are obstacles from the start.
    """
    blocked = {
        tuple(int(v) for v in other.position)
        for other in drones
        if other is not drone
    }
    drone._pending.clear()
    drone.plan(destination, blocked=blocked)


def main():
    queue = deque(make_operation() for _ in range(NUM_OPERATIONS))
    platforms = random.sample(cells_with("D"), NUM_DRONES)
    drones = [Operation.worker(platform) for platform in platforms]
    active = {}  # drone -> [operation, route, leg, last moved tick, sequence]
    tick = 0
    sequence = 0

    print(f"{len(queue)} operations queued across {len(drones)} drones")

    # One central loop: assign idle drones, step each once, retire finished work.
    while queue or active:
        tick += 1

        for drone in drones:
            if drone in active or not queue:
                continue
            operation = queue.popleft()
            route = (
                tuple(int(v) for v in operation.start),
                tuple(int(v) for v in operation.target),
                drone.home,
            )
            active[drone] = [operation, route, 0, tick, sequence]
            sequence += 1
            plan_around(drone, route[0], drones)
            print("assigned", operation.shelves, "to", drone.home, "->", route[0])

        # Explicit priority: longest-waiting drone first, FIFO tie-break.
        # This replaces the implicit priority of iterating the drone list.
        for drone in sorted(active, key=lambda d: (active[d][3], active[d][4])):
            job = active[drone]
            operation, route, leg, _, _ = job

            try:
                cell = drone.step()
            except CollisionException:
                plan_around(drone, route[leg], drones)  # wait for blocker to move
                continue

            position = tuple(int(v) for v in drone.position)
            if cell is None and position != route[leg]:
                plan_around(drone, route[leg], drones)  # empty plan, fresh occupancy
                continue

            job[3] = tick
            if cell is not None:
                print("moved", drone.home, "to", position)

            if position == route[leg]:
                leg += 1
                job[2] = leg
                print("arrived at", route[leg - 1], "-", drone.home)
                if leg == len(route):
                    print("completed", operation.shelves)
                    print(render(agents=drones))
                    del active[drone]
                else:
                    plan_around(drone, route[leg], drones)

    print("queue empty, all operations complete")
    print(render(agents=drones))


if __name__ == "__main__":
    main()