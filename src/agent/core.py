"""Agent physics, collision detection and sensors.

Agents receive an :class:`~src.env.Environment`. Collision uses a cheap signed
distance field query as a broad phase and exact segment intersection as a
narrow phase, so cost no longer scales with the number of wall segments.
"""

from __future__ import annotations

import numpy as np


def rotate(v, angle):
    """Rotate a 2-vector counter-clockwise by ``angle`` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _clamp_norm(v, limit):
    n = np.linalg.norm(v)
    return v if n <= limit or n == 0 else v * (limit / n)


class CollisionException(Exception):
    def __init__(self, start=None, end=None):
        self.start = start
        self.end = end
        super().__init__("agent collided with wall")


class Agent:
    def __init__(self, radius=0.15, max_accel=2.0, max_jerk=None,
                 bounds=None, goal=None):
        self.position = np.array([0.0, 0.0])
        self.velocity = np.array([0.0, 0.0])
        self.accel = np.array([0.0, 0.0])  # persists between ticks
        self.facing = np.array([1.0, 0.0])
        self.radius = radius               # physical collision radius
        self.max_accel = max_accel
        self.max_jerk = max_jerk
        self.bounds = bounds               # fallback if env has no bounds
        self.goal = goal

    def algorithm(self, env):
        """Read sensors and change ``self.accel``. Default: leave it alone."""
        pass

    # -- called by the runner once per tick -------------------------------

    def step(self, env, dt: float = 0.05):
        prev = self.accel.copy()
        self.algorithm(env)
        self.accel = np.asarray(self.accel, dtype=float)

        # Limit how fast the command can change, then how big it can be.
        if self.max_jerk is not None:
            self.accel = prev + _clamp_norm(self.accel - prev, self.max_jerk * dt)
        self.accel = _clamp_norm(self.accel, self.max_accel)

        new_vel = self.velocity + self.accel * dt
        new_pos = self.position + new_vel * dt

        # Check the whole move before committing it.
        if self._collides(env, new_pos):
            raise CollisionException(self.position.copy(), new_pos)

        self.velocity, self.position = new_vel, new_pos
        speed = np.linalg.norm(self.velocity)
        if speed > 1e-6:
            self.facing = self.velocity / speed

    def _collides(self, env, target=None, eps: float = 1e-9) -> bool:
        """True if the circle touches a wall, leaves bounds, or crosses one."""
        p0 = np.asarray(self.position, dtype=float)
        p1 = p0 if target is None else np.asarray(target, dtype=float)

        bounds = getattr(env, "bounds", self.bounds)
        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            r = self.radius
            low, high = np.minimum(p0, p1), np.maximum(p0, p1)
            if (np.any(low < [xmin + r, ymin + r])
                    or np.any(high > [xmax - r, ymax - r])):
                return True

        walls = np.asarray(env.walls)
        if len(walls):
            a, b = walls[:, 0], walls[:, 1]
            d, e = p1 - p0, b - a
            denom = _cross(d, e)
            ok = np.abs(denom) > eps
            safe = np.where(ok, denom, 1.0)
            t = _cross(a - p0, e) / safe
            u = _cross(a - p0, d) / safe
            if np.any(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
                return True  # centreline crosses a wall (catches tunneling)

        # Broad phase: sample the SDF along the move for circle clearance.
        move = float(np.linalg.norm(p1 - p0))
        n = int(max(1, min(8, np.ceil(move / max(self.radius, 1e-6)))))
        for s in np.linspace(0.0, 1.0, n + 1):
            point = p0 + s * (p1 - p0)
            if env.distance_at(point) < self.radius:
                return True
        return False

    # -- sensors -----------------------------------------------------------

    def _rays(self, env, angles, max_range: float, eps: float = 1e-9) -> np.ndarray:
        """Batch ray/wall intersection for every angle at once."""
        angles = np.atleast_1d(np.asarray(angles, dtype=float))
        if angles.size == 0:
            return np.zeros(0)

        c, s = np.cos(angles), np.sin(angles)
        fx, fy = self.facing
        dirs = np.stack([c * fx - s * fy, s * fx + c * fy], axis=1)

        walls = np.asarray(env.walls)
        if len(walls) == 0:
            return np.full(len(angles), float(max_range))

        a = walls[:, 0]
        e = walls[:, 1] - walls[:, 0]
        ao = a - self.position

        denom = dirs[:, 0:1] * e[None, :, 1] - dirs[:, 1:2] * e[None, :, 0]
        t_num = ao[None, :, 0] * e[None, :, 1] - ao[None, :, 1] * e[None, :, 0]
        u_num = ao[None, :, 0] * dirs[:, 1:2] - ao[None, :, 1] * dirs[:, 0:1]

        ok = np.abs(denom) > eps
        safe = np.where(ok, denom, 1.0)
        t, u = t_num / safe, u_num / safe
        hit = ok & (t >= 0) & (u >= -eps) & (u <= 1 + eps)

        best = np.where(hit, t, np.inf).min(axis=1)
        return np.where(np.isfinite(best), np.minimum(best, max_range), max_range)

    def ray(self, env, angle: float, max_range: float = 10.0,
            eps: float = 1e-9) -> float:
        """Distance to the first wall hit by a ray at ``angle`` from facing."""
        return float(self._rays(env, np.array([angle]), max_range, eps)[0])

    def scan(self, env, n_rays: int = 64, fov: float = 2 * np.pi,
             max_range: float = 10.0) -> np.ndarray:
        """Distances to walls for ``n_rays`` evenly spaced rays around facing."""
        angles = np.linspace(-fov / 2, fov / 2, n_rays, endpoint=False)
        return self._rays(env, angles, max_range)
