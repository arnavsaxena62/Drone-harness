import numpy as np


def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]) @ v


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _clamp_norm(v, limit):
    n = np.linalg.norm(v)
    return v if n <= limit or n == 0 else v * (limit / n)


def _dist_points_to_segments(pts, a, b):
    """pts: (K, 2), a and b: (S, 2) segment ends -> (K, S) distances"""
    ab = b - a
    denom = np.einsum("sj,sj->s", ab, ab)
    denom = np.where(denom == 0, 1.0, denom)  # zero length segments
    ap = pts[:, None, :] - a[None, :, :]  # (K, S, 2)
    t = np.clip(np.einsum("ksj,sj->ks", ap, ab) / denom, 0.0, 1.0)
    closest = a[None, :, :] + t[..., None] * ab[None, :, :]
    return np.linalg.norm(pts[:, None, :] - closest, axis=2)


class CollisionException(Exception):
    def __init__(self, start=None, end=None):
        self.start = start
        self.end = end
        super().__init__("agent collided with wall")


class Agent:
    def __init__(self, radius=0.15, max_accel=2.0, max_jerk=None, bounds=None):
        self.position = np.array([0.0, 0.0])
        self.velocity = np.array([0.0, 0.0])
        self.accel = np.array([0.0, 0.0])      # persists between ticks
        self.facing = np.array([1.0, 0.0])
        self.radius = radius
        self.max_accel = max_accel
        self.max_jerk = max_jerk
        self.bounds = bounds                  # (xmin, xmax, ymin, ymax) or None

    def algorithm(self, walls):
        """read sensors and change self.accel. Default: leave it alone."""
        pass

    # ---- called by the runner once per tick ----
    def step(self, walls, dt=0.05):
        prev = self.accel.copy()
        self.algorithm(walls)
        self.accel = np.asarray(self.accel, dtype=float)

        # limit how fast the command can change, then how big it can be
        if self.max_jerk is not None:
            self.accel = prev + _clamp_norm(self.accel - prev, self.max_jerk * dt)
        self.accel = _clamp_norm(self.accel, self.max_accel)

        new_vel = self.velocity + self.accel * dt
        new_pos = self.position + new_vel * dt

        # check the whole move before committing it
        if self._collides(walls, new_pos):
            raise CollisionException(self.position.copy(), new_pos)

        self.velocity, self.position = new_vel, new_pos
        speed = np.linalg.norm(self.velocity)
        if speed > 1e-6:
            self.facing = self.velocity / speed

    def _collides(self, walls, target=None, eps=1e-9):
        """
        walls:  (S, 2, 2) segments
        target: where the agent wants to move to. If None, checks the
                current position only.
        True if the agent (a circle of self.radius) touches any wall or
        leaves self.bounds, at the target or anywhere along the move.
        """
        p0 = np.asarray(self.position, dtype=float)
        p1 = p0 if target is None else np.asarray(target, dtype=float)

        # Environment edges act like walls even when no segments exist there.
        # A straight move over a convex rectangle reaches its extremes at the
        # endpoints, so checking both is enough to catch leaving the area.
        if self.bounds is not None:
            xmin, xmax, ymin, ymax = self.bounds
            r = self.radius
            low = np.minimum(p0, p1)
            high = np.maximum(p0, p1)
            if (np.any(low < [xmin + r, ymin + r])
                    or np.any(high > [xmax - r, ymax - r])):
                return True

        if len(walls) == 0:
            return False

        a, b = walls[:, 0], walls[:, 1]

        # 1. the move crosses a wall (catches tunneling)
        d, e = p1 - p0, b - a
        denom = _cross(d, e)
        ok = np.abs(denom) > eps
        safe = np.where(ok, denom, 1.0)
        t = _cross(a - p0, e) / safe
        u = _cross(a - p0, d) / safe
        if np.any(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
            return True

        # 2. no crossing, so the closest approach is at one of four endpoints:
        #    the move ends to the walls, and the wall ends to the move
        ends = np.stack([p0, p1])
        wall_ends = np.concatenate([a, b])
        move = np.stack([p0, p1])[None]  # (1, 2, 2)
        nearest = min(
            _dist_points_to_segments(ends, a, b).min(),
            _dist_points_to_segments(wall_ends, move[:, 0], move[:, 1]).min(),
        )
        return bool(nearest < self.radius)

    def ray(self, walls, angle, max_range=10.0, eps=1e-9):
        d = rotate(self.facing, angle)
        d = d / np.linalg.norm(d)

        a = walls[:, 0]
        e = walls[:, 1] - a
        ao = a - self.position

        denom = d[0] * e[:, 1] - d[1] * e[:, 0]
        t_num = ao[:, 0] * e[:, 1] - ao[:, 1] * e[:, 0]
        u_num = ao[:, 0] * d[1] - ao[:, 1] * d[0]

        ok = np.abs(denom) > eps
        safe = np.where(ok, denom, 1.0)
        t = t_num / safe
        u = u_num / safe

        hit = ok & (t >= 0) & (u >= -eps) & (u <= 1 + eps)
        if not hit.any():
            return max_range
        return min(t[hit].min(), max_range)

    def scan(self, walls, n_rays=64, fov=2 * np.pi, max_range=10.0):
        angles = np.linspace(-fov / 2, fov / 2, n_rays, endpoint=False)
        return np.array([self.ray(walls, ang, max_range) for ang in angles])