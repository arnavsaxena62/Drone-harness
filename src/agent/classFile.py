import numpy as np


def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]) @ v


class Agent:
    def __init__(self):
        self.position = np.array([0.0, 0.0])
        self.velocity = np.array([0.0, 0.0])
        self.facing = np.array([1.0, 0.0])  # last known direction, used when velocity is zero

    def _forward(self):
        speed = np.linalg.norm(self.velocity)
        if speed > 1e-6:
            self.facing = self.velocity / speed
        return self.facing

    def ray(self, walls, angle, max_range=10.0, eps=1e-9):
        """
        walls: (S, 2, 2) array of segments
        angle: radians, relative to the facing direction
        returns distance to the nearest wall, or max_range if nothing is hit
        """
        d = rotate(self._forward(), angle)
        d = d / np.linalg.norm(d)

        a = walls[:, 0]            # (S, 2) segment starts
        e = walls[:, 1] - a        # (S, 2) segment directions
        ao = a - self.position     # (S, 2)

        # solve position + t*d = a + u*e with 2D cross products
        denom = d[0] * e[:, 1] - d[1] * e[:, 0]
        t_num = ao[:, 0] * e[:, 1] - ao[:, 1] * e[:, 0]
        u_num = ao[:, 0] * d[1] - ao[:, 1] * d[0]

        ok = np.abs(denom) > eps   # skip parallel walls
        safe = np.where(ok, denom, 1.0)
        t = t_num / safe
        u = u_num / safe

        hit = ok & (t >= 0) & (u >= -eps) & (u <= 1 + eps)
        if not hit.any():
            return max_range
        return min(t[hit].min(), max_range)

    def scan(self, walls, n_rays=64, fov=2 * np.pi, max_range=10.0):
        """all rays at once, returns (n_rays,) distances"""
        angles = np.linspace(-fov / 2, fov / 2, n_rays, endpoint=False)
        return np.array([self.ray(walls, ang, max_range) for ang in angles])