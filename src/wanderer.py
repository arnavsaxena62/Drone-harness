import numpy as np

from .agent import Agent, rotate


class Wanderer(Agent):
    def __init__(self, cell=1.0, n_rays=16, **kwargs):
        super().__init__(**kwargs)
        self.n_rays = n_rays
        self.sense_range = 3.0 * cell  # how far it looks
        self.cruise_speed = 1.0 * cell  # speed it tries to hold

    def algorithm(self, walls):
        # same angles scan() uses, relative to facing
        angles = np.linspace(-np.pi, np.pi, self.n_rays, endpoint=False)
        dist = self.scan(walls, self.n_rays, max_range=self.sense_range)

        # 0 = nothing in range, 1 = touching
        closeness = 1.0 - dist / self.sense_range

        # each ray pushes the drone away from where it points
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        push_local = -(closeness[:, None] * dirs).sum(axis=0)

        # rotate from facing frame into world frame
        heading = np.arctan2(self.facing[1], self.facing[0])
        push = rotate(push_local, heading)

        # accelerate along facing until cruise speed is reached
        speed = np.linalg.norm(self.velocity)
        cruise = self.facing * (self.cruise_speed - speed)

        self.accel = cruise + self.max_accel * push
