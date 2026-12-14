import numpy as np

from .agent import Agent, rotate


class Wanderer(Agent):
    """Agent that avoids walls with sensor rays and steers toward ``self.goal``."""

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
        avoidance = rotate(push_local, heading)

        # Desired heading: toward the goal when one is set, else keep wandering.
        if self.goal is None:
            forward = self.facing
            goal_dist = np.inf
        else:
            to_goal = np.asarray(self.goal, dtype=float) - self.position
            goal_dist = float(np.linalg.norm(to_goal))
            forward = to_goal / goal_dist if goal_dist > 1e-9 else np.zeros(2)

        # Blend goal attraction with wall avoidance; near walls the push dominates.
        steer = forward + avoidance
        steer_norm = float(np.linalg.norm(steer))
        if steer_norm > 1e-9:
            steer = steer / steer_norm
        elif goal_dist > 1e-9:
            steer = forward
        else:
            steer = np.zeros(2)

        # Ease off the throttle on approach so it settles at the goal instead
        # of oscillating around it. With no goal it just holds cruise speed.
        speed = self.cruise_speed
        if np.isfinite(goal_dist):
            speed *= min(1.0, goal_dist / self.sense_range)

        self.accel = steer * speed - self.velocity
