"""Reactive agent that avoids walls using sensors and steers toward a goal."""

from __future__ import annotations

import numpy as np

from .agent import Agent, rotate


class Wanderer(Agent):
    """Agent that avoids walls with sensor rays and steers toward ``self.goal``."""

    def __init__(self, cell: float = 1.0, n_rays: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.n_rays = n_rays
        # Precomputed once instead of rebuilt on every tick.
        self.angles = np.linspace(-np.pi, np.pi, n_rays, endpoint=False)
        self._ray_dirs = np.stack([np.cos(self.angles), np.sin(self.angles)], axis=1)
        self.sense_range = 3.0 * cell
        self.cruise_speed = 1.0 * cell

    def algorithm(self, env) -> None:
        # Batched ray distances -> repulsion in the agent's facing frame.
        dist = self.scan(env, self.n_rays, max_range=self.sense_range)
        closeness = 1.0 - dist / self.sense_range
        push_local = -(closeness[:, None] * self._ray_dirs).sum(axis=0)

        heading = np.arctan2(self.facing[1], self.facing[0])
        avoidance = rotate(push_local, heading)

        # Smooth SDF gradient gives a stable, continuous push near walls.
        wall_dist = env.distance_at(self.position)
        near = float(np.clip(1.0 - max(wall_dist, 0.0) / self.sense_range, 0.0, 1.0))
        avoidance = avoidance + env.gradient_at(self.position) * near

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

        # Ease off the throttle on approach so it settles at the goal.
        speed = self.cruise_speed
        if np.isfinite(goal_dist):
            speed *= min(1.0, goal_dist / self.sense_range)

        self.accel = steer * speed - self.velocity
