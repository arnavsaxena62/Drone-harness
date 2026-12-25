"""MCTS configuration types and rollout policy protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MCTSHyperparams:
    """Hyperparameters for Monte Carlo Tree Search.

    Attributes:
        n_sims: Number of simulations to run (must be > 0).
        ucb_c: UCB1 exploration constant (must be >= 0).
        max_depth: Maximum expansion depth cap (must be >= 5).
    """

    n_sims: int = 1000
    ucb_c: float = 1.4
    max_depth: int = 200

    def __post_init__(self) -> None:
        if self.n_sims <= 0:
            raise ValueError("n_sims must be > 0")
        if self.ucb_c < 0:
            raise ValueError("ucb_c must be >= 0")
        if self.max_depth < 5:
            raise ValueError("max_depth must be >= 5")


class RolloutPolicy(Protocol):
    """Duck-typed interface for a rollout policy.

    Implementations provide ``actions_for_state(state)`` so that both
    the simulator and planner can invoke rollouts without coupling to
    concrete classes.
    """

    def actions_for_state(self, state: object) -> list[int | None]: ...


__all__: list[str] = ["MCTSHyperparams", "RolloutPolicy"]
