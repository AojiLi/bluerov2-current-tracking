"""Composition of common path following and a replaceable controller."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from .path_follower import BatchedWaypointFollower
from .types import LowLevelController, VehicleState


class BatchedPathTracker:
    """Track common paths through a replaceable low-level controller seam."""

    def __init__(
        self,
        follower: BatchedWaypointFollower,
        controller: LowLevelController,
        *,
        action_adapter: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if follower.num_envs != controller.num_envs:
            raise ValueError("follower and controller num_envs must match")
        self.follower = follower
        self.controller = controller
        self.action_adapter = action_adapter

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        self.follower.reset(env_ids)
        self.controller.reset(env_ids)

    def bind_paths(
        self,
        path_ids: torch.Tensor | Sequence[int],
        env_ids: torch.Tensor | Sequence[int] | None = None,
    ) -> None:
        self.follower.bind_paths(path_ids, env_ids)
        self.controller.reset(env_ids)

    def step(self, state: VehicleState, env_origins: torch.Tensor) -> torch.Tensor:
        reference = self.follower.next_reference(state.position_w, env_origins)
        wrench = self.controller.step(state, reference)
        if self.action_adapter is not None:
            wrench = self.action_adapter(wrench)
        return wrench
