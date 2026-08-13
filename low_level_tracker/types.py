"""Shared types at the replaceable low-level controller seam."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import torch


@dataclass(frozen=True, slots=True)
class VehicleState:
    """Batched vehicle state; quaternions use scalar-first ``wxyz`` order."""

    position_w: torch.Tensor
    quaternion_wxyz: torch.Tensor
    linear_velocity_b: torch.Tensor
    angular_velocity_b: torch.Tensor


@dataclass(frozen=True, slots=True)
class TrackingReference:
    """Batched world-frame pose reference."""

    position_w: torch.Tensor
    quaternion_wxyz: torch.Tensor


@runtime_checkable
class LowLevelController(Protocol):
    """Interface implemented by every controller under comparison."""

    num_envs: int
    device: torch.device

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Reset state for all or selected environments."""

    def step(
        self,
        state: VehicleState,
        reference: TrackingReference,
    ) -> torch.Tensor:
        """Return normalized canonical body wrench ``[N, 6]``."""
