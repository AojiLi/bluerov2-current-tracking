"""GPU-friendly waypoint progression shared by all low-level controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .types import TrackingReference


@dataclass(frozen=True, slots=True)
class PathBatch:
    """Padded local-frame paths and their true lengths."""

    points_local: torch.Tensor
    point_counts: torch.Tensor
    lengths: torch.Tensor

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[torch.Tensor],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> "PathBatch":
        if not paths:
            raise ValueError("paths must contain at least one path")
        converted = [torch.as_tensor(path, device=device, dtype=dtype) for path in paths]
        if any(path.ndim != 2 or path.shape[0] < 2 or path.shape[1] != 3 for path in converted):
            raise ValueError("each path must have shape [P, 3] with P >= 2")
        if any(not bool(torch.isfinite(path).all()) for path in converted):
            raise ValueError("path points must be finite")

        counts = torch.tensor(
            [path.shape[0] for path in converted],
            device=converted[0].device,
            dtype=torch.long,
        )
        maximum_points = int(counts.max().item())
        padded = torch.empty(
            (len(converted), maximum_points, 3),
            device=converted[0].device,
            dtype=dtype,
        )
        lengths = torch.empty(len(converted), device=converted[0].device, dtype=dtype)
        for path_id, path in enumerate(converted):
            padded[path_id, : path.shape[0]] = path
            padded[path_id, path.shape[0] :] = path[-1]
            lengths[path_id] = torch.linalg.vector_norm(
                path[1:] - path[:-1], dim=-1
            ).sum()
        return cls(padded, counts, lengths)


class BatchedWaypointFollower:
    """Select the common waypoint reference used for controller comparisons."""

    def __init__(
        self,
        paths: PathBatch,
        path_ids: torch.Tensor | Sequence[int],
        *,
        waypoint_tolerance: float = 0.20,
    ) -> None:
        if waypoint_tolerance <= 0.0:
            raise ValueError("waypoint_tolerance must be positive")
        self.paths = paths
        self.device = paths.points_local.device
        self.waypoint_tolerance = waypoint_tolerance
        ids = torch.as_tensor(path_ids, device=self.device, dtype=torch.long)
        if ids.ndim != 1 or ids.numel() == 0:
            raise ValueError("path_ids must be a non-empty one-dimensional sequence")
        self.num_envs = ids.numel()
        self.path_ids = torch.empty_like(ids)
        self.waypoint_indices = torch.ones_like(ids)
        self.bind_paths(ids)

    def bind_paths(
        self,
        path_ids: torch.Tensor | Sequence[int],
        env_ids: torch.Tensor | Sequence[int] | None = None,
    ) -> None:
        ids = torch.as_tensor(path_ids, device=self.device, dtype=torch.long)
        if env_ids is None:
            env_ids_tensor = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.shape != env_ids_tensor.shape:
            raise ValueError("path_ids must match env_ids shape")
        if bool(torch.any((ids < 0) | (ids >= self.paths.points_local.shape[0]))):
            raise ValueError("path_ids contain an unavailable path")
        self.path_ids[env_ids_tensor] = ids
        self.waypoint_indices[env_ids_tensor] = 1

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.waypoint_indices[env_ids] = 1

    def next_reference(
        self,
        positions_w: torch.Tensor,
        env_origins: torch.Tensor,
    ) -> TrackingReference:
        if positions_w.shape != (self.num_envs, 3):
            raise ValueError("positions_w must have shape [num_envs, 3]")
        if env_origins.shape != positions_w.shape:
            raise ValueError("env_origins must match positions_w")
        positions_local = positions_w - env_origins
        last_indices = self.paths.point_counts[self.path_ids] - 1

        # A fixed iteration count avoids GPU synchronization in the hot path.
        for _ in range(self.paths.points_local.shape[1]):
            targets = self.paths.points_local[
                self.path_ids, self.waypoint_indices
            ]
            distance = torch.linalg.vector_norm(
                targets - positions_local, dim=-1
            )
            advance = (distance <= self.waypoint_tolerance) & (
                self.waypoint_indices < last_indices
            )
            self.waypoint_indices += advance.to(torch.long)

        target_positions_w = (
            self.paths.points_local[self.path_ids, self.waypoint_indices]
            + env_origins
        )
        target_attitudes = torch.zeros(
            (self.num_envs, 4),
            device=self.device,
            dtype=self.paths.points_local.dtype,
        )
        target_attitudes[:, 0] = 1.0
        return TrackingReference(target_positions_w, target_attitudes)

    @property
    def active_path_lengths(self) -> torch.Tensor:
        return self.paths.lengths[self.path_ids]
