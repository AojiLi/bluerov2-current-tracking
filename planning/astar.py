"""Deterministic two-dimensional A* planning for static AABB maps."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import count
from typing import Sequence

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class AStarPlannerConfig:
    """Clearance and discretization settings for the static planner."""

    resolution: float = 0.05
    vehicle_radius: float = 0.38
    safety_margin: float = 0.12
    max_waypoint_spacing: float = 0.75
    boundary_padding: float = 0.25


def _as_numpy(value, *, dtype) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _validate_config(config: AStarPlannerConfig) -> None:
    if config.resolution <= 0.0:
        raise ValueError("resolution must be positive")
    if config.vehicle_radius <= 0.0:
        raise ValueError("vehicle_radius must be positive")
    if config.safety_margin < 0.0:
        raise ValueError("safety_margin must be non-negative")
    if config.max_waypoint_spacing <= 0.0:
        raise ValueError("max_waypoint_spacing must be positive")
    if config.boundary_padding <= 0.0:
        raise ValueError("boundary_padding must be positive")


def _clearance_squared(
    points: np.ndarray,
    centers: np.ndarray,
    half_extents: np.ndarray,
) -> np.ndarray:
    delta = np.maximum(
        np.abs(points[:, None, :] - centers[None, :, :])
        - half_extents[None, :, :],
        0.0,
    )
    return np.sum(delta * delta, axis=-1)


def _segment_is_free(
    start: np.ndarray,
    end: np.ndarray,
    centers: np.ndarray,
    half_extents: np.ndarray,
    inflation_radius: float,
    sample_spacing: float,
) -> bool:
    if centers.shape[0] == 0:
        return True
    distance = float(np.linalg.norm(end - start))
    sample_count = max(2, int(math.ceil(distance / sample_spacing)) + 1)
    alpha = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)[:, None]
    points = start[None, :] * (1.0 - alpha) + end[None, :] * alpha
    return not bool(
        np.any(
            _clearance_squared(points, centers, half_extents)
            <= inflation_radius * inflation_radius
        )
    )


def _smooth_path(
    path: np.ndarray,
    centers: np.ndarray,
    half_extents: np.ndarray,
    inflation_radius: float,
    resolution: float,
) -> np.ndarray:
    if path.shape[0] <= 2:
        return path
    smoothed = [path[0]]
    anchor = 0
    while anchor < path.shape[0] - 1:
        candidate = path.shape[0] - 1
        while candidate > anchor + 1 and not _segment_is_free(
            path[anchor],
            path[candidate],
            centers,
            half_extents,
            inflation_radius,
            0.25 * resolution,
        ):
            candidate -= 1
        smoothed.append(path[candidate])
        anchor = candidate
    return np.asarray(smoothed)


def _densify_path(path: np.ndarray, max_spacing: float) -> np.ndarray:
    dense = [path[0]]
    for start, end in zip(path[:-1], path[1:]):
        segment_count = max(
            1,
            int(math.ceil(float(np.linalg.norm(end - start)) / max_spacing)),
        )
        for segment_id in range(1, segment_count + 1):
            dense.append(start + (end - start) * (segment_id / segment_count))
    return np.asarray(dense)


def plan_astar_path(
    start_xy: np.ndarray | torch.Tensor | Sequence[float],
    goal_xy: np.ndarray | torch.Tensor | Sequence[float],
    obstacle_centers: np.ndarray | torch.Tensor,
    obstacle_half_extents: np.ndarray | torch.Tensor,
    obstacle_active: np.ndarray | torch.Tensor | None = None,
    *,
    config: AStarPlannerConfig = AStarPlannerConfig(),
    bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Return a collision-free XY waypoint path.

    Obstacles are axis-aligned boxes. Only their XY dimensions are used. The
    returned ``float32`` path includes the exact requested start and goal.
    """

    _validate_config(config)
    start = _as_numpy(start_xy, dtype=np.float64)
    goal = _as_numpy(goal_xy, dtype=np.float64)
    centers = _as_numpy(obstacle_centers, dtype=np.float64)
    half_extents = _as_numpy(obstacle_half_extents, dtype=np.float64)
    if start.shape != (2,) or goal.shape != (2,):
        raise ValueError("start_xy and goal_xy must have shape [2]")
    if centers.ndim != 2 or centers.shape[1] < 2:
        raise ValueError("obstacle_centers must have shape [B, >=2]")
    if half_extents.shape != centers.shape:
        raise ValueError("obstacle_half_extents must match obstacle_centers")
    if np.any(half_extents <= 0.0):
        raise ValueError("obstacle_half_extents must be positive")

    if obstacle_active is None:
        active = np.ones(centers.shape[0], dtype=bool)
    else:
        active = _as_numpy(obstacle_active, dtype=bool)
        if active.shape != (centers.shape[0],):
            raise ValueError("obstacle_active must have shape [B]")
    centers_xy = centers[active, :2]
    half_extents_xy = half_extents[active, :2]
    inflation = (
        config.vehicle_radius
        + config.safety_margin
        + 0.25 * config.resolution
    )

    if bounds is None:
        x_values = np.concatenate((start[:1], goal[:1]))
        y_values = np.concatenate((start[1:], goal[1:]))
        if centers_xy.shape[0]:
            x_values = np.concatenate(
                (
                    x_values,
                    centers_xy[:, 0] - half_extents_xy[:, 0] - inflation,
                    centers_xy[:, 0] + half_extents_xy[:, 0] + inflation,
                )
            )
            y_values = np.concatenate(
                (
                    y_values,
                    centers_xy[:, 1] - half_extents_xy[:, 1] - inflation,
                    centers_xy[:, 1] + half_extents_xy[:, 1] + inflation,
                )
            )
        bounds = (
            float(np.min(x_values) - config.boundary_padding),
            float(np.max(x_values) + config.boundary_padding),
            float(np.min(y_values) - config.boundary_padding),
            float(np.max(y_values) + config.boundary_padding),
        )

    min_x, max_x, min_y, max_y = bounds
    if min_x >= max_x or min_y >= max_y:
        raise ValueError("planning bounds must have positive area")
    if not (min_x <= start[0] <= max_x and min_y <= start[1] <= max_y):
        raise ValueError("start_xy lies outside the planning bounds")
    if not (min_x <= goal[0] <= max_x and min_y <= goal[1] <= max_y):
        raise ValueError("goal_xy lies outside the planning bounds")

    min_x = math.floor(min_x / config.resolution) * config.resolution
    max_x = math.ceil(max_x / config.resolution) * config.resolution
    min_y = math.floor(min_y / config.resolution) * config.resolution
    max_y = math.ceil(max_y / config.resolution) * config.resolution
    xs = np.arange(min_x, max_x + 0.5 * config.resolution, config.resolution)
    ys = np.arange(min_y, max_y + 0.5 * config.resolution, config.resolution)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    grid_points = np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1)
    if centers_xy.shape[0]:
        occupied = np.any(
            _clearance_squared(grid_points, centers_xy, half_extents_xy)
            <= inflation * inflation,
            axis=1,
        ).reshape(grid_x.shape)
    else:
        occupied = np.zeros(grid_x.shape, dtype=bool)

    def grid_index(point: np.ndarray) -> tuple[int, int]:
        return (
            int(round((point[0] - min_x) / config.resolution)),
            int(round((point[1] - min_y) / config.resolution)),
        )

    start_index = grid_index(start)
    goal_index = grid_index(goal)
    if occupied[start_index]:
        raise ValueError("start_xy is inside an inflated obstacle")
    if occupied[goal_index]:
        raise ValueError("goal_xy is inside an inflated obstacle")

    neighbors = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )
    scores = np.full(occupied.shape, np.inf, dtype=np.float64)
    parent_x = np.full(occupied.shape, -1, dtype=np.int32)
    parent_y = np.full(occupied.shape, -1, dtype=np.int32)
    closed = np.zeros(occupied.shape, dtype=bool)
    scores[start_index] = 0.0
    tie_breaker = count()
    frontier = [
        (
            math.hypot(
                goal_index[0] - start_index[0],
                goal_index[1] - start_index[1],
            ),
            next(tie_breaker),
            start_index,
        )
    ]

    found = False
    while frontier:
        _, _, current = heapq.heappop(frontier)
        if closed[current]:
            continue
        if current == goal_index:
            found = True
            break
        closed[current] = True
        for dx, dy, cost in neighbors:
            neighbor = (current[0] + dx, current[1] + dy)
            if not (
                0 <= neighbor[0] < occupied.shape[0]
                and 0 <= neighbor[1] < occupied.shape[1]
            ):
                continue
            if occupied[neighbor] or closed[neighbor]:
                continue
            if dx and dy and (
                occupied[current[0] + dx, current[1]]
                or occupied[current[0], current[1] + dy]
            ):
                continue
            candidate_score = scores[current] + cost
            if candidate_score >= scores[neighbor]:
                continue
            scores[neighbor] = candidate_score
            parent_x[neighbor], parent_y[neighbor] = current
            heuristic = math.hypot(
                goal_index[0] - neighbor[0],
                goal_index[1] - neighbor[1],
            )
            heapq.heappush(
                frontier,
                (candidate_score + heuristic, next(tie_breaker), neighbor),
            )

    if not found:
        raise RuntimeError("A* could not find a path within the planning bounds")

    index_path = [goal_index]
    while index_path[-1] != start_index:
        current = index_path[-1]
        parent = (int(parent_x[current]), int(parent_y[current]))
        if parent[0] < 0 or parent[1] < 0:
            raise RuntimeError("A* parent chain is incomplete")
        index_path.append(parent)
    index_path.reverse()
    grid_path = np.asarray([(xs[x], ys[y]) for x, y in index_path])
    grid_path[0] = start
    grid_path[-1] = goal
    path = _densify_path(
        _smooth_path(
            grid_path,
            centers_xy,
            half_extents_xy,
            inflation,
            config.resolution,
        ),
        config.max_waypoint_spacing,
    )
    path[0] = start
    path[-1] = goal
    return path.astype(np.float32)


def path_length(path: np.ndarray | torch.Tensor) -> float:
    """Return the Euclidean length of a two- or three-dimensional polyline."""

    points = _as_numpy(path, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError("path must have shape [P, D] with P >= 2")
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
