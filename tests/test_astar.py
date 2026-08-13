from __future__ import annotations

import numpy as np
import pytest

from planning import AStarPlannerConfig, path_length, plan_astar_path


CONFIG = AStarPlannerConfig(
    resolution=0.05,
    vehicle_radius=0.38,
    safety_margin=0.02,
    max_waypoint_spacing=0.75,
)


def test_straight_path_without_obstacles() -> None:
    path = plan_astar_path(
        (0.0, 0.0),
        (4.0, 0.0),
        np.zeros((0, 3), dtype=np.float32),
        np.zeros((0, 3), dtype=np.float32),
        config=CONFIG,
        bounds=(0.0, 4.0, -1.0, 1.0),
    )

    np.testing.assert_allclose(path[0], (0.0, 0.0))
    np.testing.assert_allclose(path[-1], (4.0, 0.0))
    np.testing.assert_allclose(path[:, 1], 0.0, atol=1.0e-6)
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) <= 0.750001
    assert path_length(path) == pytest.approx(4.0)


def test_path_avoids_inflated_box() -> None:
    path = plan_astar_path(
        (0.0, 0.0),
        (4.0, 0.0),
        np.array([[2.0, 0.0, 8.0]], dtype=np.float32),
        np.array([[0.25, 0.50, 1.0]], dtype=np.float32),
        config=CONFIG,
        bounds=(0.0, 4.0, -2.0, 2.0),
    )

    assert np.max(np.abs(path[:, 1])) > 0.50
    np.testing.assert_allclose(path[[0, -1]], ((0.0, 0.0), (4.0, 0.0)))


def test_rejects_occupied_start() -> None:
    with pytest.raises(ValueError, match="start_xy is inside"):
        plan_astar_path(
            (0.0, 0.0),
            (1.0, 0.0),
            np.array([[0.0, 0.0, 8.0]], dtype=np.float32),
            np.array([[0.1, 0.1, 1.0]], dtype=np.float32),
            config=CONFIG,
            bounds=(-1.0, 2.0, -1.0, 1.0),
        )
