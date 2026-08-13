from __future__ import annotations

import numpy as np
import torch

from low_level_tracker import (
    BatchedPathTracker,
    BatchedWaypointFollower,
    IsaacLabActionAdapter,
    PathBatch,
    TrackingReference,
    VehicleState,
    WaypointPIConfig,
    WaypointPIController,
)


def _state(position: torch.Tensor) -> VehicleState:
    count = position.shape[0]
    return VehicleState(
        position_w=position,
        quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count),
        linear_velocity_b=torch.zeros((count, 3)),
        angular_velocity_b=torch.zeros((count, 3)),
    )


def test_controller_outputs_canonical_wrench_then_shared_isaac_signs() -> None:
    controller = WaypointPIController(1, 1.0 / 60.0, device="cpu")
    state = _state(torch.tensor([[0.0, 0.0, 8.0]]))
    reference = TrackingReference(
        position_w=torch.tensor([[1.0, 0.0, 8.0]]),
        quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    )

    canonical = controller.step(state, reference)
    assert canonical.shape == (1, 6)
    assert canonical[0, 0] > 0.0
    torch.testing.assert_close(canonical[0, 1:], torch.zeros(5))

    isaac_action = IsaacLabActionAdapter(device="cpu")(canonical)
    assert isaac_action[0, 0] < 0.0


def test_horizontal_integral_clamps_and_partial_reset_is_local() -> None:
    config = WaypointPIConfig(
        horizontal_integral_gain=0.275,
        horizontal_integral_action_limit=0.35,
    )
    controller = WaypointPIController(2, 1.0, device="cpu", config=config)
    state = _state(torch.tensor([[0.0, 0.0, 8.0]] * 2))
    reference = TrackingReference(
        position_w=torch.tensor([[4.0, 0.0, 8.0]] * 2),
        quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
    )

    for _ in range(10):
        controller.step(state, reference)
    action_norm = config.horizontal_integral_gain * torch.linalg.vector_norm(
        controller.horizontal_velocity_error_integral_w, dim=-1
    )
    torch.testing.assert_close(action_norm, torch.full((2,), 0.35))

    controller.reset([1])
    assert torch.any(controller.horizontal_velocity_error_integral_w[0] != 0.0)
    torch.testing.assert_close(
        controller.horizontal_velocity_error_integral_w[1], torch.zeros(2)
    )


def test_classical_pi_anti_windup_pauses_and_then_unwinds() -> None:
    simulator_mixer = torch.tensor(
        [
            [-1.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            [-1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, -1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, -1.0, -1.0, 0.0],
        ]
    )
    canonical_mixer = simulator_mixer * torch.tensor(
        [-1.0, -1.0, 1.0, -1.0, -1.0, -1.0]
    )
    config = WaypointPIConfig(
        horizontal_integral_gain=0.5,
        horizontal_integral_action_limit=0.75,
        saturation_aware_integral=True,
    )
    controller = WaypointPIController(
        1,
        0.1,
        device="cpu",
        config=config,
        action_to_motor_mixer=canonical_mixer,
    )
    controller.horizontal_velocity_error_integral_w[:] = 0.4
    controller.previous_wrench[:, :2] = 1.0
    reference = TrackingReference(
        position_w=torch.tensor([[4.0, 4.0, 8.0]]),
        quaternion_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    )

    controller.step(_state(torch.tensor([[0.0, 0.0, 8.0]])), reference)
    assert controller.integral_gate[0, :2].tolist() == [False, False]
    torch.testing.assert_close(
        controller.horizontal_velocity_error_integral_w,
        torch.full((1, 2), 0.4),
    )

    reverse_reference = TrackingReference(
        position_w=torch.tensor([[-4.0, -4.0, 8.0]]),
        quaternion_wxyz=reference.quaternion_wxyz,
    )
    controller.previous_wrench[:, :2] = -1.0
    controller.step(_state(torch.tensor([[0.0, 0.0, 8.0]])), reverse_reference)
    assert controller.integral_gate[0, :2].tolist() == [True, True]
    assert torch.all(controller.horizontal_velocity_error_integral_w < 0.4)


def test_common_follower_and_pipeline_advance_waypoints() -> None:
    paths = PathBatch.from_paths(
        [
            torch.tensor(
                [[0.0, 0.0, 8.0], [1.0, 0.0, 8.0], [2.0, 0.0, 8.0]]
            )
        ]
    )
    follower = BatchedWaypointFollower(paths, [0], waypoint_tolerance=0.20)
    controller = WaypointPIController(1, 1.0 / 60.0, device="cpu")
    tracker = BatchedPathTracker(follower, controller)

    action = tracker.step(
        _state(torch.tensor([[1.0, 0.0, 8.0]])),
        env_origins=torch.zeros((1, 3)),
    )

    assert follower.waypoint_indices.tolist() == [2]
    assert action[0, 0] > 0.0
    assert paths.lengths[0].item() == 2.0


def test_quaternion_rotation_keeps_controller_frame_consistent() -> None:
    half_angle = np.pi / 4.0
    state = VehicleState(
        position_w=torch.tensor([[0.0, 0.0, 8.0]]),
        quaternion_wxyz=torch.tensor(
            [[np.cos(half_angle), 0.0, 0.0, np.sin(half_angle)]],
            dtype=torch.float32,
        ),
        linear_velocity_b=torch.zeros((1, 3)),
        angular_velocity_b=torch.zeros((1, 3)),
    )
    reference = TrackingReference(
        position_w=torch.tensor([[1.0, 0.0, 8.0]]),
        quaternion_wxyz=state.quaternion_wxyz.clone(),
    )
    action = WaypointPIController(1, 1.0 / 60.0, device="cpu").step(
        state, reference
    )

    assert action[0, 1] < 0.0
    torch.testing.assert_close(
        action[0, 3:], torch.zeros(3), atol=1.0e-6, rtol=0.0
    )
