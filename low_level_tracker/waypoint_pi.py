"""Classical batched PI pose tracker producing canonical body wrench."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch

from .anti_windup import motor_saturation_residual
from .types import TrackingReference, VehicleState


@dataclass(frozen=True, slots=True)
class WaypointPIConfig:
    cruise_speed: float = 0.70
    position_to_speed_gain: float = 2.0
    velocity_gain_xy: float = 0.55
    horizontal_integral_gain: float = 0.0
    horizontal_integral_action_limit: float = 0.0
    velocity_gain_z: float = 0.55
    vertical_integral_gain: float = 0.15
    vertical_integral_limit: float = 2.0
    attitude_gain: float = 1.2
    attitude_integral_gain: float = 0.30
    attitude_integral_limit: float = 2.0
    angular_velocity_gain: float = 0.30
    max_force_action: float = 0.75
    max_torque_action: float = 1.00
    saturation_aware_integral: bool = False
    anti_windup_motor_margin: float = 1.0e-3


def quat_rotate_inverse(quaternions: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    vector_part = -quaternions[..., 1:]
    cross = 2.0 * torch.cross(vector_part, vectors, dim=-1)
    return vectors + quaternions[..., :1] * cross + torch.cross(
        vector_part, cross, dim=-1
    )


def quat_rotate(quaternions: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    vector_part = quaternions[..., 1:]
    cross = 2.0 * torch.cross(vector_part, vectors, dim=-1)
    return vectors + quaternions[..., :1] * cross + torch.cross(
        vector_part, cross, dim=-1
    )


def _quat_conjugate(quaternions: torch.Tensor) -> torch.Tensor:
    result = quaternions.clone()
    result[..., 1:] *= -1.0
    return result


def _quat_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lv = left[..., :1], left[..., 1:]
    rw, rv = right[..., :1], right[..., 1:]
    scalar = lw * rw - torch.sum(lv * rv, dim=-1, keepdim=True)
    vector = lw * rv + rw * lv + torch.cross(lv, rv, dim=-1)
    return torch.cat((scalar, vector), dim=-1)


class WaypointPIController:
    """P/PI velocity, depth and attitude controller."""

    def __init__(
        self,
        num_envs: int,
        step_dt: float,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
        config: WaypointPIConfig = WaypointPIConfig(),
        action_to_motor_mixer: torch.Tensor | None = None,
    ) -> None:
        if num_envs <= 0 or step_dt <= 0.0:
            raise ValueError("num_envs and step_dt must be positive")
        values = tuple(config.__dict__.values()) if hasattr(config, "__dict__") else (
            config.cruise_speed,
            config.position_to_speed_gain,
            config.velocity_gain_xy,
            config.horizontal_integral_gain,
            config.horizontal_integral_action_limit,
            config.velocity_gain_z,
            config.vertical_integral_gain,
            config.vertical_integral_limit,
            config.attitude_gain,
            config.attitude_integral_gain,
            config.attitude_integral_limit,
            config.angular_velocity_gain,
            config.max_force_action,
            config.max_torque_action,
            config.anti_windup_motor_margin,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("controller settings must be finite and non-negative")
        if config.cruise_speed == 0.0 or config.max_force_action == 0.0 or config.max_torque_action == 0.0:
            raise ValueError("speed and action limits must be positive")
        if (config.horizontal_integral_gain == 0.0) != (
            config.horizontal_integral_action_limit == 0.0
        ):
            raise ValueError(
                "horizontal integral gain and action limit must both be zero or positive"
            )
        if config.anti_windup_motor_margin >= 1.0:
            raise ValueError("anti_windup_motor_margin must be less than one")
        if config.saturation_aware_integral:
            if action_to_motor_mixer is None:
                raise ValueError(
                    "saturation-aware PI requires an action-to-motor mixer"
                )
            action_to_motor_mixer = torch.as_tensor(
                action_to_motor_mixer, device=device, dtype=dtype
            )
            if (
                action_to_motor_mixer.ndim != 2
                or action_to_motor_mixer.shape[1] != 6
                or not bool(torch.isfinite(action_to_motor_mixer).all())
            ):
                raise ValueError("action-to-motor mixer must be finite with shape [M, 6]")

        self.num_envs = num_envs
        self.step_dt = step_dt
        self.device = torch.device(device)
        self.dtype = dtype
        self.config = config
        self.action_to_motor_mixer = action_to_motor_mixer
        self.horizontal_velocity_error_integral_w = torch.zeros(
            (num_envs, 2), device=self.device, dtype=dtype
        )
        self.vertical_error_integral = torch.zeros(
            num_envs, device=self.device, dtype=dtype
        )
        self.attitude_error_integral = torch.zeros(
            (num_envs, 3), device=self.device, dtype=dtype
        )
        self.previous_wrench = torch.zeros(
            (num_envs, 6), device=self.device, dtype=dtype
        )
        self.integral_gate = torch.ones(
            (num_envs, 6), device=self.device, dtype=torch.bool
        )

    def reset(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.horizontal_velocity_error_integral_w[env_ids] = 0.0
        self.vertical_error_integral[env_ids] = 0.0
        self.attitude_error_integral[env_ids] = 0.0
        self.previous_wrench[env_ids] = 0.0
        self.integral_gate[env_ids] = True

    def step(
        self,
        state: VehicleState,
        reference: TrackingReference,
    ) -> torch.Tensor:
        expected_vector_shape = (self.num_envs, 3)
        if (
            state.position_w.shape != expected_vector_shape
            or state.linear_velocity_b.shape != expected_vector_shape
            or state.angular_velocity_b.shape != expected_vector_shape
            or reference.position_w.shape != expected_vector_shape
            or state.quaternion_wxyz.shape != (self.num_envs, 4)
            or reference.quaternion_wxyz.shape != (self.num_envs, 4)
        ):
            raise ValueError("state and reference batch shapes do not match num_envs")

        position_error_w = reference.position_w - state.position_w
        distance = torch.linalg.vector_norm(
            position_error_w, dim=-1, keepdim=True
        )
        desired_speed = torch.clamp(
            self.config.position_to_speed_gain * distance,
            max=self.config.cruise_speed,
        )
        desired_velocity_w = (
            position_error_w * desired_speed / distance.clamp_min(1.0e-6)
        )
        desired_velocity_b = quat_rotate_inverse(
            state.quaternion_wxyz, desired_velocity_w
        )
        velocity_error_b = desired_velocity_b - state.linear_velocity_b

        linear_velocity_w = quat_rotate(
            state.quaternion_wxyz, state.linear_velocity_b
        )
        horizontal_error_w = desired_velocity_w[:, :2] - linear_velocity_w[:, :2]

        attitude_error_quaternion = _quat_multiply(
            _quat_conjugate(state.quaternion_wxyz),
            reference.quaternion_wxyz,
        )
        sign = torch.where(
            attitude_error_quaternion[:, :1] >= 0.0,
            torch.ones_like(attitude_error_quaternion[:, :1]),
            -torch.ones_like(attitude_error_quaternion[:, :1]),
        )
        attitude_error_b = 2.0 * sign * attitude_error_quaternion[:, 1:]

        horizontal_gate = torch.ones_like(horizontal_error_w, dtype=torch.bool)
        vertical_gate = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        attitude_gate = torch.ones_like(attitude_error_b, dtype=torch.bool)
        if self.config.saturation_aware_integral:
            rejected = motor_saturation_residual(
                self.previous_wrench,
                self.action_to_motor_mixer,
                self.config.anti_windup_motor_margin,
            )
            rejected_force_w = quat_rotate(
                state.quaternion_wxyz,
                torch.cat((rejected[:, :2], torch.zeros_like(rejected[:, 2:3])), dim=-1),
            )
            blocked_horizontal = (rejected_force_w[:, :2].abs() > 1.0e-8) & (
                horizontal_error_w * rejected_force_w[:, :2] > 0.0
            )
            horizontal_gate = ~blocked_horizontal | (
                horizontal_error_w * self.horizontal_velocity_error_integral_w < 0.0
            )
            blocked_vertical = (rejected[:, 2].abs() > 1.0e-8) & (
                position_error_w[:, 2] * rejected[:, 2] > 0.0
            )
            vertical_gate = ~blocked_vertical | (
                position_error_w[:, 2] * self.vertical_error_integral < 0.0
            )
            blocked_attitude = (rejected[:, 3:].abs() > 1.0e-8) & (
                attitude_error_b * rejected[:, 3:] > 0.0
            )
            attitude_gate = ~blocked_attitude | (
                attitude_error_b * self.attitude_error_integral < 0.0
            )
        self.integral_gate = torch.cat(
            (horizontal_gate, vertical_gate[:, None], attitude_gate), dim=-1
        )

        self.vertical_error_integral.add_(
            self.step_dt * vertical_gate * position_error_w[:, 2]
        ).clamp_(
            -self.config.vertical_integral_limit,
            self.config.vertical_integral_limit,
        )
        force = torch.empty_like(velocity_error_b)
        force[:, :2] = self.config.velocity_gain_xy * velocity_error_b[:, :2]

        if self.config.horizontal_integral_gain > 0.0:
            self.horizontal_velocity_error_integral_w.add_(
                self.step_dt * horizontal_gate * horizontal_error_w
            )
            state_limit = (
                self.config.horizontal_integral_action_limit
                / self.config.horizontal_integral_gain
            )
            integral_norm = torch.linalg.vector_norm(
                self.horizontal_velocity_error_integral_w,
                dim=-1,
                keepdim=True,
            )
            self.horizontal_velocity_error_integral_w.mul_(
                torch.clamp(
                    state_limit / integral_norm.clamp_min(1.0e-12), max=1.0
                )
            )
            integral_w = torch.zeros_like(velocity_error_b)
            integral_w[:, :2] = (
                self.config.horizontal_integral_gain
                * self.horizontal_velocity_error_integral_w
            )
            force[:, :2].add_(
                quat_rotate_inverse(state.quaternion_wxyz, integral_w)[:, :2]
            )

        force[:, 2] = (
            self.config.velocity_gain_z * velocity_error_b[:, 2]
            + self.config.vertical_integral_gain * self.vertical_error_integral
        )
        force.clamp_(
            -self.config.max_force_action, self.config.max_force_action
        )

        self.attitude_error_integral.add_(
            self.step_dt * attitude_gate * attitude_error_b
        ).clamp_(
            -self.config.attitude_integral_limit,
            self.config.attitude_integral_limit,
        )
        torque = (
            self.config.attitude_gain * attitude_error_b
            + self.config.attitude_integral_gain
            * self.attitude_error_integral
            - self.config.angular_velocity_gain * state.angular_velocity_b
        )
        torque.clamp_(
            -self.config.max_torque_action, self.config.max_torque_action
        )
        wrench = torch.cat((force, torque), dim=-1)
        self.previous_wrench.copy_(wrench)
        return wrench
