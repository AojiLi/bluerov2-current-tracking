"""Pure Torch helpers for mixer-aware conditional integration."""

from __future__ import annotations

import torch


def motor_saturation_residual(
    actions: torch.Tensor,
    mixer: torch.Tensor,
    motor_margin: float = 1.0e-3,
) -> torch.Tensor:
    """Project rejected motor demand through an orthogonal-column mixer."""

    if actions.ndim != 2 or mixer.ndim != 2 or actions.shape[1] != mixer.shape[1]:
        raise ValueError("actions/mixer shapes do not match")
    if not 0.0 <= motor_margin < 1.0:
        raise ValueError("motor_margin must be in [0, 1)")

    motor_demand = actions @ mixer.t()
    limit = 1.0 - motor_margin
    motor_pressure = motor_demand - motor_demand.clamp(-limit, limit)
    column_norm_sq = mixer.square().sum(dim=0).clamp_min(1.0e-12)
    return (motor_pressure @ mixer) / column_norm_sq


def anti_windup_gate(
    error: torch.Tensor,
    integral: torch.Tensor,
    actions: torch.Tensor,
    mixer: torch.Tensor,
    action_signs: torch.Tensor,
    motor_margin: float = 1.0e-3,
) -> torch.Tensor:
    """Return the error terms allowed into a saturation-aware integrator.

    Integration is paused only when the current error requests more action in
    a direction already rejected by motor clipping. An error opposing the
    stored integral remains enabled so the state can unwind.
    """

    if error.shape != integral.shape or error.shape != actions.shape:
        raise ValueError("error, integral, and actions must have matching shapes")
    if error.ndim != 2 or error.shape[1] != mixer.shape[1]:
        raise ValueError("inputs must have shape [N, mixer.shape[1]]")
    if action_signs.shape != (mixer.shape[1],):
        raise ValueError("action_signs shape does not match the action space")

    rejected_action = motor_saturation_residual(actions, mixer, motor_margin)
    error_in_action_convention = error * action_signs
    blocked = (rejected_action.abs() > 1.0e-8) & (
        error_in_action_convention * rejected_action > 0.0
    )
    unwinding = error * integral < 0.0
    return ~blocked | unwinding


__all__ = ["anti_windup_gate", "motor_saturation_residual"]
