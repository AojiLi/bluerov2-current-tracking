from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).parents[1]


def _load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


thrusters = _load_module("thruster_dynamics", "bluerov2_heavy/thruster_dynamics.py")


def _reference_pwm_to_rotor_speed(commands: torch.Tensor, deadband: float) -> torch.Tensor:
    values = commands.clone()
    values[torch.abs(values) < deadband] = 0.0
    forward = values >= deadband
    values[forward] = -139.0 * torch.pow(values[forward], 2.0) + 500.0 * values[forward] + 8.28
    reverse = values <= -deadband
    values[reverse] = 161.0 * torch.pow(values[reverse], 2.0) + 517.86 * values[reverse] - 5.72
    return values


def test_branchless_pwm_mapping_matches_previous_piecewise_formula() -> None:
    commands = torch.cat(
        (
            torch.tensor([-1.0, -0.08, -0.079, 0.0, 0.079, 0.08, 1.0, torch.nan]),
            torch.linspace(-1.0, 1.0, 101),
        )
    )

    actual = thrusters.pwm_to_rotor_speed(commands, 0.08)
    expected = _reference_pwm_to_rotor_speed(commands, 0.08)

    torch.testing.assert_close(actual, expected, equal_nan=True)


def test_pwm_mapping_rejects_negative_deadband() -> None:
    with pytest.raises(ValueError, match="deadband must be non-negative"):
        thrusters.pwm_to_rotor_speed(torch.zeros(1), -0.01)


def test_fixed_step_thruster_cache_matches_recurrence_and_tau_updates() -> None:
    dynamics = thrusters.DynamicsFirstOrder(2, 2, torch.tensor([0.05, 0.10]), torch.device("cpu"))
    dynamics.configure_fixed_step(0.01)
    command = torch.tensor([[100.0, -100.0], [50.0, -50.0]])
    expected = torch.zeros_like(command)

    for _ in range(4):
        alpha = torch.exp(-torch.tensor(0.01) / dynamics.tau).unsqueeze(-1)
        expected = expected * alpha + (1.0 - alpha) * command
        actual = dynamics.step(command, 0.01)
        torch.testing.assert_close(actual, expected, rtol=1.0e-6, atol=1.0e-6)

    dynamics.set_tau(torch.tensor([1]), torch.tensor([0.20]))
    alpha = torch.exp(-torch.tensor(0.01) / dynamics.tau).unsqueeze(-1)
    expected = expected * alpha + (1.0 - alpha) * command
    actual = dynamics.step(command, 0.01)
    torch.testing.assert_close(actual, expected, rtol=1.0e-6, atol=1.0e-6)
