from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import torch


ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "bluerov2_heavy" / "rigid_body_hydrodynamics.py"


def _load_hydrodynamics_module():
    isaaclab = types.ModuleType("isaaclab")
    utils = types.ModuleType("isaaclab.utils")
    math_module = types.ModuleType("isaaclab.utils.math")
    math_module.quat_conjugate = lambda quaternion: quaternion * torch.tensor(
        [1.0, -1.0, -1.0, -1.0]
    )
    math_module.quat_apply = lambda _quaternion, vectors: vectors
    modules = {
        "isaaclab": isaaclab,
        "isaaclab.utils": utils,
        "isaaclab.utils.math": math_module,
    }
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        spec = importlib.util.spec_from_file_location(
            "strong_current_hydrodynamics", MODULE_PATH
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, prior in previous.items():
            if prior is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prior


hydrodynamics = _load_hydrodynamics_module()


def test_current_drag_uses_vehicle_velocity_relative_to_water() -> None:
    model = hydrodynamics.HydrodynamicForceModels(2, torch.device("cpu"))
    quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    linear_velocity = torch.tensor([[0.3, -0.2, 0.1], [0.0, 0.0, 0.0]])
    angular_velocity = torch.tensor([[0.1, 0.2, -0.3], [0.0, 0.0, 0.0]])
    linear_coefficients = torch.tensor([[2.0, 3.0, 4.0]]).repeat(2, 1)
    angular_coefficients = torch.tensor([[5.0, 6.0, 7.0]]).repeat(2, 1)

    legacy_forces, legacy_torques = model.calculate_quadratic_drag_forces_explicit(
        quaternions,
        linear_velocity,
        angular_velocity,
        linear_coefficients,
        angular_coefficients,
    )
    zero_forces, zero_torques = model.calculate_quadratic_drag_forces_explicit(
        quaternions,
        linear_velocity,
        angular_velocity,
        linear_coefficients,
        angular_coefficients,
        torch.zeros_like(linear_velocity),
    )
    current = torch.tensor([[0.1, -0.1, 0.0], [0.2, 0.0, 0.0]])
    current_forces, current_torques = model.calculate_quadratic_drag_forces_explicit(
        quaternions,
        linear_velocity,
        angular_velocity,
        linear_coefficients,
        angular_coefficients,
        current,
    )

    torch.testing.assert_close(zero_forces, legacy_forces, rtol=0.0, atol=0.0)
    torch.testing.assert_close(zero_torques, legacy_torques, rtol=0.0, atol=0.0)
    relative_velocity = linear_velocity - current
    expected_forces = -linear_coefficients * relative_velocity.abs() * relative_velocity
    torch.testing.assert_close(current_forces, expected_forces)
    torch.testing.assert_close(current_torques, legacy_torques)
    assert current_forces[1, 0].item() > 0.0


def test_current_cop_offset_adds_force_moment_and_zero_is_compatible() -> None:
    model = hydrodynamics.HydrodynamicForceModels(2, torch.device("cpu"))
    quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    linear_velocity = torch.zeros((2, 3))
    angular_velocity = torch.tensor([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]])
    linear_coefficients = torch.tensor([[2.0, 3.0, 4.0]]).repeat(2, 1)
    angular_coefficients = torch.tensor([[5.0, 6.0, 7.0]]).repeat(2, 1)
    current = torch.tensor([[1.0, -0.5, 0.25], [-0.75, 0.5, -1.0]])

    forces, centered_torques = model.calculate_quadratic_drag_forces_explicit(
        quaternions,
        linear_velocity,
        angular_velocity,
        linear_coefficients,
        angular_coefficients,
        current,
    )
    zero_offset_forces, zero_offset_torques = (
        model.calculate_quadratic_drag_forces_explicit(
            quaternions,
            linear_velocity,
            angular_velocity,
            linear_coefficients,
            angular_coefficients,
            current,
            current_cop_offset_b=torch.zeros_like(linear_velocity),
        )
    )
    offsets_b = torch.tensor([[0.05, -0.02, 0.03], [-0.04, 0.01, -0.06]])
    offset_forces, offset_torques = model.calculate_quadratic_drag_forces_explicit(
        quaternions,
        linear_velocity,
        angular_velocity,
        linear_coefficients,
        angular_coefficients,
        current,
        current_cop_offset_b=offsets_b,
    )

    torch.testing.assert_close(zero_offset_forces, forces, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        zero_offset_torques, centered_torques, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(offset_forces, forces, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        offset_torques,
        centered_torques + torch.cross(offsets_b, forces, dim=-1),
    )
